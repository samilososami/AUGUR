#!/usr/bin/env python3
"""Active WPS M1 probe for authorized lab environments.

Builds the WPS-enabled AP list from passive iw scan + wash JSON dumps, runs
reaver on a dedicated monitor interface for each AP, stops as soon as M1 is
received (no PIN brute-force), decodes WSC attributes from the captured pcap,
and writes observations ready for AUGUR (with `--eval-only`, evaluate them with
baseline/tiny/augur-max without touching the radio).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pty
import re
import select
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from augur.contract import Observation  # noqa: E402
from augur.knowledge import KnowledgeBase  # noqa: E402
from augur.model import TwoHeadNet  # noqa: E402
from augur.predictor import predict  # noqa: E402
from eval_battery import load_max_model  # noqa: E402
from scan_eval import parse_iw_scan  # noqa: E402

DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_IW = REPO_ROOT / "data" / "cache" / "iw_scan_flush.txt"
DEFAULT_WASH = [
    REPO_ROOT / "data" / "cache" / "wash_scan.jsonl",
    REPO_ROOT / "data" / "cache" / "wash_scan_5g.jsonl",
]
DEFAULT_OUT = REPO_ROOT / "data" / "cache" / "m1_probe_results.json"
DEFAULT_TINY = REPO_ROOT / "models" / "augur_tiny_v1.npz"
DEFAULT_MAX = REPO_ROOT / "models" / "augur_max_v1.pt"
MAC_RE = re.compile(r"^[0-9A-F]{2}(?::[0-9A-F]{2}){5}$")


def prepare_pcap_dir(path: Path | None) -> Path:
    if path is None:
        directory = Path(tempfile.mkdtemp(prefix="m1_probe_"))
        os.chmod(directory, 0o700)
        return directory
    directory = Path(path)
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise RuntimeError(f"directorio de capturas inseguro: {directory}")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f"el directorio de capturas debe pertenecer al usuario actual: {directory}")
    os.chmod(directory, 0o700)
    return directory


def pcap_path_for(directory: Path, bssid: str) -> Path:
    if not MAC_RE.fullmatch(bssid):
        raise ValueError(f"BSSID inválido: {bssid!r}")
    token = bssid.replace(":", "")
    path = directory / f"{token}.pcap"
    if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"ruta de pcap insegura: {path}")
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return path

CONFIG_METHOD_BITS = (
    (0x0001, "USB"), (0x0002, "Ethernet"), (0x0004, "Label"), (0x0008, "Display"),
    (0x0010, "ExtNFC"), (0x0020, "IntNFC"), (0x0040, "NFCInterface"),
    (0x0080, "PBC"), (0x0100, "Keypad"), (0x0200, "VirtualDisplay"),
    (0x0400, "PhysicalDisplay"),
)

WSC_NAMES = {
    0x104a: "version", 0x1022: "msg_type", 0x1047: "uuid_e", 0x1048: "uuid_r",
    0x1021: "manufacturer", 0x1023: "model_name", 0x1024: "model_number",
    0x1042: "serial_number", 0x1054: "primary_device_type", 0x1011: "device_name",
    0x1008: "config_methods", 0x1012: "device_password_id", 0x1044: "wps_state",
    0x1049: "vendor_extension", 0x1056: "rf_bands", 0x103a: "os_version",
    0x1020: "mac_addr", 0x101a: "enrollee_nonce", 0x1032: "public_key",
    0x1057: "ap_setup_locked", 0x1041: "selected_registrar",
}


def freq_for_channel(channel: int) -> int:
    if 1 <= channel <= 13:
        return 2407 + 5 * channel
    if channel == 14:
        return 2484
    return 5000 + 5 * channel


def channel_for_freq(freq_mhz: int | None) -> int | None:
    if freq_mhz is None:
        return None
    if 2412 <= freq_mhz <= 2472:
        return (freq_mhz - 2407) // 5
    if freq_mhz == 2484:
        return 14
    if 5000 <= freq_mhz <= 6000:
        return (freq_mhz - 5000) // 5
    return None


def format_uuid(raw: bytes | str) -> str:
    if isinstance(raw, (bytes, bytearray)):
        h = raw.hex()
    else:
        h = str(raw)
    if len(h) == 32:
        return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
    return h


def decode_config_methods(raw: bytes | str | int) -> list[str]:
    if isinstance(raw, str):
        if not raw:
            return []
        try:
            value = int(raw, 16)
        except ValueError:
            return [raw]
    elif isinstance(raw, (bytes, bytearray)):
        value = int.from_bytes(raw[:2], "big")
    else:
        value = int(raw)
    return [name for bit, name in CONFIG_METHOD_BITS if value & bit]


def _wash_wps(wash: dict[str, Any]) -> dict[str, Any]:
    wps: dict[str, Any] = {"present": True, "enabled": True}
    mapping = {
        "wps_manufacturer": "manufacturer",
        "wps_model_name": "model_name",
        "wps_model_number": "model_number",
        "wps_device_name": "device_name",
        "wps_serial": "serial_number",
        "wps_uuid": "uuid",
        "wps_primary_device_type": "primary_device_type",
    }
    for src, dst in mapping.items():
        value = wash.get(src)
        if not value:
            continue
        wps[dst] = format_uuid(str(value)) if dst == "uuid" else str(value)
    if wash.get("wps_state") is not None:
        try:
            wps["state"] = int(wash["wps_state"])
        except (TypeError, ValueError):
            pass
    methods = decode_config_methods(str(wash.get("wps_config_methods") or ""))
    if methods:
        wps["config_methods"] = methods
    if wash.get("wps_rf_bands"):
        wps["rf_bands"] = str(wash["wps_rf_bands"])
    return {k: v for k, v in wps.items() if v is not None}


def build_targets(
    iw_path: Path,
    wash_paths: list[Path],
) -> list[dict[str, Any]]:
    aps: dict[str, dict[str, Any]] = {}
    if iw_path.is_file():
        for ap in parse_iw_scan(iw_path.read_text(encoding="utf-8", errors="replace")):
            if not ap.get("wps_present"):
                continue
            observation = copy.deepcopy(ap["observation"])
            wps = observation.get("wps")
            if not isinstance(wps, dict) or not wps.get("present"):
                continue
            freq = observation.get("freq_mhz")
            aps[ap["bssid"]] = {
                "bssid": ap["bssid"],
                "ssid": ap["ssid"],
                "channel": channel_for_freq(freq),
                "freq_mhz": freq,
                "signal_dbm": observation.get("signal_dbm"),
                "observation": observation,
                "_sources": ["iw"],
            }
    wash_by_bssid: dict[str, dict[str, Any]] = {}
    for path in wash_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            bssid = str(row.get("bssid") or "").upper()
            if MAC_RE.fullmatch(bssid):
                wash_by_bssid[bssid] = row
    for bssid, wash in wash_by_bssid.items():
        try:
            channel = int(wash.get("channel") or 0)
        except (TypeError, ValueError):
            channel = 0
        channel = channel if 1 <= channel <= 200 else None
        freq = freq_for_channel(channel) if channel else None
        wps_wash = _wash_wps(wash)
        if bssid not in aps:
            observation: dict[str, Any] = {"bssid": bssid}
            if wash.get("essid"):
                observation["ssid"] = str(wash["essid"])
            if freq:
                observation["freq_mhz"] = freq
            if wash.get("rssi") is not None:
                observation["signal_dbm"] = float(wash["rssi"])
            observation["wps"] = wps_wash
            aps[bssid] = {
                "bssid": bssid,
                "ssid": wash.get("essid") or None,
                "channel": channel,
                "freq_mhz": freq,
                "signal_dbm": float(wash["rssi"]) if wash.get("rssi") is not None else None,
                "observation": observation,
                "_sources": ["wash"],
            }
        else:
            target = aps[bssid]
            if "wash" not in target["_sources"]:
                target["_sources"].append("wash")
            if not target.get("channel") and channel:
                target["channel"] = channel
            if not target.get("freq_mhz") and freq:
                target["freq_mhz"] = freq
            if target.get("signal_dbm") is None and wash.get("rssi") is not None:
                target["signal_dbm"] = float(wash["rssi"])
            wps = target["observation"].setdefault("wps", {})
            for key, value in wps_wash.items():
                if key not in wps or wps[key] in (None, "", []):
                    wps[key] = value
    targets = list(aps.values())
    for idx, target in enumerate(targets, 1):
        target["id"] = idx
    targets.sort(key=lambda t: (-(t.get("signal_dbm") or -999), t["bssid"]))
    return targets


def _hexdump_ascii_value(lines: list[str], label: str) -> str | None:
    for index, line in enumerate(lines):
        match = re.search(rf"WPS:\s*{re.escape(label)}\s*-\s*hexdump_ascii\(len=(\d+)\):", line)
        if not match:
            continue
        expected = int(match.group(1))
        data = bytearray()
        cursor = index + 1
        while cursor < len(lines) and len(data) < expected:
            row = lines[cursor]
            if not row.strip() or "WPS:" in row:
                break
            hex_match = re.match(r"^\s+((?:[0-9a-fA-F]{2}\s+)+)", row)
            if not hex_match:
                break
            for token in hex_match.group(1).split():
                if len(data) >= expected:
                    break
                data.append(int(token, 16))
            cursor += 1
        if len(data) >= expected:
            return data.decode("utf-8", "replace").strip("\x00 ").strip()
    return None


def parse_m1_text(text: str) -> dict[str, Any]:
    if "Received M1" not in text and "Received M1 message" not in text:
        return {}
    lines = text.splitlines()
    out: dict[str, Any] = {}
    uuid_match = re.search(r"WPS:\s*UUID-E\s*-\s*hexdump\(len=\d+\):\s*([0-9a-fA-F ]+)", text)
    if uuid_match:
        raw_hex = re.sub(r"\s+", "", uuid_match.group(1))
        if raw_hex:
            out["uuid"] = format_uuid(raw_hex)
    nonce_match = re.search(r"WPS:\s*Enrollee Nonce\s*-\s*hexdump\(len=\d+\):\s*([0-9a-fA-F ]+)", text)
    if nonce_match:
        raw_hex = re.sub(r"\s+", "", nonce_match.group(1))
        if raw_hex:
            out["enrollee_nonce"] = raw_hex
    methods_match = re.search(
        r"WPS:\s*Enrollee Config Methods\s*0x([0-9A-Fa-f]+)((?:\s*\[[^\]]+\])*)", text,
    )
    if methods_match:
        names = re.findall(r"\[([^\]]+)\]", methods_match.group(2))
        out["config_methods"] = names or decode_config_methods(methods_match.group(1))
    state_match = re.search(r"WPS:\s*Enrollee Wi-Fi Protected Setup State\s*(\d+)", text)
    if state_match:
        out["wps_state"] = int(state_match.group(1))
    for label, key in (
        ("Manufacturer", "manufacturer"), ("Model Name", "model_name"),
        ("Model Number", "model_number"), ("Serial Number", "serial_number"),
        ("Device Name", "device_name"),
    ):
        value = _hexdump_ascii_value(lines, label)
        if value:
            out[key] = value
    pdt_match = re.search(r"WPS:\s*Primary Device Type:\s*(\S+)", text)
    if pdt_match:
        out["primary_device_type"] = pdt_match.group(1)
    bands_match = re.search(r"WPS:\s*Enrollee RF Bands\s*0x([0-9A-Fa-f]+)", text)
    if bands_match:
        out["rf_bands"] = bands_match.group(1).zfill(2)
    password_id = re.search(r"WPS:\s*Device Password ID\s*(\d+)", text)
    if password_id:
        out["device_password_id"] = int(password_id.group(1))
    os_version = re.search(r"WPS:\s*OS Version\s*([0-9A-Fa-f]+)", text)
    if os_version:
        out["os_version"] = os_version.group(1)
    return out


def parse_m1_pcap(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "pcap no creado"
    data = path.read_bytes()
    if len(data) < 24:
        return None, "pcap vacío"
    magic = data[:4]
    endian = "<" if magic == b"\xd4\xc3\xb2\xa1" else ">" if magic == b"\xa1\xb2\xc3\xd4" else "<"
    off = 24
    while off + 16 <= len(data):
        incl = struct.unpack(endian + "IIII", data[off:off + 16])[2]
        off += 16
        pkt = data[off:off + incl]
        off += incl
        pos = pkt.find(b"\x88\x8e")
        while pos >= 0:
            s = pos + 2
            if s + 4 <= len(pkt):
                ver, typ, ln = struct.unpack(">BBH", pkt[s:s + 4])
                if typ == 0 and s + 4 + ln <= len(pkt):
                    eap = pkt[s + 4:s + 4 + ln]
                    if len(eap) >= 5 and eap[4] == 254:
                        idx = eap.find(b"\x10\x22\x00\x01\x04")
                        if idx >= 0:
                            start = eap.find(b"\x10\x4a\x00")
                            if start < 0:
                                start = eap.find(b"\x10\x4a")
                            attrs = eap[start:] if start >= 0 else eap
                            parsed = parse_wsc_attributes(attrs)
                            if parsed.get("msg_type") == 4:
                                parsed.pop("msg_type", None)
                                return parsed, None
            pos = pkt.find(b"\x88\x8e", pos + 2)
    return None, "M1 no encontrado en pcap"


def parse_wsc_attributes(raw: bytes) -> dict[str, Any]:
    attrs: list[tuple[int, bytes]] = []
    p = 0
    while p + 4 <= len(raw):
        t, l = struct.unpack(">HH", raw[p:p + 4])
        if p + 4 + l > len(raw):
            break
        attrs.append((t, raw[p + 4:p + 4 + l]))
        p += 4 + l
    out: dict[str, Any] = {}
    vendor_exts: list[str] = []
    for t, v in attrs:
        name = WSC_NAMES.get(t)
        if t == 0x1022 and v:
            out["msg_type"] = v[0]
        elif t == 0x104a and v:
            out["version"] = "2.0" if v[0] == 0x20 else "1.0" if v[0] == 0x10 else f"0x{v[0]:02x}"
        elif t in (0x1047, 0x1048) and v:
            out["uuid"] = format_uuid(v)
        elif t == 0x1021 and v:
            out["manufacturer"] = v.decode("utf-8", "replace")
        elif t == 0x1023 and v:
            out["model_name"] = v.decode("utf-8", "replace")
        elif t == 0x1024 and v:
            out["model_number"] = v.decode("utf-8", "replace")
        elif t == 0x1042 and v:
            out["serial_number"] = v.decode("utf-8", "replace")
        elif t == 0x1011 and v:
            out["device_name"] = v.decode("utf-8", "replace")
        elif t == 0x1054 and v:
            out["primary_device_type"] = v.hex()
        elif t == 0x1008 and v:
            out["config_methods"] = decode_config_methods(v)
        elif t in (0x1012, 0x1044, 0x103a, 0x1057, 0x1041) and len(v) <= 4:
            out[{"0x1012": "device_password_id", "0x1044": "wps_state",
                 "0x103a": "os_version", "0x1057": "ap_setup_locked",
                 "0x1041": "selected_registrar"}[f"0x{t:04x}"]] = int.from_bytes(v, "big")
        elif t == 0x1049 and v:
            vendor_exts.append(v.hex())
        elif t == 0x101a and v:
            out["enrollee_nonce"] = v.hex()
        elif t == 0x1032 and v:
            out["public_key"] = v.hex()
        elif t == 0x1056 and v:
            out["rf_bands"] = v.hex()
    if vendor_exts:
        out["vendor_extensions"] = vendor_exts
    return out


def run_reaver(
    iface: str,
    bssid: str,
    channel: int,
    is_5ghz: bool,
    pcap_path: Path,
    timeout: float,
    workdir: Path,
) -> tuple[bool, float, str]:
    cmd = [
        "sudo", "-n", "reaver", "-i", iface, "-b", bssid, "-c", str(channel),
        "-vvv", "-t", str(min(8, max(3, int(timeout)))), "-T", "0.5", "-g", "1",
    ]
    if is_5ghz:
        cmd.append("-5")
    tcpdump = subprocess.Popen(
        ["sudo", "-n", "tcpdump", "-i", iface, "-U", "-s", "0", "-q", "-w", str(pcap_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    time.sleep(0.35)
    master, slave = pty.openpty()
    start = time.time()
    proc = subprocess.Popen(
        cmd, stdout=slave, stderr=slave, stdin=slave, close_fds=True,
        start_new_session=True, cwd=str(workdir),
    )
    os.close(slave)
    buf = b""
    saw_m1 = False
    deadline = start + timeout
    try:
        while time.time() < deadline:
            ready, _, _ = select.select([master], [], [], 0.25)
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                if b"Received M1 message" in buf:
                    saw_m1 = True
                    time.sleep(0.35)
                    break
            if proc.poll() is not None:
                break
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        try:
            os.close(master)
        except OSError:
            pass
        if tcpdump.poll() is None:
            try:
                os.killpg(os.getpgid(tcpdump.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                tcpdump.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(tcpdump.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
    elapsed = time.time() - start
    text = buf.decode("utf-8", "replace")
    return saw_m1 or ("Received M1 message" in text), elapsed, text


def probe_targets(
    iface: str,
    targets: list[dict[str, Any]],
    timeout: float,
    pcap_dir: Path,
    only: set[str] | None,
) -> list[dict[str, Any]]:
    pcap_dir = prepare_pcap_dir(pcap_dir)
    results: list[dict[str, Any]] = []
    for target in targets:
        if only and target["bssid"].upper() not in only:
            continue
        bssid = target["bssid"]
        if not MAC_RE.fullmatch(bssid):
            continue
        channel = target.get("channel")
        freq = target.get("freq_mhz")
        print(f"[{target['id']:02d}/{len(targets)}] {bssid} {target.get('ssid')} "
              f"ch={channel} freq={freq} sig={target.get('signal_dbm')}", flush=True)
        if not channel or not isinstance(channel, int) or not 1 <= channel <= 200:
            results.append({
                **{k: v for k, v in target.items() if not k.startswith("_")},
                "probe": {"success": False, "error": "canal desconocido", "elapsed": 0.0, "output_tail": []},
                "observation_before": target["observation"],
                "observation_after": target["observation"],
            })
            print("  -> sin canal, omitido", flush=True)
            continue
        pcap = pcap_path_for(pcap_dir, bssid)
        ok, elapsed, output = run_reaver(
            iface, bssid, int(channel), int(freq or 0) >= 5000, pcap, timeout, pcap_dir,
        )
        subprocess.run(["sudo", "-n", "chmod", "644", str(pcap)], check=False)
        m1_text = parse_m1_text(output)
        m1_pcap, pcap_error = parse_m1_pcap(pcap)
        m1 = {}
        if m1_text:
            m1.update(m1_text)
        if m1_pcap:
            m1.update({k: v for k, v in m1_pcap.items() if v not in (None, "", [])})
        error = None if (m1 or ok) else (pcap_error or "M1 no recibido")
        if m1:
            m1 = {k: v for k, v in m1.items() if v not in (None, "", [])}
        tail = [line.strip() for line in output.splitlines() if line.strip()][-12:]
        after = copy.deepcopy(target["observation"])
        if m1:
            after["m1"] = m1
            wps = after.setdefault("wps", {})
            for key, value in m1.items():
                wps.setdefault(key, value)
            wps["present"] = True
            wps["enabled"] = True
        record = {
            **{k: v for k, v in target.items() if not k.startswith("_")},
            "probe": {
                "success": bool(m1),
                "error": error,
                "elapsed": round(elapsed, 2),
                "output_tail": tail,
                "pcap": str(pcap) if pcap.is_file() else None,
            },
            "m1": m1,
            "observation_before": target["observation"],
            "observation_after": after,
        }
        results.append(record)
        if m1:
            print(f"  -> M1 OK en {elapsed:.1f}s: {m1.get('manufacturer')} | "
                  f"{m1.get('model_name')} | serial={m1.get('serial_number')} | "
                  f"uuid={m1.get('uuid')}", flush=True)
        else:
            print(f"  -> FALLO ({elapsed:.1f}s): {error}; "
                  f"tail={tail[-2:] if tail else []}", flush=True)
    return results


def evaluate_record(kb: KnowledgeBase, obs_dict: dict[str, Any], model: Any) -> dict[str, Any]:
    obs = Observation.from_dict(obs_dict)
    out = predict(obs, kb, max_candidates=10, model=model)
    top = out["candidates"][:3]
    return {
        "verdict": out["verdict"],
        "reason_code": out["reason_code"],
        "n_candidates": len(out["candidates"]),
        "top": top,
        "actions": [a.get("type") for a in out.get("actions", [])],
        "profile": out["router"]["profile"],
        "management_defaults": out["router"].get("management_defaults", []),
        "model": out.get("model"),
    }


def evaluate_results(
    results_path: Path,
    kb: KnowledgeBase,
    models: list[str],
    tiny_path: Path,
    max_path: Path,
    device: str,
) -> dict[str, Any]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    loaded: list[tuple[str, Any]] = []
    unavailable: dict[str, str] = {}
    for name in models:
        if name == "baseline":
            loaded.append(("baseline", None))
        elif name == "tiny":
            if tiny_path.is_file():
                loaded.append(("tiny", TwoHeadNet.load(tiny_path)))
            else:
                unavailable["tiny"] = f"no existe {tiny_path}"
        elif name == "max":
            model, error = load_max_model(max_path, device)
            if model is not None:
                loaded.append(("max", model))
            else:
                unavailable["max"] = error or "no disponible"
    eval_out: dict[str, Any] = {"before": {}, "after": {}, "unavailable": unavailable}
    for stage in ("before", "after"):
        obs_key = "observation_before" if stage == "before" else "observation_after"
        for name, model in loaded:
            rows = []
            for item in data["targets"]:
                row = evaluate_record(kb, item[obs_key], model)
                row["bssid"] = item["bssid"]
                row["ssid"] = item.get("ssid")
                row["channel"] = item.get("channel")
                rows.append(row)
            eval_out[stage][name] = rows
    data["evaluation"] = eval_out
    results_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def print_eval(data: dict[str, Any]) -> None:
    ev = data.get("evaluation") or {}
    for stage in ("before", "after"):
        print(f"\n===== AUGUR {stage.upper()} M1 =====")
        for name, rows in (ev.get(stage) or {}).items():
            print(f"\n--- {name} ---")
            for row in rows:
                top = row["top"][0] if row["top"] else None
                top_text = f"{top['pin']} p={top['probability']:.3f}" if top else "-"
                mi = row.get("model") or {}
                brand = mi.get("brand") or row["profile"].get("brand") or "-"
                fam = mi.get("family") or "-"
                print(f"{row['bssid']} | {str(row['ssid'])[:22]:22} | "
                      f"{row['verdict']:22} | {row['reason_code']:24} | n={row['n_candidates']:2} | "
                      f"top={top_text:19} | brand={brand} fam={fam} | "
                      f"actions={','.join(row['actions']) or '-'} | mgmt={len(row['management_defaults'])}")
    for name, err in (ev.get("unavailable") or {}).items():
        print(f"aviso: modelo {name} no evaluado: {err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sonda WPS M1 (autorizada) + evaluación AUGUR")
    parser.add_argument("--iface", default="wlan1")
    parser.add_argument("--iw-scan", default=str(DEFAULT_IW))
    parser.add_argument("--wash-json", action="append", default=None)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--pcap-dir", default=None,
                        help="directorio de capturas (por defecto tempfile 0700 aleatorio)")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--models", default="baseline,tiny,max")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--knowledge", default=str(DEFAULT_KNOWLEDGE))
    parser.add_argument("--tiny-model", default=str(DEFAULT_TINY))
    parser.add_argument("--max-model", default=str(DEFAULT_MAX))
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    kb = KnowledgeBase.load(args.knowledge)
    if args.eval_only:
        if not out_path.is_file():
            print(f"error: no existe {out_path}", file=sys.stderr)
            return 2
        data = evaluate_results(
            out_path, kb,
            [m.strip() for m in args.models.split(",") if m.strip()],
            Path(args.tiny_model), Path(args.max_model), args.device,
        )
        print_eval(data)
        return 0

    wash_paths = [Path(p) for p in args.wash_json] if args.wash_json else list(DEFAULT_WASH)
    targets = build_targets(Path(args.iw_scan), wash_paths)
    print(f"APs con WPS activo a sondear: {len(targets)}")
    only = {b.upper() for b in args.only} if args.only else None
    pcap_dir = prepare_pcap_dir(Path(args.pcap_dir) if args.pcap_dir else None)
    records = probe_targets(args.iface, targets, args.timeout, pcap_dir, only)
    data = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iface": args.iface,
        "targets": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ok = sum(1 for r in records if r["probe"]["success"])
    print(f"\nsonda completada: {ok}/{len(records)} M1 recibidas; resultados en {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
