#!/usr/bin/env python3
"""Parse an `iw dev <iface> scan` dump and ask AUGUR what it would answer per AP.

This is a passive, offline evaluation of real scan observations: BSSID, SSID,
frequency, signal, RSN/WPA security and WPS identity fields decoded by iw.
The resulting JSON observations are fed to AUGUR without touching any router.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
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

DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_TINY = REPO_ROOT / "models" / "augur_tiny_v1.npz"
DEFAULT_MAX = REPO_ROOT / "models" / "augur_max_v1.pt"
DEFAULT_OUT = REPO_ROOT / "data" / "cache" / "iw_scan_eval.json"


def _int_prefix(value: str) -> int | None:
    match = re.match(r"\s*(-?\d+)", value or "")
    return int(match.group(1)) if match else None


def _parse_wps(lines: list[str]) -> dict[str, Any] | None:
    start = None
    for index, line in enumerate(lines):
        if "WPS:" in line and "Version:" in line:
            start = index
            break
    if start is None:
        for index, line in enumerate(lines):
            if line.strip().startswith("WPS:"):
                start = index
                break
    if start is None:
        return None
    fields: list[tuple[str, str]] = []
    first = lines[start].split("WPS:", 1)[1]
    match = re.search(r"\*\s*([^:]+):\s*(.*)", first)
    if match:
        fields.append((match.group(1).strip(), match.group(2).strip()))
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped.startswith("*"):
            break
        match = re.match(r"\*\s*([^:]+):\s*(.*)", stripped)
        if match:
            fields.append((match.group(1).strip(), match.group(2).strip()))
    by_key = {key.casefold(): value for key, value in fields}
    wps: dict[str, Any] = {
        "present": True,
        "enabled": True,
        "version": by_key.get("version") or by_key.get("version2"),
    }
    if "wi-fi protected setup state" in by_key:
        wps["state"] = _int_prefix(by_key["wi-fi protected setup state"])
    if "ap setup locked" in by_key:
        wps["ap_setup_locked"] = by_key["ap setup locked"].lower() in ("1", "true", "yes", "locked")
    mapping = {
        "uuid": "uuid",
        "manufacturer": "manufacturer",
        "model": "model_name",
        "model number": "model_number",
        "serial number": "serial_number",
        "primary device type": "primary_device_type",
        "device name": "device_name",
        "device password id": "device_password_id",
        "selected registrar": "selected_registrar",
        "response type": "response_type",
    }
    for key, target in mapping.items():
        value = by_key.get(key)
        if value in (None, ""):
            continue
        if target in ("device_password_id", "selected_registrar", "response_type"):
            parsed = _int_prefix(value)
            if parsed is not None:
                wps[target] = parsed
        else:
            wps[target] = value
    config_methods = by_key.get("config methods")
    if config_methods:
        wps["config_methods"] = [part.strip() for part in config_methods.split(",") if part.strip()]
    return {key: value for key, value in wps.items() if value is not None}


def _parse_security(block: str) -> list[str]:
    suites = re.findall(r"Authentication suites:\s*(.*)", block)
    joined = " ".join(suites).upper()
    if "SAE" in joined and "PSK" in joined:
        return ["WPA2", "WPA3"]
    if "SAE" in joined:
        return ["WPA3"]
    if "PSK" in joined:
        return ["WPA2"] if "RSN:" in block else ["WPA"]
    if "RSN:" in block:
        return ["WPA2"]
    if "WPA:" in block:
        return ["WPA"]
    return ["OPEN"] if "Privacy" not in block else []


def parse_iw_scan(text: str) -> list[dict[str, Any]]:
    blocks = re.split(r"(?m)^(?=BSS [0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5})", text)
    aps: list[dict[str, Any]] = []
    for block in blocks:
        first = block.splitlines()[0] if block.splitlines() else ""
        match = re.match(r"BSS ([0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5})", first)
        if not match:
            continue
        lines = block.splitlines()
        bssid = match.group(1).upper()
        freq_match = re.search(r"^\s*freq:\s*([\d.]+)", block, re.M)
        signal_match = re.search(r"^\s*signal:\s*(-?[\d.]+)\s*dBm", block, re.M)
        ssid = None
        for line in lines:
            if line.startswith("\tSSID:"):
                raw = line.split("SSID:", 1)[1].strip()
                if raw:
                    ssid = raw
                    break
        observation: dict[str, Any] = {"bssid": bssid}
        if ssid:
            observation["ssid"] = ssid
        if freq_match:
            observation["freq_mhz"] = int(round(float(freq_match.group(1))))
        if signal_match:
            observation["signal_dbm"] = float(signal_match.group(1))
        security = _parse_security(block)
        if security:
            observation["security"] = security
        wps = _parse_wps(lines)
        if wps is not None:
            observation["wps"] = wps
        else:
            # A full beacon/probe response without the WPS IE means WPS is not advertised.
            observation["wps"] = {"present": False}
        aps.append({
            "bssid": bssid,
            "ssid": ssid,
            "freq_mhz": observation.get("freq_mhz"),
            "signal_dbm": observation.get("signal_dbm"),
            "associated": "-- associated" in first,
            "wps_present": wps is not None,
            "wps": wps,
            "observation": observation,
        })
    return aps


def evaluate_aps(kb: KnowledgeBase, aps: list[dict[str, Any]], model: Any) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for ap in aps:
        obs = Observation.from_dict(ap["observation"])
        out = predict(obs, kb, max_candidates=10, model=model)
        top = out["candidates"][:3]
        results.append({
            "bssid": ap["bssid"],
            "ssid": ap["ssid"],
            "verdict": out["verdict"],
            "reason_code": out["reason_code"],
            "n_candidates": len(out["candidates"]),
            "top": top,
            "actions": [a.get("type") for a in out.get("actions", [])],
            "profile": out["router"]["profile"],
            "management_defaults": out["router"].get("management_defaults", []),
            "model": out.get("model"),
        })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa un iw scan con AUGUR")
    parser.add_argument("--scan", required=True, help="fichero de salida de iw scan")
    parser.add_argument("--knowledge", default=str(DEFAULT_KNOWLEDGE))
    parser.add_argument("--tiny-model", default=str(DEFAULT_TINY))
    parser.add_argument("--max-model", default=str(DEFAULT_MAX))
    parser.add_argument("--models", default="baseline,tiny,max")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    scan_path = Path(args.scan)
    if not scan_path.is_file():
        print(f"error: no existe {scan_path}", file=sys.stderr)
        return 2
    kb = KnowledgeBase.load(args.knowledge)
    aps = parse_iw_scan(scan_path.read_text(encoding="utf-8", errors="replace"))
    if not aps:
        print("error: no se encontró ningún BSS en el scan", file=sys.stderr)
        return 2
    print(f"APs parseados: {len(aps)} (WPS anunciado: {sum(a['wps_present'] for a in aps)})")

    selected = [item.strip() for item in args.models.split(",") if item.strip()]
    models: list[tuple[str, Any]] = []
    unavailable: dict[str, str] = {}
    if "baseline" in selected:
        models.append(("baseline", None))
    if "tiny" in selected:
        tiny = Path(args.tiny_model)
        if tiny.is_file():
            models.append(("tiny", TwoHeadNet.load(tiny)))
        else:
            unavailable["tiny"] = f"no existe {tiny}"
    if "max" in selected:
        max_model, error = load_max_model(Path(args.max_model), args.device)
        if max_model is not None:
            models.append(("max", max_model))
        else:
            unavailable["max"] = error or "no disponible"

    output: dict[str, Any] = {"scan": str(scan_path), "aps": aps, "results": {}, "unavailable": unavailable}
    for name, model in models:
        rows = evaluate_aps(kb, aps, model)
        output["results"][name] = rows
        print(f"\n=== {name} ===")
        for ap, row in zip(aps, rows):
            top = row["top"][0] if row["top"] else None
            top_text = f"{top['pin']} p={top['probability']:.3f}" if top else "-"
            model_info = row.get("model") or {}
            brand = model_info.get("brand") or row["profile"].get("brand") or "-"
            family = model_info.get("family") or "-"
            wps_tag = "WPS" if ap["wps_present"] else "sinWPS"
            print(f"{ap['bssid']} | {str(ap['ssid'])[:24]:24} | {wps_tag:6} | "
                  f"{row['verdict']:22} | {row['reason_code']:24} | "
                  f"n={row['n_candidates']:2} | top={top_text:20} | brand={brand} fam={family}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nresultados en {out_path}")
    for name, error in unavailable.items():
        print(f"aviso: modelo {name} no evaluado: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
