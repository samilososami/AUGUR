#!/usr/bin/env python3
"""Compile downloaded sources into data/cache/knowledge.json.

Ingests the 3WiFi WPSPIN page (prefix -> algorithm catalog and model hints),
airgeddon/Default-WPS-PINs/wipwn/kcdtv tables (OUI/prefix -> static PINs),
the 5.000-entry D-Link sequence, OpenWrt/Drumworks/kcdtv/Broadcom device
catalogs, default management credentials and Broadcom WPS fingerprint markers.
The generated file stays in the git-ignored cache; see data/sources.json.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from augur.algorithms import ALGORITHMS, is_valid_pin  # noqa: E402

RAW_ROOT = REPO_ROOT / "data" / "cache" / "raw"
OUT_PATH = REPO_ROOT / "data" / "cache" / "knowledge.json"


def parse_3wifi_html(html: str) -> tuple[list[dict[str, str]], dict[str, list[str]], set[str]]:
    """Extract (prefix, algo) entries and per-algorithm model hints from 3WiFi."""
    prefixes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    models: dict[str, list[str]] = {}
    unknown_algos: set[str] = set()

    for match in re.finditer(r"<textarea id=(pin\w+)>(.*?)</textarea>", html, re.S):
        algo_id, body = match.group(1), match.group(2)
        if algo_id not in ALGORITHMS:
            unknown_algos.add(algo_id)
        hints: list[str] = []
        for raw_line in body.splitlines():
            if raw_line.startswith("  ") and raw_line.rfind(":xx") == 16:
                cut = raw_line.find("x")
                if cut > 2:
                    prefix = raw_line[2:cut].upper()
                    if re.fullmatch(r"[0-9A-F:]+", prefix) and (algo_id, prefix) not in seen:
                        seen.add((algo_id, prefix))
                        prefixes.append({"prefix": prefix, "algo": algo_id})
                continue
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("%l10n") or line.startswith("http://") or line.startswith("https://"):
                continue
            if line.startswith("Pin =") or line == "WPS":
                continue
            if line not in hints:
                hints.append(line)
        if hints:
            models[algo_id] = hints

    js_algos = set(re.findall(r'algos\.push\(\{id:\s*"(\w+)"', html))
    unknown_algos |= js_algos - set(ALGORITHMS)
    return prefixes, models, unknown_algos


def parse_airgeddon(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for match in re.finditer(r'PINDB\["([0-9A-Fa-f]{6})"\]\s*=\s*"([^"]*)"', text):
        oui = match.group(1).upper()
        for pin in match.group(2).split():
            entries.append((oui, pin.strip()))
    return entries


def parse_default_pins_csv(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for row in csv.reader(text.splitlines()):
        if len(row) < 2:
            continue
        pin = row[0].strip()
        oui = re.sub(r"[^0-9A-Fa-f]", "", row[1]).upper()
        if re.fullmatch(r"\d{8}", pin) and len(oui) == 6:
            entries.append((oui, pin))
    return entries


def merge_static(
    static: dict[str, dict[str, list[str]]],
    entries: list[tuple[str, str]],
    source_id: str,
) -> None:
    for oui, pin in entries:
        pin_map = static.setdefault(oui, {})
        sources = pin_map.setdefault(pin, [])
        if source_id not in sources:
            sources.append(source_id)


def parse_openwrt_csv(text: str) -> list[dict[str, str]]:
    fields = (
        "name", "brand", "model", "version", "device_type", "openwrt_release",
        "openwrt_target", "soc", "wlan_hardware", "wifi", "ram_mb", "flash_mb",
        "available_year",
    )
    devices: list[dict[str, str]] = []
    for row in csv.DictReader(text.splitlines()):
        cleaned = {field: (row.get(field) or "").strip() for field in fields}
        if cleaned["brand"] or cleaned["model"]:
            devices.append(cleaned)
    return devices


def parse_drumworks_csv(text: str) -> list[dict[str, str]]:
    fields = (
        "brand", "model", "category", "default_gateway_ip", "default_username",
        "default_password", "credential_type", "confidence", "last_verified",
        "source_url",
    )
    routers: list[dict[str, str]] = []
    for row in csv.DictReader(text.splitlines()):
        cleaned = {field: (row.get(field) or "").strip() for field in fields}
        if cleaned["brand"] or cleaned["model"]:
            routers.append(cleaned)
    return routers


def parse_broadcom_affected_md(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("| Vendor | Product"):
            in_table = True
            continue
        if not in_table:
            continue
        if not stripped.startswith("|"):
            break
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 5:
            continue
        if set(cells[0]) <= set("-: "):
            continue  # separator row
        rows.append({
            "vendor": cells[0],
            "product": cells[1],
            "versions": cells[2],
            "confirmed": cells[3],
            "isps": cells[4].replace("<br>", "; "),
        })
    return rows


def parse_kcdtv_wpspin(text: str) -> tuple[list[tuple[str, str]], list[dict[str, object]]]:
    """Extract OUI-prefix -> literal default PINs and device metadata from kcdtv's case table."""
    start = text.find("case $CHECKBSSID in")
    end = text.find("\nesac", start)
    if start < 0 or end < 0:
        return [], []
    body = text[start:end]
    entries: list[tuple[str, str]] = []
    devices: list[dict[str, object]] = []
    for chunk in re.split(r"(?m)^\s*;;.*$", body):
        pattern = re.search(r"(?m)^\s*((?:[0-9A-F]{6}\s*\|\s*)*[0-9A-F]{6})\s*\)", chunk)
        if not pattern:
            continue
        prefixes = [p.strip() for p in pattern.group(1).split("|")]
        if re.search(r"UNKNOWN=2\b", chunk):
            continue  # upstream marks these as unsupported
        literal_pins = re.findall(r"(?m)^\s*PIN\d*=(\d{8})\b", chunk)
        unique_pins = list(dict.fromkeys(literal_pins))
        for prefix in prefixes:
            for pin in unique_pins:
                entries.append((prefix, pin))
        brand = re.findall(r'FABRICANTE="([^"]*)"', chunk)
        model = re.findall(r'MODEL="([^"]*)"', chunk)
        ssid = re.findall(r'DEFAULTSSID="([^"]*)"', chunk)
        devices.append({
            "prefixes": prefixes,
            "brand": " | ".join(dict.fromkeys(brand)),
            "model": " | ".join(dict.fromkeys(model)),
            "default_ssid": " | ".join(dict.fromkeys(ssid)),
            "static_pins": unique_pins,
            "dynamic_algorithm": bool(re.search(r"(?m)^\s*(?:CHECKSUM|ZAOMODE)\b", chunk))
            and not unique_pins,
        })
    return entries, devices


def parse_dlink_sequence(text: str) -> list[str]:
    """Extract 3WiFi's 5000-entry D-Link PIN sequence table."""
    match = re.search(r"array\s*\((.*?)\)\s*;", text, re.S)
    if not match:
        return []
    return [str(int(n)).zfill(8) for n in re.findall(r"\b\d+\b", match.group(1))]


def parse_broadcom_indicators(text: str) -> dict[str, Any]:
    """Extract the WPS identity markers from qkaiser/broadcom-wps' fingerprint script."""
    ie = re.search(r'BROADCOM_IE_PREFIX\s*=\s*bytes\.fromhex\("([0-9a-fA-F]+)"\)', text)
    uuid = re.search(r'FIXED_WPS_UUID\s*=\s*bytes\.fromhex\("([0-9a-fA-F]+)"\)', text)
    return {
        "control_ie_prefix": ie.group(1).upper() if ie else None,
        "fixed_wps_uuid": uuid.group(1).upper() if uuid else None,
        "identity_defaults": {
            "vendor": ["Broadcom"],
            "model": ["Broadcom", "BroadcomAP"],
            "model_number": ["1234", "123456"],
            "device_name": ["BroadcomAP"],
        },
    }


def main() -> int:
    wpspin_html = RAW_ROOT / "3wifi-wpspin" / "wpspin.html"
    airgeddon_db = RAW_ROOT / "airgeddon-known-pins" / "known_pins.db"
    default_csv = RAW_ROOT / "default-wps-pins" / "pins.csv"
    wipwn_csv = RAW_ROOT / "wipwn-pins" / "pins.csv"
    openwrt_csv = RAW_ROOT / "openwrt-device-data" / "openwrt-devices-2026-12-07.csv"
    drumworks_csv = RAW_ROOT / "drumworks-router-default-passwords" / "routers.csv"
    broadcom_readme = RAW_ROOT / "broadcom-wps-fingerprint" / "README.md"
    kcdtv_sh = RAW_ROOT / "kcdtv-wpspin" / "WPSPIN.sh"
    dlink_php = RAW_ROOT / "3wifi-wpspin" / "dlink_seq.php"
    broadcom_py = RAW_ROOT / "broadcom-wps-fingerprint" / "broadcom_fingerprint.py"
    missing = [
        str(p) for p in (
            wpspin_html, airgeddon_db, default_csv, wipwn_csv,
            openwrt_csv, drumworks_csv, broadcom_readme,
            kcdtv_sh, dlink_php, broadcom_py,
        )
        if not p.is_file()
    ]
    if missing:
        print("Faltan fuentes en caché:", ", ".join(missing), file=sys.stderr)
        print("Ejecuta antes: python3 scripts/fetch_sources.py", file=sys.stderr)
        return 1

    prefixes, models, unknown_algos = parse_3wifi_html(wpspin_html.read_text(encoding="utf-8"))
    if unknown_algos:
        print("Aviso: algoritmos de 3WiFi sin implementar en augur.algorithms:", sorted(unknown_algos),
              file=sys.stderr)

    airgeddon_entries = parse_airgeddon(airgeddon_db.read_text(encoding="utf-8", errors="ignore"))
    default_text = default_csv.read_text(encoding="utf-8", errors="ignore")
    default_entries = parse_default_pins_csv(default_text)
    default_total_rows = sum(1 for row in csv.reader(default_text.splitlines()) if any(cell.strip() for cell in row))
    wipwn_text = wipwn_csv.read_text(encoding="utf-8", errors="ignore")
    wipwn_entries = parse_default_pins_csv(wipwn_text)
    wipwn_total_rows = sum(1 for row in csv.reader(wipwn_text.splitlines()) if any(cell.strip() for cell in row))
    openwrt_devices = parse_openwrt_csv(openwrt_csv.read_text(encoding="utf-8", errors="ignore"))
    drumworks_routers = parse_drumworks_csv(drumworks_csv.read_text(encoding="utf-8", errors="ignore"))
    broadcom_affected = parse_broadcom_affected_md(
        broadcom_readme.read_text(encoding="utf-8", errors="ignore")
    )
    kcdtv_entries, kcdtv_devices = parse_kcdtv_wpspin(
        kcdtv_sh.read_text(encoding="utf-8", errors="ignore")
    )
    dlink_sequence = parse_dlink_sequence(
        dlink_php.read_text(encoding="utf-8", errors="ignore")
    )
    broadcom_indicators = parse_broadcom_indicators(
        broadcom_py.read_text(encoding="utf-8", errors="ignore")
    )

    static: dict[str, dict[str, list[str]]] = {}
    merge_static(static, airgeddon_entries, "airgeddon")
    merge_static(static, default_entries, "default-wps-pins")
    merge_static(static, wipwn_entries, "wipwn")
    merge_static(static, kcdtv_entries, "kcdtv-wpspin")
    for pins in static.values():
        for sources in pins.values():
            sources.sort()

    invalid_checksum = sum(
        1 for entries in (airgeddon_entries, default_entries, wipwn_entries, kcdtv_entries)
        for _, pin in entries if not is_valid_pin(pin)
    )

    prefixes.sort(key=lambda item: (item["prefix"], item["algo"]))
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": {
            "algorithm_ids_known": len(ALGORITHMS),
            "prefix_entries": len(prefixes),
            "algorithms_with_prefixes": len({p["algo"] for p in prefixes}),
            "algo_model_hint_groups": len(models),
            "airgeddon_oui_entries": len({oui for oui, _ in airgeddon_entries}),
            "airgeddon_pin_entries": len(airgeddon_entries),
            "default_wps_pins_total_rows": default_total_rows,
            "default_wps_pins_valid_rows": len(default_entries),
            "default_wps_pins_ouis": len({oui for oui, _ in default_entries}),
            "wipwn_total_rows": wipwn_total_rows,
            "wipwn_valid_rows": len(wipwn_entries),
            "wipwn_ouis": len({oui for oui, _ in wipwn_entries}),
            "merged_static_ouis": len(static),
            "merged_static_pin_entries": sum(len(pins) for pins in static.values()),
            "static_invalid_checksum_rows": invalid_checksum,
            "openwrt_devices": len(openwrt_devices),
            "drumworks_routers": len(drumworks_routers),
            "broadcom_affected_rows": len(broadcom_affected),
            "kcdtv_devices": len(kcdtv_devices),
            "kcdtv_pin_entries": len(kcdtv_entries),
            "dlink_sequence_entries": len(dlink_sequence),
            "dlink_sequence_valid_rows": sum(1 for pin in dlink_sequence if is_valid_pin(pin)),
        },
        "prefix_algos": prefixes,
        "algo_models": models,
        "static_pins": static,
        "openwrt_devices": openwrt_devices,
        "default_credentials": drumworks_routers,
        "broadcom_affected": broadcom_affected,
        "kcdtv_devices": kcdtv_devices,
        "dlink_pin_sequence": dlink_sequence,
        "wps_stack_indicators": broadcom_indicators,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(OUT_PATH)
    print(f"knowledge escrito en {OUT_PATH}")
    for key, value in payload["stats"].items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
