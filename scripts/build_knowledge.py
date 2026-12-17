#!/usr/bin/env python3
"""Compile downloaded sources into data/cache/knowledge.json.

Ingests the 3WiFi WPSPIN page (prefix -> algorithm catalog and model hints),
airgeddon's known_pins.db and Default-WPS-PINs pins.csv (OUI -> static PINs).
The generated file stays in the git-ignored cache; see data/sources.json.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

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


def main() -> int:
    wpspin_html = RAW_ROOT / "3wifi-wpspin" / "wpspin.html"
    airgeddon_db = RAW_ROOT / "airgeddon-known-pins" / "known_pins.db"
    default_csv = RAW_ROOT / "default-wps-pins" / "pins.csv"
    missing = [str(p) for p in (wpspin_html, airgeddon_db, default_csv) if not p.is_file()]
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

    static: dict[str, dict[str, list[str]]] = {}
    merge_static(static, airgeddon_entries, "airgeddon")
    merge_static(static, default_entries, "default-wps-pins")
    for pins in static.values():
        for sources in pins.values():
            sources.sort()

    invalid_checksum = sum(
        1 for entries in (airgeddon_entries, default_entries) for _, pin in entries
        if not is_valid_pin(pin)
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
            "merged_static_ouis": len(static),
            "merged_static_pin_entries": sum(len(pins) for pins in static.values()),
            "static_invalid_checksum_rows": invalid_checksum,
        },
        "prefix_algos": prefixes,
        "algo_models": models,
        "static_pins": static,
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
