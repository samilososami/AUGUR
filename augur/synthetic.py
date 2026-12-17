"""Synthetic bootstrap corpus for phase 2.

Generates reproducible examples from the cached catalog:
  * positives from prefix -> algorithm entries;
  * positives from static OUI -> PIN tables;
  * negatives from OUIs outside the catalog (no predictable evidence).

Labels: brand, WPS family (algorithm id / static_table / none), predictability
and true_pin. This corpus trains the architecture and evaluation harness, but it
is NOT a substitute for authorized lab captures and real feedback.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Any

from .algorithms import ALGORITHMS, generate_pin, normalize_mac
from .contract import Observation
from .knowledge import KnowledgeBase
from .predictor import collect_candidate_pool

BRAND_ALIASES = {
    "d-link": "D-Link", "dlink": "D-Link", "asus": "ASUS", "belkin": "Belkin",
    "trendnet": "TRENDnet", "upvel": "Upvel", "sagemcom": "Sagemcom",
    "huawei": "Huawei", "edimax": "Edimax", "airocon": "Airocon", "zte": "ZTE",
    "zyxel": "ZyXEL", "keenetic": "Keenetic", "vodafone": "Vodafone",
    "livebox": "Livebox", "cisco": "Cisco", "netgear": "NETGEAR",
    "tp-link": "TP-Link", "sercomm": "Sercomm", "kuzomi": "Kuzomi",
    "mitrastar": "MitraStar", "samsung": "Samsung", "sitecom": "Sitecom",
    "arcadyan": "Arcadyan", "broadcomap": "BroadcomAP", "ralinkaps": "RalinkAPS",
}
_SPECIAL_BRANDS = ("OTHER", "UNKNOWN")


def brand_labels() -> list[str]:
    return sorted(set(BRAND_ALIASES.values()) | set(_SPECIAL_BRANDS))


def family_labels(kb: KnowledgeBase) -> list[str]:
    algos = sorted({
        m.algo for m in kb.prefix_mappings()
        if m.algo in ALGORITHMS and ALGORITHMS[m.algo].kind != "null"
    })
    return algos + ["none", "static_table"]


def _clean_hint(hint: str) -> str:
    out = re.sub(r"\s*\(%l10n[^)]*\)", "", hint or "")
    out = re.sub(r"\s+", " ", out).strip()
    return out[:32]


def brand_for_hint(hint: str) -> str:
    cleaned = _clean_hint(hint)
    if not cleaned:
        return "OTHER"
    token = re.split(r"\s+", cleaned)[0].strip(".,:;()[]").lower()
    return BRAND_ALIASES.get(token, "OTHER")


def canonical_catalog_brand(raw: str) -> str:
    base = re.split(r"\s*\(", raw or "")[0].strip()
    token = re.split(r"\s+", base)[0].strip(".,:;()[]").lower() if base else ""
    if token in BRAND_ALIASES:
        return BRAND_ALIASES[token]
    low = base.lower()
    for alias, canonical in BRAND_ALIASES.items():
        if alias and alias in low:
            return canonical
    return "OTHER"


def _catalog_rows(kb: KnowledgeBase) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for device in kb.openwrt_devices():
        rows.append((str(device.get("brand") or ""), str(device.get("model") or "")))
    for router in kb.default_credentials():
        rows.append((str(router.get("brand") or ""), str(router.get("model") or "")))
    for device in kb.kcdtv_devices():
        brand = str(device.get("brand") or "").split(" | ")[0]
        model = str(device.get("model") or "").split(" | ")[0]
        rows.append((brand, model))
    for row in kb.broadcom_affected():
        rows.append((str(row.get("vendor") or ""), str(row.get("product") or "")))
    seen: set[tuple[str, str]] = set()
    unique: list[tuple[str, str]] = []
    for brand, model in rows:
        key = (brand.strip().lower(), model.strip().lower())
        if not key[0] and not key[1]:
            continue
        if key not in seen:
            seen.add(key)
            unique.append((brand.strip(), model.strip()))
    return unique


def _format_bssid(hex12: str) -> str:
    hex12 = hex12.upper()
    return ":".join(hex12[i:i + 2] for i in range(0, 12, 2))


def _bssid_from_prefix(rng: random.Random, prefix: str) -> str:
    hexprefix = re.sub(r"[^0-9A-Fa-f]", "", prefix).upper()
    missing = max(0, 12 - len(hexprefix))
    suffix = "".join(rng.choice("0123456789ABCDEF") for _ in range(missing))
    return _format_bssid((hexprefix + suffix)[:12])


def _random_bssid(rng: random.Random) -> str:
    return _format_bssid("".join(rng.choice("0123456789ABCDEF") for _ in range(12)))


def _make_ssid(rng: random.Random, brand: str, hint: str) -> str:
    tag = rng.choice([
        f"{rng.randint(0, 9999):04d}",
        f"{rng.randint(0, 0xFFFF):04X}",
        f"{rng.randint(10, 99)}",
    ])
    if brand not in _SPECIAL_BRANDS:
        pattern = rng.randrange(4)
        if pattern == 0:
            return f"{brand}_{tag}"
        if pattern == 1:
            return f"{brand}-{tag}"
        if pattern == 2:
            return _clean_hint(hint) or f"{brand}_{tag}"
        return f"{brand} WiFi"
    return rng.choice([f"WLAN_{tag}", f"WiFi-{tag}", f"INTERNET_{tag}", f"Guest_{tag}"])


def _serial_for(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{rng.randint(0, 9999):04d}"
    return f"{rng.randint(0, 0xFFFF):04X}"


def _make_observation(
    rng: random.Random,
    bssid: str,
    *,
    ssid: str,
    hint: str | None,
    brand: str,
    serial: str | None,
    wps_metadata: bool = True,
) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "bssid": bssid,
        "ssid": ssid,
        "freq_mhz": rng.choice([2412, 2437, 2462, 5180, 5220, 5745]),
        "signal_dbm": rng.randint(-82, -32),
        "security": ["WPA2"],
    }
    if wps_metadata:
        wps: dict[str, Any] = {
            "present": True,
            "enabled": True,
            "version": rng.choice(["1.0", "2.0"]),
            "state": 2,
            "ap_setup_locked": False,
            "device_password_id": 0,
            "config_methods": rng.choice(
                [["Label", "PBC"], ["Label"], ["Keypad", "PBC"], ["PBC"]]
            ),
        }
        if hint and rng.random() < 0.75:
            wps["manufacturer"] = brand if brand not in _SPECIAL_BRANDS else None
        wps.pop("manufacturer", None) if wps.get("manufacturer") is None else None
        if hint:
            cleaned = _clean_hint(hint)
            if rng.random() < 0.65 and cleaned:
                wps["model_name"] = cleaned if rng.random() < 0.6 else cleaned.split()[0]
            if rng.random() < 0.45:
                tokens = cleaned.split()
                if tokens:
                    wps["model_number"] = tokens[-1]
            if rng.random() < 0.55 and cleaned:
                wps["device_name"] = cleaned[:32]
            if rng.random() < 0.25:
                wps["vendor_extensions"] = [rng.choice([
                    "00:37:2A:00:01:20", "00:10:18:00:01", "00:0C:43:00:01",
                ])]
        for key in ("manufacturer", "model_name", "model_number", "device_name"):
            if key in wps and not wps[key]:
                wps.pop(key)
        obs["wps"] = wps

        if serial and rng.random() < 0.45:
            m1: dict[str, Any] = {"serial_number": serial}
            if brand not in _SPECIAL_BRANDS and rng.random() < 0.6:
                m1["manufacturer"] = brand
            if hint and rng.random() < 0.5:
                m1["model_name"] = _clean_hint(hint)[:32]
            if rng.random() < 0.25:
                m1["public_key"] = "00" * 192
                m1["enrollee_nonce"] = "00" * 16
            obs["m1"] = m1
        if serial and not any(
            (s or {}).get("serial_number") == serial
            for s in (obs.get("wps"), obs.get("m1"))
        ):
            obs["wps"]["serial_number"] = serial
    return obs


def oui_of_bssid(bssid: str) -> str:
    return bssid.replace(":", "").upper()[:6]


def split_for_oui(oui: str) -> str:
    digest = hashlib.blake2b(oui.upper().encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def build_examples(
    kb: KnowledgeBase,
    *,
    seed: int = 42,
    positives_per_prefix: int = 4,
    static_per_oui: int = 2,
    negatives: int = 900,
    catalog_devices: int = 0,
) -> list[dict[str, Any]]:
    """Build the synthetic dataset; deterministic for a given seed and KB.

    ``catalog_devices > 0`` adds that many outside-catalog examples per router
    from the OpenWrt/Drumworks/kcdtv/Broadcom metadata tables so the device
    catalog is also represented as negative (no predictable PIN evidence) rows.
    """
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    prefix_ouis = {m.prefix.replace(":", "")[:6].upper() for m in kb.prefix_mappings()}
    static_table = kb.static_table()
    static_ouis = set(static_table)
    excluded_ouis = prefix_ouis | static_ouis

    def add_example(
        obs: dict[str, Any],
        *,
        brand: str,
        family: str,
        predictable: int,
        true_pin: str | None,
        source: str,
        oui: str,
    ) -> bool:
        observation = Observation.from_dict(obs)
        pool = collect_candidate_pool(observation, kb)
        if predictable and (not true_pin or true_pin not in pool):
            return False
        if not predictable and pool:
            return False
        if brand not in brand_labels():
            brand = "OTHER"
        examples.append({
            "observation": obs,
            "brand": brand,
            "family": family,
            "predictable": int(predictable),
            "true_pin": true_pin,
            "source": source,
            "oui": oui,
            "split": split_for_oui(oui),
        })
        return True

    # 1) Prefix -> algorithm positives.
    prefix_keys = sorted({(m.prefix, m.algo) for m in kb.prefix_mappings()})
    for prefix, algo_id in prefix_keys:
        algo = ALGORITHMS.get(algo_id)
        if algo is None or algo.kind == "null":
            continue
        hints = [h for h in kb.model_hints(algo_id) if _clean_hint(h)]
        for _ in range(positives_per_prefix):
            bssid = _bssid_from_prefix(rng, prefix)
            mac_int = normalize_mac(bssid)
            hint = rng.choice(hints) if hints else algo.name
            brand = brand_for_hint(hint)
            if algo.requires_serial or rng.random() < 0.55:
                serial = _serial_for(rng)
            else:
                serial = None
            true_pin = generate_pin(algo_id, mac_int, serial)
            if true_pin is None:
                continue
            obs = _make_observation(
                rng, bssid, ssid=_make_ssid(rng, brand, hint), hint=hint,
                brand=brand, serial=serial,
            )
            # Keep serial visible for serial-dependent generators.
            if algo.requires_serial:
                obs.setdefault("wps", {})["serial_number"] = serial
            add_example(
                obs, brand=brand, family=algo_id, predictable=1,
                true_pin=true_pin, source="prefix", oui=oui_of_bssid(bssid),
            )

    # 2) Static table positives (OUI -> PIN).
    for oui in sorted(static_table):
        pins = sorted(static_table[oui])
        if not pins:
            continue
        for _ in range(static_per_oui):
            bssid = _format_bssid(oui + "".join(
                rng.choice("0123456789ABCDEF") for _ in range(6)
            ))
            true_pin = rng.choice(pins)
            obs = _make_observation(
                rng, bssid, ssid=_make_ssid(rng, "UNKNOWN", ""), hint=None,
                brand="UNKNOWN", serial=None,
            )
            add_example(
                obs, brand="UNKNOWN", family="static_table", predictable=1,
                true_pin=true_pin, source="static", oui=oui,
            )

    # 3) Outside-catalog negatives (no predictable evidence).
    made = 0
    attempts = 0
    while made < negatives and attempts < negatives * 50:
        attempts += 1
        oui = "".join(rng.choice("0123456789ABCDEF") for _ in range(6))
        if oui in excluded_ouis:
            continue
        bssid = _format_bssid(oui + "".join(
            rng.choice("0123456789ABCDEF") for _ in range(6)
        ))
        obs = _make_observation(
            rng, bssid, ssid=_make_ssid(rng, "UNKNOWN", ""),
            hint=rng.choice(["Generic Router", "Home Gateway", "ISP Router"]),
            brand="UNKNOWN", serial=None,
        )
        if add_example(
            obs, brand="UNKNOWN", family="none", predictable=0,
            true_pin=None, source="negative", oui=oui,
        ):
            made += 1

    # 4) Optional router catalog metadata (OpenWrt, Drumworks, kcdtv, Broadcom)
    # as additional no-evidence examples with realistic brand/model strings.
    if catalog_devices > 0:
        for brand_raw, model_raw in _catalog_rows(kb):
            brand_label = canonical_catalog_brand(brand_raw)
            for _ in range(catalog_devices):
                oui = ""
                for _attempt in range(20):
                    candidate = "".join(rng.choice("0123456789ABCDEF") for _ in range(6))
                    if candidate not in excluded_ouis:
                        oui = candidate
                        break
                if not oui:
                    continue
                bssid = _format_bssid(oui + "".join(
                    rng.choice("0123456789ABCDEF") for _ in range(6)
                ))
                tag = rng.choice([f"{rng.randint(0, 9999):04d}", f"{rng.randint(0, 0xFFFF):04X}"])
                if model_raw and rng.random() < 0.45:
                    ssid = f"{model_raw[:24]}_{tag}"
                elif brand_raw and rng.random() < 0.7:
                    ssid = f"{brand_raw[:20]}_{tag}"
                else:
                    ssid = rng.choice([f"WiFi-{tag}", f"INTERNET_{tag}", f"Home_{tag}"])
                obs = _make_observation(
                    rng, bssid, ssid=ssid, hint=None, brand="UNKNOWN", serial=None,
                )
                wps = obs.get("wps")
                if isinstance(wps, dict):
                    if brand_raw and rng.random() < 0.7:
                        wps["manufacturer"] = brand_raw[:64]
                    if model_raw and rng.random() < 0.7:
                        wps["model_name"] = model_raw[:64]
                    if model_raw and rng.random() < 0.4:
                        tokens = model_raw.split()
                        if tokens:
                            wps["model_number"] = tokens[-1][:32]
                add_example(
                    obs, brand=brand_label, family="none", predictable=0,
                    true_pin=None, source="catalog_device", oui=oui,
                )

    rng.shuffle(examples)
    return examples
