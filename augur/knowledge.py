"""Reader for the generated knowledge cache.

The cache is built by scripts/build_knowledge.py from third-party sources listed
in data/sources.json. It is intentionally not committed to git: some upstream
tables are GPL-licensed and are fetched locally by the user.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_GENERIC_MODEL_TOKENS = {
    "router", "gateway", "modem", "wireless", "wifi", "wps", "adsl", "adsl2",
    "fiber", "fibre", "broadband", "home", "series", "dual", "band", "plus",
    "wire", "range", "extender", "access", "point", "dir", "dap", "dsl",
    "rev", "ver", "new", "pro", "max",
}


def _tokens(value: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", value.casefold()) if len(t) >= 2]


@dataclass(frozen=True)
class PrefixMapping:
    prefix: str
    algo: str


class KnowledgeBase:
    def __init__(self, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise ValueError("knowledge debe ser un objeto JSON")
        try:
            raw_prefixes = data.get("prefix_algos", [])
            self._prefixes = sorted(
                [PrefixMapping(str(e["prefix"]).upper(), str(e["algo"])) for e in raw_prefixes],
                key=lambda m: (-len(m.prefix), m.prefix, m.algo),
            )
            raw_models = data.get("algo_models", {})
            self._algo_models = {
                str(algo): [str(line) for line in lines]
                for algo, lines in raw_models.items()
            }
            raw_static = data.get("static_pins", {})
            self._static_pins: dict[str, dict[str, list[str]]] = {}
            for oui, pins in raw_static.items():
                if not isinstance(pins, dict):
                    raise ValueError(f"static_pins[{oui!r}] debe ser un objeto")
                self._static_pins[str(oui).upper()] = {
                    str(pin): sorted({str(src) for src in sources})
                    for pin, sources in pins.items()
                }
            raw_credentials = data.get("default_credentials", [])
            self._default_credentials = [
                dict(row) for row in raw_credentials if isinstance(row, dict)
            ]
            raw_indicators = data.get("wps_stack_indicators", {})
            self._wps_stack_indicators = dict(raw_indicators) if isinstance(raw_indicators, dict) else {}
            self._openwrt_devices = [
                dict(row) for row in data.get("openwrt_devices", []) if isinstance(row, dict)
            ]
            self._kcdtv_devices = [
                dict(row) for row in data.get("kcdtv_devices", []) if isinstance(row, dict)
            ]
            self._broadcom_affected = [
                dict(row) for row in data.get("broadcom_affected", []) if isinstance(row, dict)
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"knowledge cache malformada: {exc}") from exc
        self.stats = data.get("stats", {})

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeBase":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8")))

    def match_prefix(self, bssid_colon: str) -> list[PrefixMapping]:
        """Return every catalog prefix that matches the normalized BSSID."""
        bssid = bssid_colon.upper()
        out: list[PrefixMapping] = []
        seen: set[tuple[str, str]] = set()
        for mapping in self._prefixes:
            if bssid.startswith(mapping.prefix) and (mapping.prefix, mapping.algo) not in seen:
                seen.add((mapping.prefix, mapping.algo))
                out.append(mapping)
        return out

    def lookup_static(self, oui: str) -> dict[str, list[str]]:
        return self._static_pins.get(oui.upper(), {})

    def prefix_mappings(self) -> list[PrefixMapping]:
        return list(self._prefixes)

    def static_table(self) -> dict[str, dict[str, list[str]]]:
        return {oui: {pin: list(sources) for pin, sources in pins.items()}
                for oui, pins in self._static_pins.items()}

    def model_hints(self, algo_id: str) -> list[str]:
        return list(self._algo_models.get(algo_id, []))

    def default_credentials(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._default_credentials]

    def wps_stack_indicators(self) -> dict[str, Any]:
        return dict(self._wps_stack_indicators)

    def openwrt_devices(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._openwrt_devices]

    def kcdtv_devices(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._kcdtv_devices]

    def broadcom_affected(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._broadcom_affected]

    def lookup_default_credentials(
        self,
        identifiers: list[str],
        brand_hint: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Match router identifiers (SSID, model, M1 fields, hints) against default admin credentials."""
        texts = [t for t in (identifiers or []) if isinstance(t, str) and t.strip()]
        if brand_hint:
            texts.append(brand_hint)
        if not texts:
            return []
        compact_ids = [re.sub(r"[^a-z0-9]+", "", t.casefold()) for t in texts]
        id_tokens = {tok for t in texts for tok in _tokens(t)}
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for index, row in enumerate(self._default_credentials):
            brand = str(row.get("brand") or "").strip()
            model = str(row.get("model") or "").strip()
            if not brand and not model:
                continue
            brand_tokens = [t for t in _tokens(brand) if len(t) >= 3]
            brand_norm = re.sub(r"[^a-z0-9]+", "", brand.casefold())
            brand_hit = bool(brand_hint and brand.casefold() in brand_hint.casefold()) or any(
                b in compact for b in (brand_norm, *brand_tokens) if len(b) >= 3 for compact in compact_ids
            )
            core = re.sub(r"\([^)]*\)", " ", model)
            core = re.sub(re.escape(brand), " ", core, flags=re.I) if brand else core
            core_norm = re.sub(r"[^a-z0-9]+", "", core.casefold())
            if len(core_norm) < 2:
                continue
            model_tokens = [
                t for t in _tokens(core)
                if len(t) >= 4 and t not in _GENERIC_MODEL_TOKENS
                and t not in {bt.casefold() for bt in brand_tokens}
            ]
            score = 0
            if len(core_norm) >= 4 and core_norm in compact_ids:
                score += 5
            elif len(core_norm) >= 4 and any(
                len(cid) >= 5 and cid in core_norm for cid in compact_ids
            ):
                score += 4
            if any(tok in id_tokens for tok in model_tokens):
                score += 2
            if brand_hit:
                score += 1
            if score >= 4:
                scored.append((score, -index, {
                    "brand": brand,
                    "model": model,
                    "category": row.get("category", ""),
                    "default_gateway_ip": row.get("default_gateway_ip", ""),
                    "default_username": row.get("default_username", ""),
                    "default_password": row.get("default_password", ""),
                    "credential_type": row.get("credential_type", ""),
                    "confidence": row.get("confidence", ""),
                    "last_verified": row.get("last_verified", ""),
                    "source_url": row.get("source_url", ""),
                }))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [row for _, _, row in scored[:limit]]
