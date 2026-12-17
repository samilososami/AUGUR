"""Reader for the generated knowledge cache.

The cache is built by scripts/build_knowledge.py from third-party sources listed
in data/sources.json. It is intentionally not committed to git: some upstream
tables are GPL-licensed and are fetched locally by the user.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
