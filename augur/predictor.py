"""Deterministic baseline predictor.

This phase-1 implementation only combines the curated catalog, static tables
and known formulas. The neural router-profile and PIN-ranking heads will plug
into the same input/output contract. Baseline probabilities are normalized
heuristic weights, not calibrated success probabilities: the output sets
``calibrated: false`` until the trained model replaces them.
"""
from __future__ import annotations

from typing import Any

from .algorithms import ALGORITHMS, generate_pin, is_valid_pin, normalize_mac
from .contract import Observation, SCHEMA_VERSION, resolve_max_candidates
from .knowledge import KnowledgeBase, PrefixMapping

MSG_INSUFFICIENT = (
    "No hay evidencia suficiente de que este router tenga un PIN predecible "
    "con los datos disponibles."
)
MSG_NOT_AVAILABLE = "WPS no está disponible en este router; no hay PIN que predecir."
MSG_LOCKED = "WPS está bloqueado en el router; no se puede intentar ahora."
MSG_PREDICTED = "PIN predecible a partir de evidencia conocida del router."

_MODEL_STOPWORDS = {
    "router", "wireless", "wifi", "wps", "default", "unknown", "internet",
    "gateway", "modem", "network", "device",
}


def _first_nonempty(*values: str | None) -> str | None:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _model_values(obs: Observation) -> list[str]:
    values: list[str] = []
    for source in (obs.wps, obs.m1):
        if source is None:
            continue
        for value in (source.model_name, source.model_number, source.device_name):
            if value and str(value).strip():
                cleaned = str(value).strip()
                if cleaned not in values:
                    values.append(cleaned)
    return values


def _matches_model_hint(model_values: list[str], hints: list[str]) -> bool:
    for value in model_values:
        low = value.strip().lower()
        if len(low) < 3 or low in _MODEL_STOPWORDS:
            continue
        for hint in hints:
            if low in hint.lower():
                return True
    return False


def _add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _router_section(obs: Observation, matches: list[PrefixMapping], kb: KnowledgeBase) -> dict[str, Any]:
    prefixes: list[str] = []
    algo_ids: list[str] = []
    hints: list[str] = []
    for match in matches:
        algo = ALGORITHMS.get(match.algo)
        if algo is None or algo.kind == "null":
            continue
        _add_unique(prefixes, match.prefix)
        if match.algo not in algo_ids:
            algo_ids.append(match.algo)
            for hint in kb.model_hints(match.algo):
                _add_unique(hints, hint)
    return {
        "bssid": obs.bssid,
        "oui": obs.oui,
        "ssid": obs.ssid,
        "matched_prefixes": prefixes,
        "matched_algorithms": [
            {"id": aid, "name": ALGORITHMS[aid].name} for aid in algo_ids
        ],
        "profile": {
            "brand": None,
            "model_family": None,
            "chipset": None,
            "wps_stack": None,
            "confidence": None,
            "model_hints": hints[:20],
        },
    }


def _base_output(
    router: dict[str, Any],
    cap: int,
    verdict: str,
    reason_code: str,
    message: str,
    candidates: list[dict[str, Any]],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "reason_code": reason_code,
        "message": message,
        "candidates": candidates[:cap],
        "actions": actions,
        "max_candidates": cap,
        "calibrated": False,
        "router": router,
    }


def predict(
    observation: Observation,
    kb: KnowledgeBase,
    max_candidates: int | None = None,
) -> dict[str, Any]:
    cap = resolve_max_candidates(max_candidates)
    matches = kb.match_prefix(observation.bssid)
    router = _router_section(observation, matches, kb)

    if observation.wps is not None and (
        observation.wps.present is False or observation.wps.enabled is False
    ):
        return _base_output(
            router, cap, "not_predictable", "wps_disabled_or_absent",
            MSG_NOT_AVAILABLE, [], [],
        )

    if observation.wps is not None and observation.wps.ap_setup_locked is True:
        return _base_output(
            router, cap, "wait_unlock", "wps_locked", MSG_LOCKED, [],
            [{
                "type": "wait_unlock",
                "priority": 1,
                "reason": "El AP anuncia AP setup locked; reintentar más tarde.",
            }],
        )

    serial = _first_nonempty(
        observation.m1.serial_number if observation.m1 else None,
        observation.wps.serial_number if observation.wps else None,
    )
    model_values = _model_values(observation)
    mac_int = normalize_mac(observation.bssid)

    candidates: dict[str, dict[str, Any]] = {}

    def add_candidate(
        pin: str,
        weight: float,
        *,
        algorithm_id: str | None = None,
        table_id: str | None = None,
        evidence: str | None = None,
    ) -> None:
        if not pin or len(pin) != 8 or not pin.isdigit():
            return
        valid = is_valid_pin(pin)
        if not valid:
            weight *= 0.25
        entry = candidates.setdefault(pin, {
            "weight": 0.0,
            "algorithms": [],
            "tables": [],
            "evidence": [],
        })
        entry["weight"] += weight
        if algorithm_id:
            _add_unique(entry["algorithms"], algorithm_id)
        if table_id:
            _add_unique(entry["tables"], table_id)
        if evidence:
            _add_unique(entry["evidence"], evidence)
        if not valid:
            _add_unique(entry["evidence"], "checksum WPS inválido en el dato de origen")

    seen_algorithms: set[str] = set()
    for match in matches:
        if match.algo in seen_algorithms:
            continue
        seen_algorithms.add(match.algo)
        algo = ALGORITHMS.get(match.algo)
        if algo is None or algo.kind == "null":
            continue
        pin = generate_pin(match.algo, mac_int, serial)
        if not pin:
            continue
        hints = kb.model_hints(match.algo)
        # A prefix-matched generator is much stronger evidence than a bare
        # OUI entry in a static table, which may list defaults for several
        # models sharing the same OUI.
        weight = 6.0 + (0.5 if len(match.prefix) >= 10 else 0.0)
        evidence = [f"prefijo {match.prefix} -> {algo.name} (catálogo 3WiFi)"]
        if _matches_model_hint(model_values, hints):
            weight += 2.0
            evidence.append("el modelo declarado encaja con las pistas del catálogo para este algoritmo")
        add_candidate(pin, weight, algorithm_id=match.algo, evidence=evidence[0])
        for line in evidence[1:]:
            if pin in candidates:
                _add_unique(candidates[pin]["evidence"], line)

    static_pins = kb.lookup_static(observation.oui)
    for pin, sources in static_pins.items():
        if not sources:
            continue
        weight = float(len(sources))
        add_candidate(
            pin, weight, table_id=None,
            evidence=f"OUI {observation.oui} en tabla(s) estática(s): {', '.join(sources)}",
        )
        # keep table ids for provenance, independently of the weight
        if pin in candidates:
            for source in sources:
                _add_unique(candidates[pin]["tables"], source)

    if not candidates:
        actions: list[dict[str, Any]] = []
        if observation.m1 is None:
            actions.append({
                "type": "probe_wps_m1",
                "priority": 1,
                "reason": (
                    "Faltan datos de identidad; una sonda M1 puede revelar modelo, "
                    "serial y vendor extension para desambiguar el perfil."
                ),
            })
        else:
            actions.append({
                "type": "pixie_m1_m3",
                "priority": 1,
                "reason": (
                    "Sin candidato determinista; comprobar offline si el PRNG del AP "
                    "es vulnerable a Pixie Dust antes de descartar el objetivo."
                ),
            })
        return _base_output(
            router, cap, "insufficient_evidence",
            "no_known_profile_match", MSG_INSUFFICIENT, [], actions,
        )

    ranked = sorted(candidates.items(), key=lambda item: (-item[1]["weight"], item[0]))
    kept = ranked[:cap]
    total_weight = sum(entry["weight"] for _, entry in kept)
    out_candidates: list[dict[str, Any]] = []
    for pin, entry in kept:
        probability = (entry["weight"] / total_weight) if total_weight > 0 else 0.0
        out_candidates.append({
            "pin": pin,
            "probability": round(probability, 6),
            "checksum_valid": is_valid_pin(pin),
            "algorithms": entry["algorithms"],
            "tables": entry["tables"],
            "evidence": entry["evidence"],
        })
    return _base_output(
        router, cap, "predicted", "known_profile_match",
        MSG_PREDICTED, out_candidates, [],
    )
