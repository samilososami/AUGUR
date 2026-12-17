"""Baseline predictor and neural-model integration.

Without a model this module is the deterministic phase-1 baseline (catalog,
static tables and known formulas). With a trained TwoHeadNet it asks the model
for router profile/predictability and candidate ranking while keeping the same
JSON contract. ``calibrated`` stays false until real-device calibration exists.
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


def _credential_identifiers(
    observation: Observation,
    router: dict[str, Any] | None = None,
    brand: str | None = None,
) -> list[str]:
    values: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            cleaned = value.strip()
            if cleaned not in values:
                values.append(cleaned)

    add(observation.ssid)
    for source in (observation.wps, observation.m1):
        if source is None:
            continue
        for field in ("manufacturer", "model_name", "model_number", "device_name"):
            add(getattr(source, field, None))
    if router:
        for hint in router.get("profile", {}).get("model_hints", []):
            add(hint)
    if brand:
        add(brand)
    return values


def _attach_management_defaults(
    router: dict[str, Any],
    observation: Observation,
    kb: KnowledgeBase,
    brand: str | None = None,
) -> dict[str, Any]:
    identifiers = _credential_identifiers(observation, router, brand)
    router["management_defaults"] = kb.lookup_default_credentials(
        identifiers, brand_hint=brand,
    )
    return router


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
    router = {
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
        "management_defaults": [],
    }
    return _attach_management_defaults(router, obs, kb)


def collect_candidate_pool(
    observation: Observation,
    kb: KnowledgeBase,
    matches: list[PrefixMapping] | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate every baseline candidate for an observation.

    Returns a mapping pin -> internal entry with weight, origins and evidence.
    Output formatting (caps, probability normalization) happens in predict().
    """
    if matches is None:
        matches = kb.match_prefix(observation.bssid)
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
        prefix_len: int = 0,
        model_match: bool = False,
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
            "prefix_len": 0,
            "model_match": False,
        })
        entry["weight"] += weight
        entry["prefix_len"] = max(int(entry["prefix_len"]), int(prefix_len))
        entry["model_match"] = bool(entry["model_match"] or model_match)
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
        # Prefix-matched generator is stronger evidence than a bare OUI static
        # table entry, which can list defaults for several models sharing OUI.
        weight = 6.0 + (0.5 if len(match.prefix) >= 10 else 0.0)
        matched_model = _matches_model_hint(model_values, hints)
        evidence = [f"prefijo {match.prefix} -> {algo.name} (catálogo 3WiFi)"]
        if matched_model:
            weight += 2.0
            evidence.append("el modelo declarado encaja con las pistas del catálogo para este algoritmo")
        add_candidate(
            pin, weight, algorithm_id=match.algo, evidence=evidence[0],
            prefix_len=len(match.prefix), model_match=matched_model,
        )
        for line in evidence[1:]:
            if pin in candidates:
                _add_unique(candidates[pin]["evidence"], line)

    for pin, sources in kb.lookup_static(observation.oui).items():
        if not sources:
            continue
        weight = float(len(sources))
        add_candidate(
            pin, weight, table_id=None,
            evidence=f"OUI {observation.oui} en tabla(s) estática(s): {', '.join(sources)}",
        )
        if pin in candidates:
            for source in sources:
                _add_unique(candidates[pin]["tables"], source)
    return candidates


def _actions_without_pool(observation: Observation) -> list[dict[str, Any]]:
    if observation.m1 is None:
        return [{
            "type": "probe_wps_m1",
            "priority": 1,
            "reason": (
                "Faltan datos de identidad; una sonda M1 puede revelar modelo, "
                "serial y vendor extension para desambiguar el perfil."
            ),
        }]
    return [{
        "type": "pixie_m1_m3",
        "priority": 1,
        "reason": (
            "Sin candidato determinista; comprobar offline si el PRNG del AP "
            "es vulnerable a Pixie Dust antes de descartar el objetivo."
        ),
    }]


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


def _apply_model_profile(router: dict[str, Any], model_result: dict[str, Any]) -> dict[str, Any]:
    profile = router["profile"]
    brand = model_result.get("brand")
    family = model_result.get("family")
    profile["brand"] = brand if brand not in (None, "", "UNKNOWN", "OTHER") else None
    if family in ("none", "UNKNOWN", "OTHER", None):
        profile["wps_stack"] = None
    elif family in ALGORITHMS:
        profile["wps_stack"] = ALGORITHMS[family].name
    else:
        profile["wps_stack"] = family
    profile["confidence"] = round(float(model_result["predictability"]), 4)
    profile["predictability"] = round(float(model_result["predictability"]), 6)
    profile["brand_probability"] = round(float(model_result.get("brand_probability", 0.0)), 6)
    profile["wps_stack_confidence"] = round(float(model_result.get("family_probability", 0.0)), 6)
    return router


def _model_info(model_result: dict[str, Any], model: Any) -> dict[str, Any]:
    meta = getattr(model, "meta", {}) or {}
    return {
        "name": meta.get("name", "augur-tiny"),
        "version": meta.get("version", 1),
        "predictability": round(float(model_result["predictability"]), 6),
        "threshold": round(float(getattr(model, "predictability_threshold", 0.5)), 4),
        "brand": model_result.get("brand"),
        "brand_probability": round(float(model_result.get("brand_probability", 0.0)), 6),
        "family": model_result.get("family"),
        "family_probability": round(float(model_result.get("family_probability", 0.0)), 6),
        "calibrated_on_real_data": False,
    }


def predict(
    observation: Observation,
    kb: KnowledgeBase,
    max_candidates: int | None = None,
    model: Any | None = None,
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

    candidates = collect_candidate_pool(observation, kb, matches)

    if not candidates:
        output = _base_output(
            router, cap, "insufficient_evidence",
            "no_known_profile_match", MSG_INSUFFICIENT, [],
            _actions_without_pool(observation),
        )
        if model is not None:
            model_result = model.score(observation, {})
            output["router"] = _attach_management_defaults(
                _apply_model_profile(router, model_result), observation, kb,
                brand=model_result.get("brand"),
            )
            output["model"] = _model_info(model_result, model)
        return output

    if model is not None:
        model_result = model.score(observation, candidates)
        output = _predict_with_model(
            observation, router, candidates, cap, model, model_result, kb=kb,
        )
        return output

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


def _predict_with_model(
    observation: Observation,
    router: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    cap: int,
    model: Any,
    model_result: dict[str, Any],
    kb: KnowledgeBase | None = None,
) -> dict[str, Any]:
    model_router = _apply_model_profile(router, model_result)
    if kb is not None:
        _attach_management_defaults(
            model_router, observation, kb, brand=model_result.get("brand"),
        )
    predictability = float(model_result["predictability"])
    threshold = float(getattr(model, "predictability_threshold", 0.5))
    if predictability < threshold:
        output = _base_output(
            model_router, cap, "insufficient_evidence",
            "model_low_predictability", MSG_INSUFFICIENT, [],
            _actions_without_pool(observation),
        )
        output["model"] = _model_info(model_result, model)
        return output

    out_candidates: list[dict[str, Any]] = []
    for pin, probability in model_result["ranked"][:cap]:
        entry = candidates[pin]
        out_candidates.append({
            "pin": pin,
            "probability": round(float(probability), 6),
            "checksum_valid": is_valid_pin(pin),
            "algorithms": entry["algorithms"],
            "tables": entry["tables"],
            "evidence": entry["evidence"],
        })
    output = _base_output(
        model_router, cap, "predicted", "model_prediction",
        MSG_PREDICTED, out_candidates, [],
    )
    output["model"] = _model_info(model_result, model)
    return output
