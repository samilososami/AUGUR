"""Feature extraction for AUGUR's tiny offline neural model.

The encoder uses deterministic hashed character n-grams (no learned tokenizer
and no external NLP dependency) plus explicit protocol/state flags. Candidate
features encode which known generator/table produced each PIN and the
baseline evidence around it.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any

import numpy as np

from .algorithms import ALGORITHMS, is_valid_pin
from .contract import Observation

FEATURE_VERSION = 1
NGRAM_DIM = 192

ALGO_IDS: tuple[str, ...] = tuple(sorted(ALGORITHMS))
ALGO_INDEX: dict[str, int] = {algo_id: i for i, algo_id in enumerate(ALGO_IDS)}
TABLE_IDS: tuple[str, ...] = ("airgeddon", "default-wps-pins")
TABLE_INDEX: dict[str, int] = {table_id: i for i, table_id in enumerate(TABLE_IDS)}

# BSSID bytes (6) + presence/state/availability flags.
OBS_NUMERIC_NAMES: tuple[str, ...] = (
    "has_ssid",
    "has_wps",
    "wps_present",
    "wps_locked",
    "wps_has_manufacturer",
    "wps_has_model_name",
    "wps_has_model_number",
    "wps_has_device_name",
    "wps_has_serial",
    "has_m1",
    "m1_has_manufacturer",
    "m1_has_model_name",
    "m1_has_serial",
    "wps_state_configured",
    "config_has_pbc",
    "config_has_label",
    "bssid_locally_administered",
    "freq_24",
    "freq_5",
    "freq_known",
    "m1_has_public_key",
    "m1_has_enrollee_nonce",
    "wps_pin_default_id",
)
OBS_NUMERIC_DIM = 6 + len(OBS_NUMERIC_NAMES)
OBS_FEATURE_DIM = NGRAM_DIM + OBS_NUMERIC_DIM

CAND_SCALAR_NAMES: tuple[str, ...] = (
    "has_algorithm",
    "log_weight",
    "pool_probability",
    "prefix_specificity",
    "model_hint_match",
    "checksum_valid",
    "log_pool_size",
    "serial_required_algorithm",
    "static_only",
)
CAND_FEATURE_DIM = len(ALGO_IDS) + len(TABLE_IDS) + len(CAND_SCALAR_NAMES)


def _has(value: str | None) -> float:
    return 1.0 if value is not None and str(value).strip() else 0.0


def _add_text_ngrams(vec: np.ndarray, text: str | None, weight: float) -> None:
    if not text:
        return
    low = str(text).strip().lower()[:96]
    if not low:
        return
    for token in re.split(r"[^0-9a-z]+", low):
        if len(token) < 2:
            continue
        h = zlib.crc32(("w:" + token).encode("utf-8"))
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[h % NGRAM_DIM] += sign * weight * 0.8
    padded = f"^{low}$"
    for i in range(max(0, len(padded) - 2)):
        h = zlib.crc32(("g:" + padded[i:i + 3]).encode("utf-8"))
        sign = 1.0 if (h >> 16) & 1 else -1.0
        vec[h % NGRAM_DIM] += sign * weight * 0.5


def _numeric_features(obs: Observation) -> list[float]:
    raw = obs.bssid.replace(":", "")
    bssid_bytes = [int(raw[i:i + 2], 16) / 255.0 for i in range(0, 12, 2)]
    w = obs.wps
    m = obs.m1
    config_methods = [c.lower() for c in ((w.config_methods if w else None) or [])]
    methods_joined = " ".join(config_methods)
    freq = obs.freq_mhz
    freq_24 = 1.0 if freq is not None and 2400 <= freq <= 2500 else 0.0
    freq_5 = 1.0 if freq is not None and 4900 <= freq <= 5900 else 0.0
    flags = [
        _has(obs.ssid),
        1.0 if w is not None else 0.0,
        1.0 if w is not None and w.present else 0.0,
        1.0 if w is not None and w.ap_setup_locked is True else 0.0,
        _has(w.manufacturer if w else None),
        _has(w.model_name if w else None),
        _has(w.model_number if w else None),
        _has(w.device_name if w else None),
        _has(w.serial_number if w else None),
        1.0 if m is not None else 0.0,
        _has(m.manufacturer if m else None),
        _has(m.model_name if m else None),
        _has(m.serial_number if m else None),
        1.0 if w is not None and w.state == 2 else 0.0,
        1.0 if "pbc" in methods_joined or "push" in methods_joined else 0.0,
        1.0 if "label" in methods_joined else 0.0,
        1.0 if (int(raw[0:2], 16) & 0x02) else 0.0,
        freq_24,
        freq_5,
        1.0 if freq is not None else 0.0,
        _has(m.public_key if m else None),
        _has(m.enrollee_nonce if m else None),
        1.0 if w is not None and w.device_password_id == 0 else 0.0,
    ]
    return bssid_bytes + flags


def observation_features(obs: Observation) -> np.ndarray:
    """Return a fixed-size float32 vector for a router observation."""
    vec = np.zeros(OBS_FEATURE_DIM, dtype=np.float32)
    _add_text_ngrams(vec, obs.ssid, 1.0)
    _add_text_ngrams(vec, obs.bssid, 1.2)
    for source in (obs.wps, obs.m1):
        if source is None:
            continue
        _add_text_ngrams(vec, source.manufacturer, 1.1)
        _add_text_ngrams(vec, source.model_name, 1.4)
        _add_text_ngrams(vec, source.model_number, 1.2)
        _add_text_ngrams(vec, source.device_name, 1.1)
        _add_text_ngrams(vec, source.serial_number, 0.8)
        for ext in (source.vendor_extensions or []):
            _add_text_ngrams(vec, ext, 0.5)
    if obs.m1 is not None:
        _add_text_ngrams(vec, obs.m1.uuid, 0.6)
    if obs.wps is not None:
        _add_text_ngrams(vec, obs.wps.uuid, 0.6)

    norm = float(np.linalg.norm(vec[:NGRAM_DIM]))
    if norm > 0:
        vec[:NGRAM_DIM] /= norm
    numeric = _numeric_features(obs)
    if len(numeric) != OBS_NUMERIC_DIM:
        raise RuntimeError("dimensión numérica de observación inconsistente")
    vec[NGRAM_DIM:] = numeric
    return vec


def candidate_features(candidates: dict[str, dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Return sorted PINs and their candidate-feature matrix.

    One row per candidate. Features cover algorithm membership, static-table
    provenance, baseline weight/evidence, prefix specificity and checksum state.
    """
    pins = sorted(candidates)
    if not pins:
        return [], np.zeros((0, CAND_FEATURE_DIM), dtype=np.float32)
    total_weight = sum(float(candidates[p].get("weight", 0.0)) for p in pins) or 1.0
    pool_size = len(pins)
    base = len(ALGO_IDS) + len(TABLE_IDS)
    matrix = np.zeros((pool_size, CAND_FEATURE_DIM), dtype=np.float32)
    for row, pin in enumerate(pins):
        entry = candidates[pin]
        for algo_id in entry.get("algorithms", []):
            idx = ALGO_INDEX.get(algo_id)
            if idx is not None:
                matrix[row, idx] = 1.0
        for table_id in entry.get("tables", []):
            idx = TABLE_INDEX.get(table_id)
            if idx is not None:
                matrix[row, len(ALGO_IDS) + idx] = 1.0
        algos = entry.get("algorithms", [])
        weight = max(0.0, float(entry.get("weight", 0.0)))
        scalars = (
            1.0 if algos else 0.0,
            min(1.0, math.log1p(weight) / 3.0),
            weight / total_weight,
            min(1.0, float(entry.get("prefix_len", 0)) / 12.0),
            1.0 if entry.get("model_match") else 0.0,
            1.0 if is_valid_pin(pin) else 0.0,
            math.log1p(pool_size) / 5.0,
            1.0 if any(
                a in ALGORITHMS and ALGORITHMS[a].requires_serial for a in algos
            ) else 0.0,
            1.0 if not algos else 0.0,
        )
        matrix[row, base:] = scalars
    return pins, matrix
