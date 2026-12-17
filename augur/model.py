"""Tiny two-head neural model for AUGUR (NumPy only).

Shared encoder (observation -> latent vector) with:
  * router head: brand logits, WPS-family/algorithm logits, predictability logit;
  * PIN head: candidate ranker over the deterministic candidate pool.

Weights live in a single compressed .npz file together with a JSON metadata
string, so inference does not require pickle or a heavyweight ML framework.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .contract import Observation
from .features import (
    ALGO_IDS,
    CAND_FEATURE_DIM,
    CAND_SCALAR_NAMES,
    OBS_FEATURE_DIM,
    candidate_features,
    observation_features,
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


class TwoHeadNet:
    def __init__(self, params: dict[str, np.ndarray], meta: dict[str, Any]):
        self.params: dict[str, np.ndarray] = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in params.items()
        }
        self.meta: dict[str, Any] = dict(meta)
        self.obs_dim = int(self.meta["obs_dim"])
        self.cand_dim = int(self.meta["cand_dim"])
        if self.obs_dim != OBS_FEATURE_DIM or self.cand_dim != CAND_FEATURE_DIM:
            raise ValueError(
                f"dimensiones de features incompatibles: modelo {self.obs_dim}/{self.cand_dim} "
                f"vs código {OBS_FEATURE_DIM}/{CAND_FEATURE_DIM}"
            )
        self.brand_labels: list[str] = list(self.meta["brand_labels"])
        self.family_labels: list[str] = list(self.meta["family_labels"])
        self.predictability_threshold = float(self.meta.get("predictability_threshold", 0.5))

    @classmethod
    def create(
        cls,
        brand_labels: list[str],
        family_labels: list[str],
        *,
        seed: int = 0,
        h1: int = 128,
        h2: int = 64,
        rank_hidden: int = 64,
    ) -> "TwoHeadNet":
        rng = np.random.default_rng(seed)

        def he(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
            return rng.normal(0.0, np.sqrt(2.0 / max(1, fan_in)), size=shape).astype(np.float32)

        params: dict[str, np.ndarray] = {
            "W1": he((OBS_FEATURE_DIM, h1), OBS_FEATURE_DIM),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": he((h1, h2), h1),
            "b2": np.zeros(h2, dtype=np.float32),
            "brand_W": he((h2, len(brand_labels)), h2),
            "brand_b": np.zeros(len(brand_labels), dtype=np.float32),
            "family_W": he((h2, len(family_labels)), h2),
            "family_b": np.zeros(len(family_labels), dtype=np.float32),
            "pred_w": rng.normal(0.0, np.sqrt(1.0 / h2), size=h2).astype(np.float32),
            "pred_b": np.zeros(1, dtype=np.float32),
            "rank_W1": he((h2 + CAND_FEATURE_DIM, rank_hidden), h2 + CAND_FEATURE_DIM),
            "rank_b1": np.zeros(rank_hidden, dtype=np.float32),
            "rank_w2": rng.normal(0.0, np.sqrt(1.0 / rank_hidden), size=rank_hidden).astype(np.float32),
            "rank_b2": np.zeros(1, dtype=np.float32),
        }
        meta = {
            "name": "augur-tiny",
            "version": 1,
            "obs_dim": OBS_FEATURE_DIM,
            "cand_dim": CAND_FEATURE_DIM,
            "h1": h1,
            "h2": h2,
            "rank_hidden": rank_hidden,
            "brand_labels": list(brand_labels),
            "family_labels": list(family_labels),
            "algo_ids": list(ALGO_IDS),
            "candidate_scalar_names": list(CAND_SCALAR_NAMES),
            "predictability_threshold": 0.5,
            "calibrated_on_real_data": False,
        }
        return cls(params, meta)

    # ---- forward helpers -------------------------------------------------
    def encoder_forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        z1_pre = X @ self.params["W1"] + self.params["b1"]
        z1 = np.maximum(z1_pre, 0.0)
        z2_pre = z1 @ self.params["W2"] + self.params["b2"]
        z2 = np.maximum(z2_pre, 0.0)
        return z1, z1_pre, z2, z2_pre

    def heads_forward(self, z2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        brand_logits = z2 @ self.params["brand_W"] + self.params["brand_b"]
        family_logits = z2 @ self.params["family_W"] + self.params["family_b"]
        pred_logit = z2 @ self.params["pred_w"] + self.params["pred_b"][0]
        return brand_logits, family_logits, pred_logit

    def ranker_forward(self, z2: np.ndarray, cand_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = cand_x.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        z_rep = np.repeat(z2, n, axis=0)
        x = np.concatenate([z_rep, cand_x.astype(np.float32)], axis=1)
        h_pre = x @ self.params["rank_W1"] + self.params["rank_b1"]
        h = np.maximum(h_pre, 0.0)
        logits = h @ self.params["rank_w2"] + self.params["rank_b2"][0]
        return logits.astype(np.float32), _softmax(logits).astype(np.float32)

    # ---- inference -------------------------------------------------------
    def score_arrays(
        self,
        obs_x: np.ndarray,
        cand_x: np.ndarray,
    ) -> dict[str, Any]:
        if cand_x.shape[0] != 0 and cand_x.shape[1] != self.cand_dim:
            raise ValueError("matriz de candidatos con dimensión incorrecta")
        _, _, z2, _ = self.encoder_forward(obs_x[None, :])
        brand_logits, family_logits, pred_logit = self.heads_forward(z2)
        brand_probs = _softmax(brand_logits[0])
        family_probs = _softmax(family_logits[0])
        predictability = float(_sigmoid(pred_logit[0]))
        _, candidate_probs = self.ranker_forward(z2, cand_x)
        candidate_probs = candidate_probs * predictability
        return {
            "brand_probs": brand_probs,
            "family_probs": family_probs,
            "predictability": predictability,
            "candidate_probs": candidate_probs,
        }

    def score(self, observation: Observation, candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
        obs_x = observation_features(observation)
        pins, cand_x = candidate_features(candidates)
        res = self.score_arrays(obs_x, cand_x)
        brand_idx = int(np.argmax(res["brand_probs"]))
        family_idx = int(np.argmax(res["family_probs"]))
        ranked = sorted(
            zip(pins, res["candidate_probs"].tolist()),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return {
            "predictability": float(res["predictability"]),
            "brand": self.brand_labels[brand_idx],
            "brand_probability": float(res["brand_probs"][brand_idx]),
            "family": self.family_labels[family_idx],
            "family_probability": float(res["family_probs"][family_idx]),
            "ranked": [(pin, float(prob)) for pin, prob in ranked],
        }

    # ---- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        meta_json = np.array(json.dumps(self.meta, ensure_ascii=False))
        arrays: dict[str, np.ndarray] = dict(self.params)
        arrays["meta_json"] = meta_json
        tmp = dest.with_suffix(dest.suffix + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(dest)

    @classmethod
    def load(cls, path: str | Path) -> "TwoHeadNet":
        with np.load(Path(path), allow_pickle=False) as data:
            if "meta_json" not in data.files:
                raise ValueError("checkpoint sin meta_json")
            meta = json.loads(str(data["meta_json"]))
            params = {
                key: data[key].astype(np.float32)
                for key in data.files
                if key != "meta_json"
            }
        return cls(params, meta)
