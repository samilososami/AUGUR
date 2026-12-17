"""augur-max: compact byte-level transformer for router understanding and PIN ranking.

The model is trained from scratch with PyTorch. It reads the canonical JSON
observation as UTF-8 bytes (no external tokenizer/pre-trained weights), predicts
brand / WPS family / predictability, and scores candidates from the
deterministic external-memory pool. This module requires torch at import time;
the NumPy-only tiny prototype lives in augur.model.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .contract import Observation
from .features import CAND_FEATURE_DIM, candidate_features

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = 256 + BYTE_OFFSET  # 259


def _trim(value: Any, *, max_len: int = 96) -> Any:
    if isinstance(value, str):
        if len(value) > max_len:
            return value[:max_len] + f"~{len(value)}"
        return value
    if isinstance(value, (list, tuple)):
        return [_trim(item, max_len=max_len) for item in list(value)[:16]]
    if isinstance(value, dict):
        return {str(k): _trim(v, max_len=max_len) for k, v in list(value.items())[:16]}
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    return _trim(str(value), max_len=max_len)


def _source_to_dict(source: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for field in fields(source):
        if field.name == "extras":
            continue
        value = getattr(source, field.name)
        if value is None:
            continue
        if field.name in ("public_key", "enrollee_nonce") and isinstance(value, str):
            out[field.name] = f"hex:{len(value)}"
        else:
            out[field.name] = _trim(value)
    extras = getattr(source, "extras", None) or {}
    for key, value in extras.items():
        if key not in out and value is not None:
            out[str(key)] = _trim(value)
    return out


def serialize_observation(value: Observation | dict[str, Any]) -> dict[str, Any]:
    """Return the canonical, JSON-serializable observation payload."""
    obs = value if isinstance(value, Observation) else Observation.from_dict(value)
    payload: dict[str, Any] = {"bssid": obs.bssid}
    if obs.ssid is not None:
        payload["ssid"] = _trim(obs.ssid)
    if obs.freq_mhz is not None:
        payload["freq_mhz"] = obs.freq_mhz
    if obs.signal_dbm is not None:
        payload["signal_dbm"] = obs.signal_dbm
    if obs.security is not None:
        payload["security"] = _trim(obs.security)
    if obs.wps is not None:
        payload["wps"] = _source_to_dict(obs.wps)
    if obs.m1 is not None:
        payload["m1"] = _source_to_dict(obs.m1)
    return payload


def observation_text(value: Observation | dict[str, Any]) -> str:
    return json.dumps(
        serialize_observation(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )


def encode_observation(value: Observation | dict[str, Any], max_len: int = 384) -> list[int]:
    raw = observation_text(value).encode("utf-8")[: max(0, max_len - 2)]
    return [BOS_ID, *[byte + BYTE_OFFSET for byte in raw], EOS_ID]


@dataclass
class AugurMaxConfig:
    vocab_size: int = VOCAB_SIZE
    max_len: int = 384
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_dim: int = 1536
    dropout: float = 0.08
    n_brands: int = 29
    n_families: int = 35
    cand_dim: int = CAND_FEATURE_DIM
    ranker_hidden: int = 512


class AugurMax(nn.Module):
    def __init__(self, config: AugurMaxConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_len, config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.embed_norm = nn.LayerNorm(config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config.n_layers, enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.brand_head = nn.Linear(config.d_model, config.n_brands)
        self.family_head = nn.Linear(config.d_model, config.n_families)
        self.pred_head = nn.Linear(config.d_model, 1)
        self.ranker_norm = nn.LayerNorm(config.d_model + config.cand_dim)
        self.ranker_fc1 = nn.Linear(config.d_model + config.cand_dim, config.ranker_hidden)
        self.ranker_act = nn.GELU()
        self.ranker_dropout = nn.Dropout(config.dropout)
        self.ranker_fc2 = nn.Linear(config.ranker_hidden, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) * math.sqrt(self.config.d_model)
        x = x + self.position_embedding(positions)
        x = self.embed_norm(self.embed_dropout(x))
        padding_mask = input_ids.eq(PAD_ID)
        hidden = self.encoder(x, src_key_padding_mask=padding_mask)
        hidden = self.final_norm(hidden)
        return hidden[:, 0]

    def heads(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.brand_head(z),
            self.family_head(z),
            self.pred_head(z).squeeze(-1),
        )

    def rank_candidates(self, z: torch.Tensor, cand_x: torch.Tensor) -> torch.Tensor:
        batch, count, _ = cand_x.shape
        z_rep = z.unsqueeze(1).expand(batch, count, z.shape[-1])
        x = torch.cat([z_rep, cand_x], dim=-1)
        h = self.ranker_act(self.ranker_fc1(self.ranker_norm(x)))
        return self.ranker_fc2(self.ranker_dropout(h)).squeeze(-1)

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(input_ids)
        brand_logits, family_logits, pred_logit = self.heads(z)
        return brand_logits, family_logits, pred_logit, z


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


class AugurMaxModel:
    """Inference wrapper compatible with predict(..., model=...) and train_model helpers."""

    def __init__(
        self,
        model: AugurMax,
        config: AugurMaxConfig,
        brand_labels: list[str],
        family_labels: list[str],
        predictability_threshold: float,
        meta: dict[str, Any],
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.config = config
        self.brand_labels = list(brand_labels)
        self.family_labels = list(family_labels)
        self.predictability_threshold = float(predictability_threshold)
        self.meta = dict(meta)
        self.meta["predictability_threshold"] = self.predictability_threshold

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "AugurMaxModel":
        checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
        config = AugurMaxConfig(**checkpoint["config"])
        model = AugurMax(config)
        model.load_state_dict(checkpoint["state_dict"])
        meta = dict(checkpoint.get("meta", {}))
        return cls(
            model=model,
            config=config,
            brand_labels=list(checkpoint["brand_labels"]),
            family_labels=list(checkpoint["family_labels"]),
            predictability_threshold=float(checkpoint.get("predictability_threshold", 0.5)),
            meta=meta,
            device=device,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        state = {key: value.detach().cpu() for key, value in self.model.state_dict().items()}
        torch.save({
            "config": asdict(self.config),
            "state_dict": state,
            "brand_labels": self.brand_labels,
            "family_labels": self.family_labels,
            "predictability_threshold": self.predictability_threshold,
            "meta": self.meta,
        }, tmp)
        tmp.replace(dest)

    @torch.inference_mode()
    def score(self, observation: Observation, candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ids = encode_observation(observation, self.config.max_len)
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        z = self.model.encode(input_ids)
        brand_logits, family_logits, pred_logit = self.model.heads(z)
        brand_probs = torch.softmax(brand_logits[0], dim=-1).float().cpu().numpy()
        family_probs = torch.softmax(family_logits[0], dim=-1).float().cpu().numpy()
        predictability = float(torch.sigmoid(pred_logit[0]).item())
        brand_idx = int(np.argmax(brand_probs))
        family_idx = int(np.argmax(family_probs))
        pins, cand_x = candidate_features(candidates)
        if not pins:
            return {
                "predictability": predictability,
                "brand": self.brand_labels[brand_idx],
                "brand_probability": float(brand_probs[brand_idx]),
                "family": self.family_labels[family_idx],
                "family_probability": float(family_probs[family_idx]),
                "ranked": [],
            }
        cx = torch.from_numpy(cand_x).to(self.device).unsqueeze(0)
        logits = self.model.rank_candidates(z, cx)[0]
        probs = torch.softmax(logits, dim=-1).float().cpu().numpy() * predictability
        ranked = sorted(
            zip(pins, probs.tolist()),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return {
            "predictability": predictability,
            "brand": self.brand_labels[brand_idx],
            "brand_probability": float(brand_probs[brand_idx]),
            "family": self.family_labels[family_idx],
            "family_probability": float(family_probs[family_idx]),
            "ranked": [(pin, float(prob)) for pin, prob in ranked],
        }
