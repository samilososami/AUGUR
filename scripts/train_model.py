#!/usr/bin/env python3
"""Train and evaluate AUGUR's tiny two-head neural model (NumPy only).

Stage 1 trains the shared observation encoder with three router heads:
brand classification, WPS-family classification and binary predictability.
Stage 2 freezes the encoder and trains the candidate ranker on the
deterministic candidate pool. Evaluation reports an OUI-held-out split and a
seen-OUI split so memorization and genuine generalization are visible apart.

The synthetic corpus is a bootstrap: it validates the architecture and
pipeline, not real-world success rates. Real router captures/feedback later
replace or augment it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from augur.contract import Observation  # noqa: E402
from augur.features import (  # noqa: E402
    candidate_features,
    observation_features,
)
from augur.knowledge import KnowledgeBase  # noqa: E402
from augur.model import TwoHeadNet, _sigmoid, _softmax  # noqa: E402
from augur.predictor import collect_candidate_pool  # noqa: E402
from augur.synthetic import (  # noqa: E402
    brand_labels,
    build_examples,
    family_labels,
)

DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_MODEL = REPO_ROOT / "models" / "augur_tiny_v1.npz"
DEFAULT_METRICS = REPO_ROOT / "data" / "cache" / "model_metrics.json"


class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, grad in grads.items():
            if grad is None:
                continue
            param = self.params[key]
            grad = np.asarray(grad, dtype=param.dtype)
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.t)
            param -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(param.dtype)


def prepare_examples(
    examples: list[dict[str, Any]],
    kb: KnowledgeBase,
    restrict_ouis: set[str] | None = None,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for example in examples:
        if restrict_ouis is not None and example["oui"] not in restrict_ouis:
            continue
        obs = Observation.from_dict(example["observation"])
        pool = collect_candidate_pool(obs, kb)
        pins, cand_x = candidate_features(pool)
        baseline_order = sorted(
            pool.items(), key=lambda item: (-item[1]["weight"], item[0]),
        )
        prepared.append({
            "x": observation_features(obs),
            "brand": example["brand"],
            "family": example["family"],
            "predictable": int(example["predictable"]),
            "true_pin": example["true_pin"],
            "pins": pins,
            "cand_x": cand_x,
            "baseline_pins": [pin for pin, _ in baseline_order],
            "split": example["split"],
            "oui": example["oui"],
            "source": example["source"],
        })
    return prepared


def pack(data: list[dict[str, Any]], brand_to_idx: dict[str, int], family_to_idx: dict[str, int]):
    X = np.stack([d["x"] for d in data]).astype(np.float32)
    yb = np.array([brand_to_idx.get(d["brand"], brand_to_idx["OTHER"]) for d in data], dtype=np.int64)
    yf = np.array([family_to_idx.get(d["family"], family_to_idx["none"]) for d in data], dtype=np.int64)
    yp = np.array([d["predictable"] for d in data], dtype=np.float32)
    # Down-weight UNKNOWN/OTHER so real brands are not drowned by static/no-WPS rows.
    wb = np.array([
        0.35 if d["brand"] == "UNKNOWN" else (0.7 if d["brand"] == "OTHER" else 1.5)
        for d in data
    ], dtype=np.float32)
    return X, yb, yf, yp, wb


def encoder_loss_and_grads(
    net: TwoHeadNet,
    X: np.ndarray,
    yb: np.ndarray,
    yf: np.ndarray,
    yp: np.ndarray,
    wb: np.ndarray,
    *,
    brand_weight: float = 0.35,
    family_weight: float = 0.65,
    pred_weight: float = 1.0,
    compute_grads: bool = True,
) -> tuple[float, dict[str, np.ndarray]]:
    n = X.shape[0]
    p = net.params
    z1, z1_pre, z2, z2_pre = net.encoder_forward(X)
    brand_logits, family_logits, pred_logit = net.heads_forward(z2)

    brand_probs = _softmax(brand_logits, axis=1)
    family_probs = _softmax(family_logits, axis=1)
    pred_prob = np.asarray(_sigmoid(pred_logit), dtype=np.float64)

    row = np.arange(n)
    ce_brand = -np.log(np.clip(brand_probs[row, yb], 1e-9, 1.0))
    ce_family = -np.log(np.clip(family_probs[row, yf], 1e-9, 1.0))
    bce_pred = -(yp * np.log(np.clip(pred_prob, 1e-9, 1.0))
                 + (1.0 - yp) * np.log(np.clip(1.0 - pred_prob, 1e-9, 1.0)))
    brand_loss = float(np.mean(wb * ce_brand))
    family_loss = float(np.mean(ce_family))
    pred_loss = float(np.mean(bce_pred))
    loss = brand_weight * brand_loss + family_weight * family_loss + pred_weight * pred_loss
    if not compute_grads:
        return loss, {}

    dlogits_b = brand_probs.copy()
    dlogits_b[row, yb] -= 1.0
    dlogits_b *= (brand_weight * wb / n)[:, None]
    dlogits_f = family_probs.copy()
    dlogits_f[row, yf] -= 1.0
    dlogits_f *= (family_weight / n)

    dpred = ((pred_prob - yp) * (pred_weight / n)).astype(np.float32)  # shape (n,)

    grads: dict[str, np.ndarray] = {}
    grads["brand_W"] = z2.T @ dlogits_b
    grads["brand_b"] = dlogits_b.sum(axis=0)
    grads["family_W"] = z2.T @ dlogits_f
    grads["family_b"] = dlogits_f.sum(axis=0)
    grads["pred_w"] = z2.T @ dpred
    grads["pred_b"] = np.array([dpred.sum()], dtype=np.float32)

    dz2 = (dlogits_b @ p["brand_W"].T + dlogits_f @ p["family_W"].T
           + dpred[:, None] * p["pred_w"][None, :])
    dz2_pre = dz2 * (z2_pre > 0)
    grads["W2"] = z1.T @ dz2_pre
    grads["b2"] = dz2_pre.sum(axis=0)
    dz1 = dz2_pre @ p["W2"].T
    dz1_pre = dz1 * (z1_pre > 0)
    grads["W1"] = X.T @ dz1_pre
    grads["b1"] = dz1_pre.sum(axis=0)
    return loss, grads


def train_encoder(
    net: TwoHeadNet,
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    brand_to_idx: dict[str, int],
    family_to_idx: dict[str, int],
    *,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.004,
    patience: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    Xtr, ybtr, yftr, yptr, wbtr = pack(train_data, brand_to_idx, family_to_idx)
    Xva, ybva, yfva, ypva, wbva = pack(val_data, brand_to_idx, family_to_idx)
    rng = np.random.default_rng(seed)
    opt = Adam({k: net.params[k] for k in (
        "W1", "b1", "W2", "b2", "brand_W", "brand_b",
        "family_W", "family_b", "pred_w", "pred_b",
    )}, lr=lr)
    best_loss = math.inf
    best_state = {k: v.copy() for k, v in net.params.items()}
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(Xtr))
        total_loss = 0.0
        for start in range(0, len(Xtr), batch_size):
            idx = perm[start:start + batch_size]
            loss, grads = encoder_loss_and_grads(
                net, Xtr[idx], ybtr[idx], yftr[idx], yptr[idx], wbtr[idx],
            )
            total_loss += loss * len(idx)
            opt.step(grads)
        train_loss = total_loss / max(1, len(Xtr))
        val_loss, _ = encoder_loss_and_grads(
            net, Xva, ybva, yfva, ypva, wbva, compute_grads=False,
        )
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5)})
        if epoch == 1 or epoch % 5 == 0:
            print(f"  encoder epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f}")
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.copy() for k, v in net.params.items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    for key, value in best_state.items():
        net.params[key] = value
    return {"best_val_loss": round(best_loss, 5), "epochs_run": len(history), "history": history}


def collect_ranker_items(net: TwoHeadNet, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not data:
        return items
    X = np.stack([d["x"] for d in data]).astype(np.float32)
    _, _, z2_all, _ = net.encoder_forward(X)
    for i, d in enumerate(data):
        if not d["predictable"] or d["true_pin"] is None:
            continue
        if d["true_pin"] not in d["pins"]:
            continue
        true_idx = d["pins"].index(d["true_pin"])
        items.append({
            "z2": z2_all[i],
            "cand_x": d["cand_x"],
            "true_idx": true_idx,
        })
    return items


def ranker_loss_grads(
    net: TwoHeadNet,
    items: list[dict[str, Any]],
    *,
    compute_grads: bool = True,
) -> tuple[float, dict[str, np.ndarray]]:
    p = net.params
    h2 = int(net.meta["h2"])
    total_loss = 0.0
    acc_w1 = np.zeros_like(p["rank_W1"]) if compute_grads else None
    acc_b1 = np.zeros_like(p["rank_b1"]) if compute_grads else None
    acc_w2 = np.zeros_like(p["rank_w2"]) if compute_grads else None
    acc_b2 = np.zeros_like(p["rank_b2"]) if compute_grads else None
    for item in items:
        cand_x = item["cand_x"]
        n = cand_x.shape[0]
        if n == 0:
            continue
        z_rep = np.repeat(item["z2"][None, :], n, axis=0)
        x = np.concatenate([z_rep, cand_x], axis=1)
        h_pre = x @ p["rank_W1"] + p["rank_b1"]
        h = np.maximum(h_pre, 0.0)
        logits = h @ p["rank_w2"] + p["rank_b2"][0]
        probs = _softmax(logits)
        true_idx = item["true_idx"]
        total_loss += -math.log(max(float(probs[true_idx]), 1e-9))
        if compute_grads:
            dlogits = probs
            dlogits[true_idx] -= 1.0
            acc_w2 += h.T @ dlogits
            acc_b2 += np.array([dlogits.sum()], dtype=np.float32)
            dh = np.outer(dlogits, p["rank_w2"]) * (h_pre > 0)
            acc_w1 += x.T @ dh
            acc_b1 += dh.sum(axis=0)
    count = max(1, len(items))
    loss = total_loss / count
    if not compute_grads:
        return loss, {}
    return loss, {
        "rank_W1": acc_w1 / count,
        "rank_b1": acc_b1 / count,
        "rank_w2": acc_w2 / count,
        "rank_b2": acc_b2 / count,
    }


def ranker_accuracy(net: TwoHeadNet, items: list[dict[str, Any]]) -> dict[str, float]:
    if not items:
        return {"top1": 0.0, "top5": 0.0, "mrr": 0.0, "n": 0}
    top1 = top5 = 0
    mrr = 0.0
    for item in items:
        _, probs = net.ranker_forward(item["z2"][None, :], item["cand_x"])
        order = list(np.argsort(-probs, kind="stable"))
        true_idx = item["true_idx"]
        rank = order.index(true_idx) + 1
        top1 += 1 if rank == 1 else 0
        top5 += 1 if rank <= 5 else 0
        mrr += 1.0 / rank
    n = len(items)
    return {"top1": round(top1 / n, 4), "top5": round(top5 / n, 4),
            "mrr": round(mrr / n, 4), "n": n}


def train_ranker(
    net: TwoHeadNet,
    train_data: list[dict[str, Any]],
    val_data: list[dict[str, Any]],
    *,
    epochs: int = 25,
    batch_size: int = 24,
    lr: float = 0.006,
    patience: int = 7,
    seed: int = 0,
) -> dict[str, Any]:
    train_items = collect_ranker_items(net, train_data)
    val_items = collect_ranker_items(net, val_data)
    print(f"  ranker items: train={len(train_items)} val={len(val_items)}")
    opt = Adam({k: net.params[k] for k in ("rank_W1", "rank_b1", "rank_w2", "rank_b2")}, lr=lr)
    rng = np.random.default_rng(seed)
    best_loss = math.inf
    best_state = {k: net.params[k].copy() for k in ("rank_W1", "rank_b1", "rank_w2", "rank_b2")}
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(train_items))
        for start in range(0, len(train_items), batch_size):
            batch = [train_items[int(i)] for i in perm[start:start + batch_size]]
            loss, grads = ranker_loss_grads(net, batch)
            opt.step(grads)
        train_loss, _ = ranker_loss_grads(net, train_items, compute_grads=False)
        val_loss, _ = ranker_loss_grads(net, val_items, compute_grads=False)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5)})
        if epoch == 1 or epoch % 5 == 0:
            print(f"  ranker epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f}")
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            for key in best_state:
                best_state[key] = net.params[key].copy()
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    for key, value in best_state.items():
        net.params[key] = value
    return {"best_val_loss": round(best_loss, 5), "epochs_run": len(history),
            "history": history, "train_top1": ranker_accuracy(net, train_items)["top1"],
            "val_top1": ranker_accuracy(net, val_items)["top1"]}


def tune_threshold(net: TwoHeadNet, val_data: list[dict[str, Any]]) -> float:
    X = np.stack([d["x"] for d in val_data]).astype(np.float32)
    _, _, z2, _ = net.encoder_forward(X)
    _, _, pred_logit = net.heads_forward(z2)
    probs = np.asarray(_sigmoid(pred_logit), dtype=np.float64)
    labels = np.array([d["predictable"] for d in val_data], dtype=np.int32)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 19):
        pred = (probs >= thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    net.predictability_threshold = best_thr
    net.meta["predictability_threshold"] = best_thr
    return best_thr


def evaluate_heads(
    net: TwoHeadNet,
    data: list[dict[str, Any]],
    brand_to_idx: dict[str, int],
    family_to_idx: dict[str, int],
) -> dict[str, Any]:
    if not data:
        return {}
    X = np.stack([d["x"] for d in data]).astype(np.float32)
    _, _, z2, _ = net.encoder_forward(X)
    brand_logits, family_logits, pred_logit = net.heads_forward(z2)
    brand_pred = np.argmax(brand_logits, axis=1)
    family_pred = np.argmax(family_logits, axis=1)
    pred_prob = np.asarray(_sigmoid(pred_logit), dtype=np.float64)
    pred_bin = (pred_prob >= net.predictability_threshold).astype(np.int32)

    yb = np.array([brand_to_idx.get(d["brand"], brand_to_idx["OTHER"]) for d in data])
    yf = np.array([family_to_idx.get(d["family"], family_to_idx["none"]) for d in data])
    yp = np.array([d["predictable"] for d in data], dtype=np.int32)
    branded = np.array([d["brand"] not in ("UNKNOWN", "OTHER") for d in data])
    tp = int(np.sum((pred_bin == 1) & (yp == 1)))
    fp = int(np.sum((pred_bin == 1) & (yp == 0)))
    fn = int(np.sum((pred_bin == 0) & (yp == 1)))
    tn = int(np.sum((pred_bin == 0) & (yp == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(data),
        "brand_accuracy": round(float(np.mean(brand_pred == yb)), 4),
        "brand_accuracy_on_known_brands": (
            round(float(np.mean(brand_pred[branded] == yb[branded])), 4)
            if np.any(branded) else None
        ),
        "family_accuracy": round(float(np.mean(family_pred == yf)), 4),
        "predictability_accuracy": round(float(np.mean(pred_bin == yp)), 4),
        "predictability_precision": round(precision, 4),
        "predictability_recall": round(recall, 4),
        "predictability_f1": round(f1, 4),
        "predictability_tp_fp_fn_tn": [tp, fp, fn, tn],
    }


def evaluate_ranker(net: TwoHeadNet, data: list[dict[str, Any]]) -> dict[str, Any]:
    total = top1 = top5 = 0
    mrr = 0.0
    baseline_top1 = 0
    for d in data:
        if not d["predictable"] or d["true_pin"] is None:
            continue
        if d["true_pin"] not in d["pins"]:
            continue
        total += 1
        true_idx = d["pins"].index(d["true_pin"])
        result = net.score_arrays(d["x"], d["cand_x"])
        probs = result["candidate_probs"]
        order = list(np.argsort(-probs, kind="stable"))
        rank = order.index(true_idx) + 1
        top1 += 1 if rank == 1 else 0
        top5 += 1 if rank <= 5 else 0
        mrr += 1.0 / rank
        baseline_order = [p for p in d["baseline_pins"] if p in d["pins"]]
        baseline_top1 += 1 if baseline_order and baseline_order[0] == d["true_pin"] else 0
    if not total:
        return {}
    return {
        "n": total,
        "top1": round(top1 / total, 4),
        "top5": round(top5 / total, 4),
        "mrr": round(mrr / total, 4),
        "baseline_top1": round(baseline_top1 / total, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena AUGUR tiny (dos cabezas, NumPy)")
    parser.add_argument("--knowledge", default=str(DEFAULT_KNOWLEDGE))
    parser.add_argument("--out", default=str(DEFAULT_MODEL))
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--ranker-epochs", type=int, default=25)
    parser.add_argument("--positives-per-prefix", type=int, default=4)
    parser.add_argument("--static-per-oui", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=900)
    args = parser.parse_args(argv)

    kb_path = Path(args.knowledge)
    if not kb_path.is_file():
        print(f"error: falta la cache de conocimiento: {kb_path}", file=sys.stderr)
        print("Ejecuta: python3 scripts/fetch_sources.py && python3 scripts/build_knowledge.py", file=sys.stderr)
        return 2
    kb = KnowledgeBase.load(kb_path)
    b_labels = brand_labels()
    f_labels = family_labels(kb)
    brand_to_idx = {label: i for i, label in enumerate(b_labels)}
    family_to_idx = {label: i for i, label in enumerate(f_labels)}
    print(f"labels: {len(b_labels)} marcas, {len(f_labels)} familias WPS")

    t0 = time.time()
    print("generando corpus sintético principal (split por OUI)...")
    raw_examples = build_examples(
        kb, seed=args.seed,
        positives_per_prefix=args.positives_per_prefix,
        static_per_oui=args.static_per_oui,
        negatives=args.negatives,
    )
    train_data = prepare_examples([e for e in raw_examples if e["split"] == "train"], kb)
    val_data = prepare_examples([e for e in raw_examples if e["split"] == "val"], kb)
    test_data = prepare_examples([e for e in raw_examples if e["split"] == "test"], kb)
    train_ouis = {d["oui"] for d in train_data}
    print(f"  train={len(train_data)} val={len(val_data)} test_oui_heldout={len(test_data)} "
          f"({time.time() - t0:.1f}s)")
    print("generando corpus de control con OUIs vistas (seed distinto)...")
    seen_raw = build_examples(
        kb, seed=args.seed + 1,
        positives_per_prefix=max(1, args.positives_per_prefix // 2),
        static_per_oui=max(1, args.static_per_oui // 2),
        negatives=max(50, args.negatives // 3),
    )
    seen_test_data = prepare_examples(seen_raw, kb, restrict_ouis=train_ouis)
    print(f"  seen_oui_test={len(seen_test_data)} ({time.time() - t0:.1f}s)")

    net = TwoHeadNet.create(b_labels, f_labels, seed=args.seed)
    print("entrenando encoder + cabezas de router...")
    encoder_info = train_encoder(
        net, train_data, val_data, brand_to_idx, family_to_idx,
        epochs=args.epochs, seed=args.seed,
    )
    print("entrenando cabeza ranker de PIN sobre encoder congelado...")
    ranker_info = train_ranker(
        net, train_data, val_data,
        epochs=args.ranker_epochs, seed=args.seed,
    )
    threshold = tune_threshold(net, val_data)
    print(f"umbral de predictibilidad ajustado en validación: {threshold:.2f}")

    metrics: dict[str, Any] = {
        "schema_version": 1,
        "model": dict(net.meta),
        "dataset": {
            "train": len(train_data), "val": len(val_data),
            "test_oui_heldout": len(test_data), "seen_oui_test": len(seen_test_data),
            "raw_examples": len(raw_examples),
        },
        "encoder_training": encoder_info,
        "ranker_training": {k: v for k, v in ranker_info.items() if k != "history"},
    }
    metrics["test_oui_heldout"] = {
        "heads": evaluate_heads(net, test_data, brand_to_idx, family_to_idx),
        "ranker": evaluate_ranker(net, test_data),
    }
    metrics["seen_oui_test"] = {
        "heads": evaluate_heads(net, seen_test_data, brand_to_idx, family_to_idx),
        "ranker": evaluate_ranker(net, seen_test_data),
    }
    metrics["val"] = {
        "heads": evaluate_heads(net, val_data, brand_to_idx, family_to_idx),
        "ranker": evaluate_ranker(net, val_data),
    }

    out_path = Path(args.out)
    net.save(out_path)
    if out_path.suffix == ".npz":
        meta_path = out_path.with_suffix(".json")
        meta_path.write_text(json.dumps(net.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"modelo guardado en {out_path} ({out_path.stat().st_size} bytes)")
    print(f"métricas en {metrics_path}")
    for split_name in ("seen_oui_test", "test_oui_heldout"):
        h = metrics[split_name]["heads"]
        r = metrics[split_name]["ranker"]
        print(f"{split_name}: brand_acc={h.get('brand_accuracy')} "
              f"family_acc={h.get('family_accuracy')} pred_f1={h.get('predictability_f1')} "
              f"ranker_top1={r.get('top1')} baseline_top1={r.get('baseline_top1')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
