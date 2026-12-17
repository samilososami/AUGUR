#!/usr/bin/env python3
"""Train augur-max: byte-level transformer from scratch on the full AUGUR corpus.

Requires PyTorch + CUDA (run on the WLAN build PC / RTX 4070 Super). The model
reads canonical observation JSON bytes, predicts router brand / WPS family /
predictability, and ranks candidates from the deterministic external-memory
pool. Two stages mirror the tiny prototype: encoder+heads first, then a frozen-
encoder candidate ranker so both stages stay cheap and easy to compare.

The dataset is synthetic bootstrap generated from the compiled corpus. Metrics
measure architecture quality on synthetic OUI-held-out splits, not field success.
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
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from augur.contract import Observation  # noqa: E402
from augur.features import candidate_features  # noqa: E402
from augur.knowledge import KnowledgeBase  # noqa: E402
from augur.max_model import (  # noqa: E402
    AugurMax,
    AugurMaxConfig,
    AugurMaxModel,
    count_parameters,
    encode_observation,
)
from augur.predictor import collect_candidate_pool  # noqa: E402
from augur.synthetic import (  # noqa: E402
    brand_labels,
    build_examples,
    family_labels,
)

DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_OUT = REPO_ROOT / "models" / "augur_max_v1.pt"
DEFAULT_METRICS = REPO_ROOT / "data" / "cache" / "model_metrics_max.json"


def prepare_examples(
    examples: list[dict[str, Any]],
    kb: KnowledgeBase,
    max_len: int,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for example in examples:
        obs = Observation.from_dict(example["observation"])
        pool = collect_candidate_pool(obs, kb)
        pins, cand_x = candidate_features(pool)
        baseline_order = sorted(pool.items(), key=lambda item: (-item[1]["weight"], item[0]))
        true_pin = example["true_pin"]
        true_idx = (
            pins.index(true_pin)
            if example["predictable"] and true_pin is not None and true_pin in pins
            else -1
        )
        prepared.append({
            "ids": encode_observation(obs, max_len),
            "brand": example["brand"],
            "family": example["family"],
            "predictable": int(example["predictable"]),
            "true_pin": true_pin,
            "pins": pins,
            "cand_x": cand_x,
            "true_idx": true_idx,
            "baseline_top": baseline_order[0][0] if baseline_order else None,
            "split": example["split"],
            "oui": example["oui"],
            "source": example["source"],
        })
    return prepared


def pack_split(
    data: list[dict[str, Any]],
    brand_to_idx: dict[str, int],
    family_to_idx: dict[str, int],
    max_len: int,
) -> dict[str, Any]:
    n = len(data)
    ids = np.zeros((n, max_len), dtype=np.int16)
    for row, item in enumerate(data):
        seq = item["ids"][:max_len]
        ids[row, :len(seq)] = seq
    yb = np.array([brand_to_idx.get(d["brand"], brand_to_idx["OTHER"]) for d in data], dtype=np.int64)
    yf = np.array([family_to_idx.get(d["family"], family_to_idx["none"]) for d in data], dtype=np.int64)
    yp = np.array([d["predictable"] for d in data], dtype=np.float32)
    wb = np.array([
        0.35 if d["brand"] == "UNKNOWN" else (0.7 if d["brand"] == "OTHER" else 1.5)
        for d in data
    ], dtype=np.float32)
    return {
        "ids": torch.from_numpy(ids),
        "brand_idx": torch.from_numpy(yb),
        "family_idx": torch.from_numpy(yf),
        "predictable": torch.from_numpy(yp),
        "brand_weight": torch.from_numpy(wb),
        "pins": [d["pins"] for d in data],
        "cand_x": [d["cand_x"] for d in data],
        "true_idx": torch.tensor([d["true_idx"] for d in data], dtype=torch.long),
        "true_pin": [d["true_pin"] for d in data],
        "baseline_top": [d["baseline_top"] for d in data],
        "n": n,
    }


def make_autocast(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "off":
        return torch.amp.autocast(device_type=device.type, enabled=False), False
    dtype = torch.bfloat16 if amp in ("auto", "bf16") else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=True), dtype == torch.float16


def encoder_loss(
    model: AugurMax,
    ids: torch.Tensor,
    yb: torch.Tensor,
    yf: torch.Tensor,
    yp: torch.Tensor,
    wb: torch.Tensor,
    *,
    brand_weight: float = 0.35,
    family_weight: float = 0.65,
    pred_weight: float = 1.0,
) -> torch.Tensor:
    brand_logits, family_logits, pred_logit, _ = model(ids)
    ce_brand = F.cross_entropy(brand_logits, yb, reduction="none")
    ce_family = F.cross_entropy(family_logits, yf, reduction="none")
    bce_pred = F.binary_cross_entropy_with_logits(pred_logit, yp, reduction="none")
    return (
        brand_weight * (ce_brand * wb).mean()
        + family_weight * ce_family.mean()
        + pred_weight * bce_pred.mean()
    )


@torch.inference_mode()
def evaluate_encoder_loss(
    model: AugurMax,
    data: dict[str, Any],
    device: torch.device,
    amp_ctx,
    batch_size: int = 128,
) -> float:
    model.eval()
    total = 0.0
    n = data["n"]
    for start in range(0, n, batch_size):
        idx = slice(start, min(start + batch_size, n))
        ids = data["ids"][idx].to(device).long()
        with amp_ctx:
            loss = encoder_loss(
                model, ids, data["brand_idx"][idx].to(device), data["family_idx"][idx].to(device),
                data["predictable"][idx].to(device), data["brand_weight"][idx].to(device),
            )
        total += float(loss.item()) * (idx.stop - idx.start)
    return total / max(1, n)


def train_encoder(
    model: AugurMax,
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
    amp_ctx,
    scaler: torch.amp.GradScaler | None,
    autocast_enabled: bool,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05,
    )
    best_loss = math.inf
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    history: list[dict[str, float]] = []
    n = train_data["n"]
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, args.batch_size):
            idx = perm[start:start + args.batch_size]
            ids = train_data["ids"][idx].to(device).long()
            yb = train_data["brand_idx"][idx].to(device)
            yf = train_data["family_idx"][idx].to(device)
            yp = train_data["predictable"][idx].to(device)
            wb = train_data["brand_weight"][idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            if autocast_enabled:
                with amp_ctx:
                    loss = encoder_loss(model, ids, yb, yf, yp, wb)
            else:
                loss = encoder_loss(model, ids, yb, yf, yp, wb)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        scheduler.step()
        train_loss = total_loss / max(1, n)
        val_loss = evaluate_encoder_loss(model, val_data, device, amp_ctx)
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5), "seconds": round(elapsed, 1),
        })
        print(f"  encoder epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f} "
              f"({elapsed:.1f}s, lr={scheduler.get_last_lr()[0]:.2e})", flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print("  early stopping encoder", flush=True)
                break
    model.load_state_dict(best_state)
    return {
        "best_val_loss": round(best_loss, 5),
        "epochs_run": len(history),
        "history": history,
    }


@torch.inference_mode()
def encoder_outputs(
    model: AugurMax,
    data: dict[str, Any],
    device: torch.device,
    amp_ctx,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    model.eval()
    zs: list[torch.Tensor] = []
    brand_logits: list[torch.Tensor] = []
    family_logits: list[torch.Tensor] = []
    pred_probs: list[torch.Tensor] = []
    n = data["n"]
    for start in range(0, n, batch_size):
        idx = slice(start, min(start + batch_size, n))
        ids = data["ids"][idx].to(device).long()
        with amp_ctx:
            bl, fl, pl, z = model(ids)
        zs.append(z.float().cpu())
        brand_logits.append(bl.float().cpu())
        family_logits.append(fl.float().cpu())
        pred_probs.append(torch.sigmoid(pl.float()).cpu())
    return {
        "z": torch.cat(zs) if zs else torch.zeros((0, model.config.d_model)),
        "brand_logits": torch.cat(brand_logits),
        "family_logits": torch.cat(family_logits),
        "pred_prob": torch.cat(pred_probs),
    }


def heads_metrics(
    outputs: dict[str, torch.Tensor],
    data: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    brand_pred = outputs["brand_logits"].argmax(dim=-1)
    family_pred = outputs["family_logits"].argmax(dim=-1)
    yb = data["brand_idx"]
    yf = data["family_idx"]
    yp = data["predictable"].round().to(torch.int64)
    pred_bin = (outputs["pred_prob"] >= threshold).to(torch.int64)
    return {
        "n": int(data["n"]),
        "brand_accuracy": round(float((brand_pred == yb).float().mean()), 4),
        "family_accuracy": round(float((family_pred == yf).float().mean()), 4),
        "predictability_accuracy": round(float((pred_bin == yp).float().mean()), 4),
        "predictability_precision": (
            round(float(((pred_bin == 1) & (yp == 1)).sum() / max(1, int((pred_bin == 1).sum()))), 4)
        ),
        "predictability_recall": (
            round(float(((pred_bin == 1) & (yp == 1)).sum() / max(1, int((yp == 1).sum()))), 4)
        ),
        "predictability_f1": (
            round(
                float(
                    2 * int(((pred_bin == 1) & (yp == 1)).sum())
                    / max(1, 2 * int(((pred_bin == 1) & (yp == 1)).sum())
                          + int(((pred_bin == 1) & (yp == 0)).sum())
                          + int(((pred_bin == 0) & (yp == 1)).sum()))
                ), 4,
            )
        ),
        "predictability_tp_fp_fn_tn": [
            int(((pred_bin == 1) & (yp == 1)).sum()),
            int(((pred_bin == 1) & (yp == 0)).sum()),
            int(((pred_bin == 0) & (yp == 1)).sum()),
            int(((pred_bin == 0) & (yp == 0)).sum()),
        ],
    }


def heads_metrics_full(
    outputs: dict[str, torch.Tensor],
    data: dict[str, Any],
    brand_to_idx: dict[str, int],
    threshold: float,
) -> dict[str, Any]:
    base = heads_metrics(outputs, data, threshold)
    brand_pred = outputs["brand_logits"].argmax(dim=-1)
    yb = data["brand_idx"]
    special = {brand_to_idx.get("UNKNOWN", 0), brand_to_idx.get("OTHER", 0)}
    known_mask = torch.tensor([int(label) not in special for label in yb.tolist()])
    if bool(known_mask.any()):
        base["brand_accuracy_on_known_brands"] = round(
            float((brand_pred[known_mask] == yb[known_mask]).float().mean()), 4,
        )
    else:
        base["brand_accuracy_on_known_brands"] = None
    return base


def _candidate_tensor(cand_x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(cand_x, dtype=np.float32)).to(device)


def collate_rank_batch(
    indices: list[int],
    z_cpu: torch.Tensor,
    data: dict[str, Any],
    device: torch.device,
):
    valid = [i for i in indices if int(data["true_idx"][i]) >= 0 and len(data["pins"][i]) > 0]
    if not valid:
        return None
    max_c = max(len(data["pins"][i]) for i in valid)
    dim = int(data["cand_x"][valid[0]].shape[1])
    cand = torch.zeros((len(valid), max_c, dim), dtype=torch.float32)
    mask = torch.zeros((len(valid), max_c), dtype=torch.bool)
    targets = torch.full((len(valid),), -1, dtype=torch.long)
    z_rows = []
    for row, i in enumerate(valid):
        cx = np.asarray(data["cand_x"][i], dtype=np.float32)
        count = cx.shape[0]
        cand[row, :count] = torch.from_numpy(cx)
        mask[row, :count] = True
        targets[row] = int(data["true_idx"][i])
        z_rows.append(z_cpu[i])
    z = torch.stack(z_rows).to(device)
    return z, cand.to(device), mask.to(device), targets.to(device)


@torch.inference_mode()
def evaluate_ranker_loss(
    model: AugurMax,
    data: dict[str, Any],
    z_cpu: torch.Tensor,
    indices: list[int],
    device: torch.device,
    batch_size: int = 64,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        collated = collate_rank_batch(batch, z_cpu, data, device)
        if collated is None:
            continue
        z, cand, mask, targets = collated
        logits = model.rank_candidates(z, cand).masked_fill(~mask, -1e9)
        loss = F.cross_entropy(logits, targets)
        total += float(loss.item()) * int((targets >= 0).sum())
        count += int((targets >= 0).sum())
    return total / max(1, count)


def ranker_metrics(
    model: AugurMax,
    data: dict[str, Any],
    z_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    indices = [i for i in range(data["n"]) if int(data["true_idx"][i]) >= 0]
    if not indices:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "mrr": 0.0, "baseline_top1": 0.0}
    top1 = top5 = baseline_top1 = 0
    mrr = 0.0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            collated = collate_rank_batch(batch, z_cpu, data, device)
            if collated is None:
                continue
            z, cand, mask, targets = collated
            logits = model.rank_candidates(z, cand).masked_fill(~mask, -1e9)
            probs = torch.softmax(logits, dim=-1)
            for row, idx in enumerate(batch):
                target = int(data["true_idx"][idx])
                if target < 0:
                    continue
                order = torch.argsort(-probs[row], stable=True).tolist()
                rank = order.index(target) + 1
                top1 += 1 if rank == 1 else 0
                top5 += 1 if rank <= 5 else 0
                mrr += 1.0 / rank
                baseline_top1 += 1 if data["baseline_top"][idx] == data["true_pin"][idx] else 0
    total = len(indices)
    return {
        "n": total,
        "top1": round(top1 / total, 4),
        "top5": round(top5 / total, 4),
        "mrr": round(mrr / total, 4),
        "baseline_top1": round(baseline_top1 / total, 4),
    }


def ranker_accuracy(model: AugurMax, data: dict[str, Any], z_cpu: torch.Tensor,
                    device: torch.device) -> dict[str, Any]:
    return ranker_metrics(model, data, z_cpu, device)


def train_ranker(
    model: AugurMax,
    train_data: dict[str, Any],
    val_data: dict[str, Any],
    z_train: torch.Tensor,
    z_val: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    train_indices = [i for i in range(train_data["n"]) if int(train_data["true_idx"][i]) >= 0]
    val_indices = [i for i in range(val_data["n"]) if int(val_data["true_idx"][i]) >= 0]
    print(f"  ranker items: train={len(train_indices)} val={len(val_indices)}", flush=True)
    params = (
        list(model.ranker_norm.parameters()) + list(model.ranker_fc1.parameters())
        + list(model.ranker_fc2.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=args.ranker_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.ranker_epochs), eta_min=args.ranker_lr * 0.05,
    )
    best_loss = math.inf
    best_ranker = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        if k.startswith("ranker_")
    }
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, args.ranker_epochs + 1):
        t0 = time.time()
        model.eval()  # keep dropout off; encoder is frozen
        perm = torch.randperm(len(train_indices))
        for start in range(0, len(train_indices), args.ranker_batch):
            batch = [train_indices[int(i)] for i in perm[start:start + args.ranker_batch]]
            collated = collate_rank_batch(batch, z_train, train_data, device)
            if collated is None:
                continue
            z, cand, mask, targets = collated
            optimizer.zero_grad(set_to_none=True)
            logits = model.rank_candidates(z, cand).masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        scheduler.step()
        train_loss = evaluate_ranker_loss(model, train_data, z_train, train_indices, device)
        val_loss = evaluate_ranker_loss(model, val_data, z_val, val_indices, device)
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch, "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5), "seconds": round(elapsed, 1),
        })
        print(f"  ranker epoch {epoch:02d} train={train_loss:.4f} val={val_loss:.4f} ({elapsed:.1f}s)",
              flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_ranker = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                if k.startswith("ranker_")
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.ranker_patience:
                print("  early stopping ranker", flush=True)
                break
    model.load_state_dict(best_ranker, strict=False)
    return {
        "best_val_loss": round(best_loss, 5),
        "epochs_run": len(history),
        "history": history,
        "train_top1": ranker_accuracy(model, train_data, z_train, device)["top1"],
        "val_top1": ranker_accuracy(model, val_data, z_val, device)["top1"],
    }


def tune_threshold(pred_prob: torch.Tensor, labels: torch.Tensor) -> float:
    probs = pred_prob.numpy()
    y = labels.numpy().astype(np.int32)
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 19):
        pred = (probs >= thr).astype(np.int32)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena AUGUR-max (transformer byte-level)")
    parser.add_argument("--knowledge", default=str(DEFAULT_KNOWLEDGE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ranker-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ranker-batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ranker-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--ranker-patience", type=int, default=3)
    parser.add_argument("--positives-per-prefix", type=int, default=16)
    parser.add_argument("--static-per-oui", type=int, default=6)
    parser.add_argument("--negatives", type=int, default=12000)
    parser.add_argument("--catalog-devices", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=384)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--ffn", type=int, default=1536)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--ranker-hidden", type=int, default=512)
    parser.add_argument("--max-train", type=int, default=0, help="limit train split (debug)")
    parser.add_argument("--max-val", type=int, default=0, help="limit val split (debug)")
    parser.add_argument("--skip-seen-control", action="store_true")
    args = parser.parse_args(argv)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("error: CUDA no está disponible", file=sys.stderr)
        return 2
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")

    kb_path = Path(args.knowledge)
    if not kb_path.is_file():
        print(f"error: falta la cache de conocimiento: {kb_path}", file=sys.stderr)
        return 2
    kb = KnowledgeBase.load(kb_path)
    b_labels = brand_labels()
    f_labels = family_labels(kb)
    brand_to_idx = {label: i for i, label in enumerate(b_labels)}
    family_to_idx = {label: i for i, label in enumerate(f_labels)}
    print(f"labels: {len(b_labels)} marcas, {len(f_labels)} familias WPS", flush=True)

    t0 = time.time()
    print("generando corpus sintético principal (split por OUI)...", flush=True)
    raw_examples = build_examples(
        kb, seed=args.seed,
        positives_per_prefix=args.positives_per_prefix,
        static_per_oui=args.static_per_oui,
        negatives=args.negatives,
        catalog_devices=args.catalog_devices,
    )
    train_prepared = prepare_examples(
        [e for e in raw_examples if e["split"] == "train"], kb, args.max_len,
    )
    val_prepared = prepare_examples(
        [e for e in raw_examples if e["split"] == "val"], kb, args.max_len,
    )
    test_prepared = prepare_examples(
        [e for e in raw_examples if e["split"] == "test"], kb, args.max_len,
    )
    if args.max_train:
        train_prepared = train_prepared[:args.max_train]
    if args.max_val:
        val_prepared = val_prepared[:args.max_val]
    train_data = pack_split(train_prepared, brand_to_idx, family_to_idx, args.max_len)
    val_data = pack_split(val_prepared, brand_to_idx, family_to_idx, args.max_len)
    test_data = pack_split(test_prepared, brand_to_idx, family_to_idx, args.max_len)
    train_ouis = {d["oui"] for d in train_prepared}
    print(f"  train={train_data['n']} val={val_data['n']} test_oui_heldout={test_data['n']} "
          f"({time.time() - t0:.1f}s)", flush=True)

    seen_data = None
    if not args.skip_seen_control:
        print("generando corpus de control con OUIs vistas (seed distinto)...", flush=True)
        seen_raw = build_examples(
            kb, seed=args.seed + 1,
            positives_per_prefix=max(1, args.positives_per_prefix // 2),
            static_per_oui=max(1, args.static_per_oui // 2),
            negatives=max(50, args.negatives // 3),
            catalog_devices=args.catalog_devices,
        )
        seen_prepared = prepare_examples(
            [e for e in seen_raw if e["oui"] in train_ouis], kb, args.max_len,
        )
        seen_data = pack_split(seen_prepared, brand_to_idx, family_to_idx, args.max_len)
        print(f"  seen_oui_test={seen_data['n']} ({time.time() - t0:.1f}s)", flush=True)

    config = AugurMaxConfig(
        max_len=args.max_len,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        ffn_dim=args.ffn,
        dropout=args.dropout,
        n_brands=len(b_labels),
        n_families=len(f_labels),
        ranker_hidden=args.ranker_hidden,
    )
    model = AugurMax(config).to(device)
    n_params = count_parameters(model)
    print(f"augur-max: {n_params:,} parámetros, device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    amp_ctx, use_scaler = make_autocast(device, args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    print("entrenando encoder + cabezas de router...", flush=True)
    encoder_info = train_encoder(
        model, train_data, val_data, device, args, amp_ctx, scaler, use_scaler,
    )
    print("calculando representaciones congeladas y entrenando ranker de PIN...", flush=True)
    train_out = encoder_outputs(model, train_data, device, amp_ctx)
    val_out = encoder_outputs(model, val_data, device, amp_ctx)
    ranker_info = train_ranker(
        model, train_data, val_data, train_out["z"], val_out["z"], device, args,
    )
    threshold = tune_threshold(val_out["pred_prob"], val_data["predictable"])
    print(f"umbral de predictibilidad ajustado en validación: {threshold:.2f}", flush=True)

    test_out = encoder_outputs(model, test_data, device, amp_ctx)
    seen_out = encoder_outputs(model, seen_data, device, amp_ctx) if seen_data else None

    meta = {
        "name": "augur-max",
        "version": 1,
        "architecture": "byte-transformer",
        "parameters": n_params,
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "ffn_dim": config.ffn_dim,
        "max_len": config.max_len,
        "calibrated_on_real_data": False,
        "source_corpus": "data/cache/knowledge.json",
        "created_by": "Sami González Kamel",
        "identity": "AUGUR",
    }
    metrics: dict[str, Any] = {
        "schema_version": 2,
        "model": dict(meta, predictability_threshold=threshold),
        "dataset": {
            "train": train_data["n"], "val": val_data["n"],
            "test_oui_heldout": test_data["n"],
            "seen_oui_test": seen_data["n"] if seen_data else 0,
            "raw_examples": len(raw_examples),
        },
        "encoder_training": encoder_info,
        "ranker_training": {k: v for k, v in ranker_info.items() if k != "history"},
        "test_oui_heldout": {
            "heads": heads_metrics_full(test_out, test_data, brand_to_idx, threshold),
            "ranker": ranker_metrics(model, test_data, test_out["z"], device),
        },
        "val": {
            "heads": heads_metrics_full(val_out, val_data, brand_to_idx, threshold),
            "ranker": ranker_metrics(model, val_data, val_out["z"], device),
        },
    }
    if seen_data is not None and seen_out is not None:
        metrics["seen_oui_test"] = {
            "heads": heads_metrics_full(seen_out, seen_data, brand_to_idx, threshold),
            "ranker": ranker_metrics(model, seen_data, seen_out["z"], device),
        }

    wrapper = AugurMaxModel(
        model, config, b_labels, f_labels, threshold, meta, device="cpu",
    )
    out_path = Path(args.out)
    wrapper.save_checkpoint(out_path)
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"modelo guardado en {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
    print(f"métricas en {metrics_path}", flush=True)
    for split_name in (["seen_oui_test"] if "seen_oui_test" in metrics else []) + ["test_oui_heldout"]:
        h = metrics[split_name]["heads"]
        r = metrics[split_name]["ranker"]
        print(f"{split_name}: brand_acc={h.get('brand_accuracy')} "
              f"family_acc={h.get('family_accuracy')} pred_f1={h.get('predictability_f1')} "
              f"ranker_top1={r.get('top1')} baseline_top1={r.get('baseline_top1')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
