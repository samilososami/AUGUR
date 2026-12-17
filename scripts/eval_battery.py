#!/usr/bin/env python3
"""Run a deterministic 100-case held-out battery through AUGUR.

Cases come from the synthetic catalog generator restricted to OUI-held-out
splits ("test"): prefix positives, static-table positives, unknown negatives,
catalog-device negatives, negatives with M1, WPS-locked and WPS-disabled
variants. The battery checks verdicts/contracts as well as PIN ranking for the
deterministic baseline, the tiny NumPy model and (if torch is installed)
augur-max. It is an offline regression benchmark, not a field success rate.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from augur.contract import Observation  # noqa: E402
from augur.knowledge import KnowledgeBase  # noqa: E402
from augur.model import TwoHeadNet  # noqa: E402
from augur.predictor import predict  # noqa: E402
from augur.synthetic import build_examples  # noqa: E402

DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_TINY = REPO_ROOT / "models" / "augur_tiny_v1.npz"
DEFAULT_MAX = REPO_ROOT / "models" / "augur_max_v1.pt"
DEFAULT_OUT = REPO_ROOT / "data" / "cache" / "battery_results.json"


def build_battery(kb: KnowledgeBase, seed: int) -> list[dict[str, Any]]:
    raw = build_examples(
        kb, seed=seed,
        positives_per_prefix=16,
        static_per_oui=6,
        negatives=3000,
        catalog_devices=1,
    )
    rng = random.Random(seed + 1)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for source in ("prefix", "static", "negative", "catalog_device"):
        pool = [e for e in raw if e.get("split") == "test" and e.get("source") == source]
        rng.shuffle(pool)
        buckets[source] = pool

    prefix_pool = buckets["prefix"]
    static_pool = buckets["static"]
    negative_pool = buckets["negative"]
    catalog_pool = buckets["catalog_device"]
    needed = {
        "prefix": 35 + 15, "static": 25 + 15, "negative": 15 + 5, "catalog_device": 5,
    }
    for key, count in needed.items():
        if len(buckets[key]) < count:
            raise RuntimeError(
                f"batería insuficiente en {key}: {len(buckets[key])} < {count}"
            )

    cases: list[dict[str, Any]] = []

    def add_case(category: str, example: dict[str, Any], expected_verdict: str,
                 observation: dict[str, Any], *, expected_action: str | None = None,
                 expected_reason: str | None = None) -> None:
        cases.append({
            "id": len(cases) + 1,
            "category": category,
            "expected_verdict": expected_verdict,
            "expected_action": expected_action,
            "expected_reason": expected_reason,
            "true_pin": example.get("true_pin")
            if category in ("prefix_positive", "static_positive") else None,
            "observation": observation,
        })

    for example in prefix_pool[:35]:
        add_case("prefix_positive", example, "predicted", copy.deepcopy(example["observation"]))
    for example in static_pool[:25]:
        add_case("static_positive", example, "predicted", copy.deepcopy(example["observation"]))

    for example in negative_pool[:15]:
        add_case("negative_unknown", example, "insufficient_evidence",
                 copy.deepcopy(example["observation"]))
    for example in negative_pool[15:20]:
        obs = copy.deepcopy(example["observation"])
        obs["m1"] = {"serial_number": "9999", "model_name": "Unknown"}
        add_case("negative_with_m1", example, "insufficient_evidence", obs,
                 expected_action="pixie_m1_m3")
    for example in catalog_pool[:5]:
        add_case("catalog_device_negative", example, "insufficient_evidence",
                 copy.deepcopy(example["observation"]))

    locked_pool = prefix_pool[35:40] + static_pool[25:30]
    for example in locked_pool:
        obs = copy.deepcopy(example["observation"])
        wps = obs.setdefault("wps", {"present": True})
        wps["ap_setup_locked"] = True
        add_case("wps_locked", example, "wait_unlock", obs,
                 expected_action="wait_unlock", expected_reason="wps_locked")

    disabled_pool = prefix_pool[40:43] + static_pool[30:32]
    for example in disabled_pool:
        obs = copy.deepcopy(example["observation"])
        obs["wps"] = {"present": False}
        add_case("wps_disabled", example, "not_predictable", obs,
                 expected_reason="wps_disabled_or_absent")

    assert len(cases) == 100, len(cases)
    return cases


def evaluate_model(kb: KnowledgeBase, cases: list[dict[str, Any]], model: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for case in cases:
        obs = Observation.from_dict(case["observation"])
        out = predict(obs, kb, max_candidates=10, model=model)
        candidates = out["candidates"]
        pins = [c["pin"] for c in candidates]
        verdict = out["verdict"]
        action_types = [a.get("type") for a in out.get("actions", [])]
        row = {
            "id": case["id"],
            "category": case["category"],
            "verdict": verdict,
            "reason_code": out["reason_code"],
            "n_candidates": len(candidates),
            "top_pin": pins[0] if pins else None,
            "top_probability": candidates[0]["probability"] if candidates else None,
            "verdict_ok": verdict == case["expected_verdict"],
            "action_ok": (
                case["expected_action"] in action_types
                if case["expected_action"] else None
            ),
            "reason_ok": (
                out["reason_code"] == case["expected_reason"]
                if case["expected_reason"] else None
            ),
        }
        true_pin = case.get("true_pin")
        if true_pin is not None:
            row["true_pin"] = true_pin
            row["top1"] = bool(pins) and pins[0] == true_pin
            row["top5"] = true_pin in pins[:5]
            row["hit10"] = true_pin in pins[:10]
        rows.append(row)
    elapsed = time.time() - t0

    summary: dict[str, Any] = {
        "n": len(rows),
        "seconds": round(elapsed, 3),
        "verdict_accuracy": round(sum(r["verdict_ok"] for r in rows) / len(rows), 4),
        "predicted_count": sum(r["verdict"] == "predicted" for r in rows),
        "categories": {},
    }
    categories = sorted({r["category"] for r in rows})
    for category in categories:
        group = [r for r in rows if r["category"] == category]
        item: dict[str, Any] = {
            "n": len(group),
            "verdict_accuracy": round(sum(r["verdict_ok"] for r in group) / len(group), 4),
            "predicted": sum(r["verdict"] == "predicted" for r in group),
            "empty_candidates": sum(r["n_candidates"] == 0 for r in group),
        }
        if any("true_pin" in r for r in group):
            item["top1"] = round(sum(r.get("top1", False) for r in group) / len(group), 4)
            item["top5"] = round(sum(r.get("top5", False) for r in group) / len(group), 4)
            item["hit10"] = round(sum(r.get("hit10", False) for r in group) / len(group), 4)
        if category == "negative_with_m1":
            item["action_accuracy"] = round(
                sum(r["action_ok"] is True for r in group) / len(group), 4
            )
        if category == "wps_locked":
            item["action_accuracy"] = round(
                sum(r["action_ok"] is True for r in group) / len(group), 4
            )
        summary["categories"][category] = item

    positives = [r for r in rows if r["category"] in ("prefix_positive", "static_positive")]
    if positives:
        summary["positives"] = {
            "n": len(positives),
            "predicted_rate": round(
                sum(r["verdict"] == "predicted" for r in positives) / len(positives), 4
            ),
            "top1": round(sum(r.get("top1", False) for r in positives) / len(positives), 4),
            "top5": round(sum(r.get("top5", False) for r in positives) / len(positives), 4),
            "hit10": round(sum(r.get("hit10", False) for r in positives) / len(positives), 4),
        }
    negatives = [
        r for r in rows
        if r["category"] in ("negative_unknown", "negative_with_m1", "catalog_device_negative")
    ]
    if negatives:
        summary["negatives"] = {
            "n": len(negatives),
            "false_positive_count": sum(r["n_candidates"] > 0 for r in negatives),
            "abstention_rate": round(
                sum(r["n_candidates"] == 0 for r in negatives) / len(negatives), 4
            ),
        }
    return {"summary": summary, "rows": rows}


def load_max_model(path: Path, device: str):
    if not path.is_file():
        return None, f"no existe {path}"
    try:
        import torch
        from augur.max_model import AugurMaxModel
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return AugurMaxModel.load(path, device=device), None
    except ImportError as exc:
        return None, f"torch no disponible ({exc})"
    except Exception as exc:  # noqa: BLE001 - report load failure without hiding name
        return None, f"no se pudo cargar {path}: {exc}"


def print_summary(name: str, result: dict[str, Any]) -> None:
    s = result["summary"]
    print(f"\n== {name} ==  ({s['seconds']}s, verdict_acc={s['verdict_accuracy']}, "
          f"predicted={s['predicted_count']}/{s['n']})")
    if "positives" in s:
        p = s["positives"]
        print(f"  positivos ({p['n']}): predicted_rate={p['predicted_rate']} "
              f"top1={p['top1']} top5={p['top5']} hit10={p['hit10']}")
    if "negatives" in s:
        n = s["negatives"]
        print(f"  negativos ({n['n']}): false_positives={n['false_positive_count']} "
              f"abstention={n['abstention_rate']}")
    for category, item in s["categories"].items():
        extra = ""
        if "top1" in item:
            extra += f" top1={item['top1']} hit10={item['hit10']}"
        if "action_accuracy" in item:
            extra += f" action_acc={item['action_accuracy']}"
        print(f"  - {category} ({item['n']}): verdict_acc={item['verdict_accuracy']}"
              f" predicted={item['predicted']} empty={item['empty_candidates']}{extra}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batería offline de 100 casos para AUGUR")
    parser.add_argument("--knowledge", default=str(DEFAULT_KNOWLEDGE))
    parser.add_argument("--tiny-model", default=str(DEFAULT_TINY))
    parser.add_argument("--max-model", default=str(DEFAULT_MAX))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", default="baseline,tiny,max",
                        help="lista separada por comas: baseline,tiny,max")
    args = parser.parse_args(argv)

    kb_path = Path(args.knowledge)
    if not kb_path.is_file():
        print(f"error: falta la cache de conocimiento: {kb_path}", file=sys.stderr)
        return 2
    kb = KnowledgeBase.load(kb_path)
    cases = build_battery(kb, args.seed)
    selected = [item.strip() for item in args.models.split(",") if item.strip()]
    print(f"batería: {len(cases)} casos held-out (OUI split=test), seed={args.seed}")

    results: dict[str, Any] = {
        "schema_version": 1,
        "seed": args.seed,
        "cases": [
            {k: v for k, v in case.items() if k != "observation"} | {"observation": case["observation"]}
            for case in cases
        ],
        "models": {},
        "unavailable": {},
    }
    models: list[tuple[str, Any, str | None]] = []
    if "baseline" in selected:
        models.append(("baseline", None, None))
    if "tiny" in selected:
        tiny_path = Path(args.tiny_model)
        if tiny_path.is_file():
            try:
                models.append(("tiny", TwoHeadNet.load(tiny_path), None))
            except (OSError, ValueError, KeyError) as exc:
                results["unavailable"]["tiny"] = f"no se pudo cargar {tiny_path}: {exc}"
        else:
            results["unavailable"]["tiny"] = f"no existe {tiny_path}"
    if "max" in selected:
        max_model, max_error = load_max_model(Path(args.max_model), args.device)
        if max_model is None:
            results["unavailable"]["max"] = max_error
        else:
            models.append(("max", max_model, None))

    for name, model, _ in models:
        result = evaluate_model(kb, cases, model)
        results["models"][name] = result
        print_summary(name, result)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nresultados guardados en {out_path}")
    for name, error in results["unavailable"].items():
        print(f"aviso: modelo {name} no evaluado: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
