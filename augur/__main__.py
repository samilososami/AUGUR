"""Command line interface for AUGUR."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .contract import ContractError, Observation
from .knowledge import KnowledgeBase
from .model import TwoHeadNet
from .predictor import predict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
DEFAULT_MODEL = REPO_ROOT / "models" / "augur_tiny_v1.npz"
FETCH_HINT = "Ejecuta: python3 scripts/fetch_sources.py && python3 scripts/build_knowledge.py"


def _load_model(args: argparse.Namespace) -> tuple[Any | None, str | None]:
    if args.no_model:
        return None, None
    if args.max_model:
        model_path = Path(args.max_model)
        if not model_path.is_file():
            return None, f"no existe el modelo: {model_path}"
        try:
            from .max_model import AugurMaxModel
            return AugurMaxModel.load(model_path), None
        except ImportError as exc:
            return None, f"augur-max requiere torch instalado: {exc}"
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return None, f"no se pudo cargar el modelo {model_path}: {exc}"
    model_path = Path(args.model) if args.model else DEFAULT_MODEL
    if not model_path.is_file():
        if args.model:
            return None, f"no existe el modelo: {model_path}"
        return None, None
    try:
        return TwoHeadNet.load(model_path), None
    except (OSError, ValueError, KeyError) as exc:
        return None, f"no se pudo cargar el modelo {model_path}: {exc}"


def _cmd_predict(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    knowledge_path = Path(args.knowledge) if args.knowledge else DEFAULT_KNOWLEDGE
    if not input_path.is_file():
        print(f"error: no existe el fichero de entrada: {input_path}", file=sys.stderr)
        return 2
    if not knowledge_path.is_file():
        print(f"error: falta la cache de conocimiento: {knowledge_path}.", file=sys.stderr)
        print(FETCH_HINT, file=sys.stderr)
        return 2
    model, model_error = _load_model(args)
    if model_error:
        print(f"error: {model_error}", file=sys.stderr)
        return 2
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        observation = Observation.from_dict(raw)
        kb = KnowledgeBase.load(knowledge_path)
        result = predict(observation, kb, args.max_candidates, model=model)
    except json.JSONDecodeError as exc:
        print(f"error: JSON de entrada inválido: {exc}", file=sys.stderr)
        return 2
    except (ContractError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="augur", description="AUGUR WPS PIN predictor")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict ranked WPS PIN candidates from a router JSON")
    p.add_argument("-i", "--input", required=True, help="input JSON file")
    p.add_argument("--knowledge", help=f"knowledge cache (default: {DEFAULT_KNOWLEDGE})")
    p.add_argument("--max-candidates", type=int, default=None,
                   help="candidate cap, default 10, hard ceiling 10")
    model_group = p.add_mutually_exclusive_group()
    model_group.add_argument(
        "--model", help=f"tiny model checkpoint (.npz; default: {DEFAULT_MODEL} if it exists)",
    )
    model_group.add_argument(
        "--max-model", help="augur-max transformer checkpoint (.pt; requires torch)",
    )
    model_group.add_argument(
        "--no-model", action="store_true", help="use deterministic baseline only",
    )
    p.set_defaults(func=_cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
