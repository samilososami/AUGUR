"""Command line interface for AUGUR."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .contract import ContractError, Observation
from .knowledge import KnowledgeBase
from .predictor import predict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE = REPO_ROOT / "data" / "cache" / "knowledge.json"
FETCH_HINT = "Ejecuta: python3 scripts/fetch_sources.py && python3 scripts/build_knowledge.py"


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
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        observation = Observation.from_dict(raw)
        kb = KnowledgeBase.load(knowledge_path)
        result = predict(observation, kb, args.max_candidates)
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
    p.set_defaults(func=_cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
