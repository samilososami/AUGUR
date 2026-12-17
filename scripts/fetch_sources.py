#!/usr/bin/env python3
"""Download third-party sources into data/cache/raw/<source>/<file>.

Nothing downloaded here is committed to git. Some upstream tables are GPL-3.0;
see data/sources.json and THIRD_PARTY_NOTICES.md before redistributing any
generated knowledge pack.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
CACHE_ROOT = REPO_ROOT / "data" / "cache" / "raw"


def load_manifest(path: Path = SOURCES_PATH) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise SystemExit(f"{path} no contiene una lista 'sources' válida")
    return data


def download(url: str, dest: Path, timeout: int = 45) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "augur/0.1 (research prototype)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    return len(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Descarga las fuentes catalogadas de AUGUR")
    parser.add_argument("--force", action="store_true", help="redescargar aunque exista en caché")
    parser.add_argument("--only", action="append", default=[], metavar="SOURCE_ID",
                        help="limitar a un source id (se puede repetir)")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    selected = set(args.only)
    downloaded = skipped = failed = 0
    total_bytes = 0

    for source in manifest["sources"]:
        sid = str(source["id"])
        if selected and sid not in selected:
            continue
        files = source.get("raw_files") or []
        if not files:
            continue
        for item in files:
            name = str(item["name"])
            url = str(item["url"])
            dest = CACHE_ROOT / sid / name
            if dest.exists() and not args.force:
                print(f"= {sid}/{name} (ya en caché)")
                skipped += 1
                continue
            try:
                size = download(url, dest)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"! {sid}/{name}: {exc}", file=sys.stderr)
                failed += 1
                continue
            print(f"+ {sid}/{name} ({size} bytes)")
            downloaded += 1
            total_bytes += size

    print(f"hecho: {downloaded} descargados ({total_bytes} bytes), {skipped} en caché, {failed} fallos")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
