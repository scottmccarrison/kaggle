"""Download a Kaggle competition into the project data/ directory.

Usage:
  .venv/bin/python scripts/download_competition.py house-prices-advanced-regression-techniques
  .venv/bin/python scripts/download_competition.py titanic --link-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug", help="competition slug, e.g. titanic")
    ap.add_argument(
        "--link-only",
        action="store_true",
        help="only (re)create the data/ symlink if cache already exists",
    )
    args = ap.parse_args()

    DATA_ROOT.mkdir(exist_ok=True)
    link = DATA_ROOT / args.slug

    if not args.link_only:
        import kagglehub

        try:
            path = Path(kagglehub.competition_download(args.slug))
        except Exception as e:  # noqa: BLE001 - surface Kaggle auth/rules errors clearly
            print(f"download failed: {type(e).__name__}: {e}", file=sys.stderr)
            print(
                "If this is 401: accept the competition rules in a browser while logged in,\n"
                "and confirm ~/.kaggle/access_token is a current API token.",
                file=sys.stderr,
            )
            return 1
        print(f"downloaded: {path}")
    else:
        path = Path.home() / ".cache" / "kagglehub" / "competitions" / args.slug
        if not path.exists():
            print(f"cache missing: {path}", file=sys.stderr)
            return 1

    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(path)
    print(f"linked: {link} -> {path}")

    for f in sorted(path.iterdir()):
        if f.is_file():
            print(f"  {f.name:24s} {f.stat().st_size:10,d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
