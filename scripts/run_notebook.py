#!/usr/bin/env python
"""Execute a notebook with the project venv and surface errors/metrics.

Usage:
  scripts/run_notebook.py house-prices-advanced-regression/house-prices.ipynb
  scripts/run_notebook.py path/to/nb.ipynb --out /tmp/executed.ipynb
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor
from nbformat import read, write

REPO_ROOT = Path(__file__).resolve().parents[1]
METRIC_RE = re.compile(
    r"(rmsle|rmse|mae|auc|accuracy|f1|score|baseline|holdout|cv)[^\d]{0,40}([0-9]*\.?[0-9]+)",
    re.I,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="where to write executed notebook")
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()

    nb_path = args.notebook if args.notebook.is_absolute() else REPO_ROOT / args.notebook
    if not nb_path.exists():
        print(f"notebook not found: {nb_path}", file=sys.stderr)
        return 2

    out_path = args.out or nb_path.with_name(nb_path.stem + ".executed.ipynb")
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    with nb_path.open() as f:
        nb = read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=args.timeout, kernel_name="python3")
    try:
        ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
        status = 0
    except CellExecutionError as e:
        print("NOTEBOOK FAILED", file=sys.stderr)
        print(str(e)[:2000], file=sys.stderr)
        status = 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        write(nb, f)
    print(f"wrote {out_path}")

    # surface likely metric lines from stdout outputs
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            text = ""
            if out.get("output_type") == "stream":
                text = "".join(out.get("text", []))
            elif out.get("output_type") in {"execute_result", "display_data"}:
                text = "".join(out.get("data", {}).get("text/plain", []))
            for line in text.splitlines():
                if METRIC_RE.search(line):
                    print("  |", line.strip())

    return status


if __name__ == "__main__":
    raise SystemExit(main())
