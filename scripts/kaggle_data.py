"""Resolve local vs Kaggle competition data paths.

Local layout (home-pc / agents):
    <repo>/data/<competition-slug>/{train,test,sample_submission}.csv
    which is usually a symlink into ~/.cache/kagglehub/competitions/...

Kaggle notebook layout:
    /kaggle/input/competitions/<competition-slug>/...
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("KAGGLE_DATA_ROOT", REPO_ROOT / "data"))


def competition_dir(slug: str) -> Path:
    """Return the directory holding this competition's files."""
    local = DATA_ROOT / slug
    if local.exists():
        return local

    kaggle_path = Path(f"/kaggle/input/competitions/{slug}")
    if kaggle_path.exists():
        return kaggle_path

    # some kernels mount without the competitions/ prefix
    alt = Path(f"/kaggle/input/{slug}")
    if alt.exists():
        return alt

    raise FileNotFoundError(
        f"No data for '{slug}'. Either run `kagglehub.competition_download('{slug}')` "
        f"and link it under {DATA_ROOT}/, or run inside a Kaggle notebook."
    )


def data_file(slug: str, name: str) -> Path:
    path = competition_dir(slug) / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path
