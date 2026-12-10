"""Shared helpers: config, paths that work both locally and on Kaggle, seeding."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ON_KAGGLE = Path("/kaggle/input").exists()


def load_cfg():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def input_root(cfg):
    return Path(cfg["input_root_kaggle"]) if ON_KAGGLE else ROOT / cfg["input_root_local"]


def work_dir():
    """Where outputs go. On Kaggle only /kaggle/working is writable and saved with the notebook version."""
    d = Path("/kaggle/working") if ON_KAGGLE else ROOT / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_output(rel):
    """Find a file made by an earlier notebook. On Kaggle, earlier notebook outputs are attached
    as inputs (Add Input -> Your Work), so look in /kaggle/working first, then all of /kaggle/input."""
    p = work_dir() / rel
    if p.exists():
        return p
    if ON_KAGGLE:
        hits = list(Path("/kaggle/input").rglob(rel))
        if hits:
            return hits[0]
    if (ROOT / rel).exists():
        return ROOT / rel
    raise FileNotFoundError(f"{rel} not found in working dir or attached inputs")


_BASE = None


def data_path(rel):
    """Resolve a path stored relative to the work dir (e.g. processed/shenzhen/x.png).
    In a later Kaggle notebook those files live in an attached earlier notebook output,
    so search /kaggle/input/* for the folder that holds them (once, then cache)."""
    global _BASE
    if (work_dir() / rel).exists():
        return work_dir() / rel
    if _BASE is None:   # all folders under attached inputs that hold a processed/ tree (searched once)
        _BASE = [p.parent for p in Path("/kaggle/input").glob("**/processed") if p.is_dir()] if ON_KAGGLE else []
    # check the file itself, not just the top folder: a script may already have created
    # /kaggle/working/processed/masks, which must not hide the images in an attached input
    for b in _BASE:
        if (b / rel).exists():
            return b / rel
    return work_dir() / rel


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
