"""NEPA (Next-Embedding Predictive Autoregression, Xu et al. 2025, arXiv 2512.16922) helpers.

NEPA is not a plain transformers AutoModel: the model class lives in the authors' repo
(models/vit_nepa). We clone it once and import ViTNepaModel from there.

Facts from the repo / HF config (checked 9 Dec 2026; re-check if loading fails):
  - weights: SixAILab/nepa-base-patch14-224 (ViT-B/14, 768-d, Apache-2.0). NOT the -sft repos.
  - input 224x224 only (RoPE, no position interpolation), mean = std = 0.5
  - 1 CLS + 256 patch tokens; causal attention by default (config.is_causal = True).
    We keep the default (the mode NEPA was pretrained in) and record it in models.md.
  - tested with transformers 4.56.2; older versions likely fail on its imports.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from common import ON_KAGGLE, ROOT

MEAN = STD = (0.5, 0.5, 0.5)
SIZE = 224


def ensure_repo(cfg):
    d = Path(cfg["nepa"]["repo_dir_kaggle"]) if ON_KAGGLE else ROOT / cfg["nepa"]["repo_dir_local"]
    if not (d / "models" / "vit_nepa").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", cfg["nepa"]["repo"], str(d)], check=True)
    return d


def import_vit_nepa(repo_dir):
    """Import the repo's models/vit_nepa package under the name 'nepa_vit_nepa'.
    A plain 'from models.vit_nepa import ...' fails here because our own src/models.py
    shadows the repo's 'models' package."""
    import importlib.util
    name = "nepa_vit_nepa"
    if name in sys.modules:
        return sys.modules[name]
    pkg = Path(repo_dir) / "models" / "vit_nepa"
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return sys.modules[name]   # the package's __init__ swaps itself for a transformers _LazyModule


def load_nepa(model_id, cfg):
    """Frozen NEPA encoder. The hub checkpoint is ViTNepaForPreTraining; loading the bare
    ViTNepaModel should map the encoder weights. We check that NO encoder weight is missing,
    because silently random weights would make every NEPA result meaningless."""
    ViTNepaModel = import_vit_nepa(ensure_repo(cfg)).ViTNepaModel
    model, info = ViTNepaModel.from_pretrained(model_id, output_loading_info=True)
    missing = [k for k in info["missing_keys"] if "pooler" not in k]
    if missing:
        raise RuntimeError(f"NEPA: {len(missing)} encoder weights not loaded, e.g. {missing[:5]}. "
                           "Try loading ViTNepaForPreTraining and using its .vit_nepa submodule.")
    return model.eval()


def find_cxr_checkpoint(cfg):
    """Folder of the NEPA-CXR weights (stretch S1): the final save of nepa_pretrain_cxr.py train,
    in this notebook's /kaggle/working or in an attached earlier notebook's output."""
    from common import work_dir
    name = f"nepa_cxr_heldout_{cfg['nepa']['heldout_for_cxr']}"
    roots = [work_dir()] + ([Path("/kaggle/input")] if ON_KAGGLE else [])
    for r in roots:
        for d in [r / name] + sorted(r.glob(f"**/{name}")):
            if (d / "model.safetensors").exists() and (d / "config.json").exists():
                print("NEPA-CXR weights:", d)
                return str(d)
    raise SystemExit(f"NEPA-CXR weights not found ({name}/model.safetensors). Run "
                     "`python src/nepa_pretrain_cxr.py train` first, or attach the notebook that did.")


def preprocess(images):
    """Grayscale X-ray → 3 channels → 224×224 → normalise with NEPA's own mean/std."""
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return torch.stack([tf(im.convert("L").convert("RGB")) for im in images])


def pool(last_hidden_state):
    """tokens = final-layer patch tokens (B, 256, D), CLS dropped.
    mean = main feature (same as other ViTs); last = E5 pooling ablation."""
    tokens = last_hidden_state[:, 1:]
    return {"mean": tokens.mean(1), "last": tokens[:, -1]}, tokens


def sanity(X, name=""):
    """Synopsis 'sanity checks before any experiment'. Fails on NaN/inf, dead (constant) dimensions,
    or collapse = almost no variation between images relative to the feature scale.
    Raw cosine is reported but NOT used: NEPA outputs share a large common offset, so even
    unrelated images have raw cosine ~0.997 while still differing informatively (checked 9 Dec:
    a standardised probe separated two subtle synthetic image types, AUROC 0.79)."""
    X = np.asarray(X, dtype=np.float64)
    std = X.std(0)
    Xc = X - X.mean(0)
    sv = np.linalg.svd(Xc, compute_uv=False) if len(X) > 1 else np.zeros(1)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    k = len(X)
    r = dict(name=name, n=int(k), dim=int(X.shape[1]),
             n_nan=int((~np.isfinite(X)).sum()),
             n_dead_dims=int((std <= 1e-6 * np.median(std)).sum()),   # relative: RadJEPA's features are ~1e-5 in size
             rel_variation=float(std.mean() / (np.abs(X).mean() + 1e-12)),
             raw_cos=float(((Xn @ Xn.T).sum() - k) / max(k * (k - 1), 1)),
             top_pc_share=float(sv[0] ** 2 / max((sv ** 2).sum(), 1e-24)))
    r["ok"] = r["n_nan"] == 0 and r["n_dead_dims"] == 0 and r["rel_variation"] > 1e-3
    print(("SANITY OK  " if r["ok"] else "SANITY FAIL") + f" {name}: {r}")
    return r
