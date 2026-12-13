"""Save the linear probes the demo needs, as small .npz files (no pickles, so sklearn versions don't matter).

Per encoder (fold held-out Shenzhen, so Shenzhen images are an UNSEEN hospital for the demo):
  - 3 TB probes (seeds 0-2, 90% train subsample, C tuned on validation), exactly as in E1
  - the validation Youden threshold of each
  - 1 shortcut-trap probe (split_indist, marker on 90% of TB training images, seed 0), as in E3

Writes probes/<model>.npz.  Run (CPU, needs the features attached):  python src/export_probes.py
"""
import argparse

import numpy as np
import pandas as pd

from common import ON_KAGGLE, ROOT, load_cfg, work_dir
from experiments import build_trap, fit_tuned, load_feats, subsample
from metrics import youden_threshold

DEFAULT = ["raddino", "dinov2", "ijepa", "nepa", "nepa_cxr", "radjepa", "resnet50"]


def flat(clf):
    sc, lr = clf[0], clf[-1]
    return sc.mean_.astype(np.float32), sc.scale_.astype(np.float32), lr.coef_[0].astype(np.float32), float(lr.intercept_[0])


def export(model, cfg, df, heldout="shenzhen"):
    X, y = load_feats(model, "clean"), df.label.values
    s = df[f"split_loho_{heldout}"].values
    tr_all, va = np.flatnonzero(s == "train"), np.flatnonzero(s == "val")
    out = {}
    for seed in range(cfg["n_seeds"]):
        rng = np.random.default_rng(cfg["seed"] + seed)
        tr = subsample(tr_all, y, cfg["probe"]["train_subsample"], rng)
        clf, C = fit_tuned(X[tr], y[tr], X[va], y[va], cfg["probe"]["C_grid"])
        mu, sd, w, b = flat(clf)
        out.update({f"mu{seed}": mu, f"sd{seed}": sd, f"w{seed}": w, f"b{seed}": b,
                    f"thr{seed}": youden_threshold(y[va], clf.predict_proba(X[va])[:, 1])})
    si = df.split_indist.values
    Xm = load_feats(model, "marked")
    rng = np.random.default_rng(cfg["seed"])
    trI, vaI = np.flatnonzero(si == "train"), np.flatnonzero(si == "val")
    clf, _ = fit_tuned(build_trap(X, Xm, y, trI, "train", 0.9, rng), y[trI],
                       build_trap(X, Xm, y, vaI, "train", 0.9, rng), y[vaI], cfg["probe"]["C_grid"])
    mu, sd, w, b = flat(clf)
    out.update(trap_mu=mu, trap_sd=sd, trap_w=w, trap_b=b)
    out["heldout"] = heldout
    d = work_dir() / "probes" if ON_KAGGLE else ROOT / "probes"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{model}.npz", **out)
    return d / f"{model}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT)
    a = ap.parse_args()
    cfg = load_cfg()
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    for m in a.models:
        try:
            print("saved", export(m, cfg, df))
        except FileNotFoundError as e:
            print(f"{m}: skipped ({e})")


if __name__ == "__main__":
    main()
