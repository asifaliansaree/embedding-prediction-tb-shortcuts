"""Step 1c: make and FREEZE the splits. Run once, commit splits/splits.csv, never re-run.

Columns added:
  split_indist           train/val/test, patient-disjoint, stratified per source and label
  split_loho_<hospital>  test_ood = all of that hospital; the other training sources keep their
                         indist train/val, and their indist test becomes test_id, so one fold
                         gives both same-hospital and new-hospital AUROC (the cross-hospital drop)
Sources not in training_sources (kaggle_tb) get "exclude".
Run:  python src/make_splits.py
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import ROOT, find_output, load_cfg


def patient_split(df, fracs, seed):
    """Patient-disjoint train/val/test within one group of rows."""
    split = pd.Series("train", index=df.index)
    if len(df) < 5:
        return split
    test_frac = fracs["test"]
    val_frac = fracs["val"] / (1 - test_frac)
    g = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trv, te = next(g.split(df, groups=df["patient_id"]))
    split.iloc[te] = "test"
    rest = df.iloc[trv]
    g = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr, va = next(g.split(rest, groups=rest["patient_id"]))
    split.loc[rest.index[va]] = "val"
    return split


def make_splits(df, cfg):
    df = df.copy()
    train_src = set(cfg["training_sources"])
    df["split_indist"] = "exclude"
    for (src, lab), grp in df[df["source"].isin(train_src)].groupby(["source", "label"]):
        df.loc[grp.index, "split_indist"] = patient_split(grp, cfg["split_fracs"], cfg["seed"])
    for h in cfg["heldout_hospitals"]:
        col = f"split_loho_{h}"
        df[col] = np.where(df["source"] == h, "test_ood",
                           np.where(df["source"].isin(train_src),
                                    df["split_indist"].replace({"test": "test_id"}), "exclude"))
    return df


def main():
    cfg = load_cfg()
    out = ROOT / "splits" / "splits.csv"
    if out.exists():
        raise SystemExit(f"{out} already exists. Splits are frozen; delete it by hand only if you mean it.")
    df = pd.read_csv(find_output("manifest_dedup.csv"))
    df = make_splits(df, cfg)
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / "splits.sha256").write_text(digest + "\n")
    for c in [c for c in df.columns if c.startswith("split_")]:
        print(c, "\n", pd.crosstab([df["source"], df["label"]], df[c]), "\n")
    print("FROZEN:", out, "sha256", digest[:12])


if __name__ == "__main__":
    main()
