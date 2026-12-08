"""Step 1a: find every image in every source and write outputs/manifest.csv.

Columns: image_id, source, path, label (1=TB, 0=not TB), subclass, patient_id
Searches the whole input tree, so it works however Kaggle names the mounted folders.
Run:  python src/build_manifest.py
"""
from pathlib import Path

import pandas as pd

from common import input_root, load_cfg, work_dir

IMG_EXT = {".png", ".jpg", ".jpeg"}


def _imgs(root, must_contain):
    """All images whose path contains every string in must_contain (case-insensitive)."""
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            s = str(p).lower()
            if all(m.lower() in s for m in must_contain):
                yield p


def montgomery(root):
    # MontgomerySet/CXR_png/MCUCXR_0001_0.png  -> last digit is label
    for p in _imgs(root, ["montgomery", "cxr_png"]):
        yield dict(source="montgomery", path=p, label=int(p.stem[-1]), subclass="", patient_id=p.stem)


def shenzhen(root):
    # ChinaSet_AllFiles/CXR_png/CHNCXR_0001_0.png
    for p in _imgs(root, ["chncxr"]):
        if "mask" in str(p).lower():
            continue
        yield dict(source="shenzhen", path=p, label=int(p.stem[-1]), subclass="", patient_id=p.stem)


def tbx11k(root, sick_label):
    # TBX11K/imgs/{health,sick,tb}/*.png  (imgs/test has no labels, so it is skipped)
    for sub, lab in [("health", 0), ("sick", sick_label), ("tb", 1)]:
        for p in _imgs(root, ["tbx11k", f"/imgs/{sub}/"]):
            yield dict(source="tbx11k", path=p, label=lab, subclass=sub, patient_id=f"tbx_{p.stem}")


def kaggle_tb(root):
    # TB_Chest_Radiography_Database/{Normal,Tuberculosis}/*.png
    for sub, lab in [("/normal/", 0), ("/tuberculosis/", 1)]:
        for p in _imgs(root, ["tb_chest_radiography", sub]):
            yield dict(source="kaggle_tb", path=p, label=lab, subclass=sub.strip("/"),
                       patient_id=f"ktb_{p.stem}")


def main():
    cfg = load_cfg()
    root = input_root(cfg)
    rows = [*montgomery(root), *shenzhen(root),
            *tbx11k(root, cfg["sources"]["tbx11k"]["sick_but_not_tb_label"]), *kaggle_tb(root)]
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found under {root}. Attach the datasets first.")
    df["path"] = df["path"].astype(str)
    df = df.drop_duplicates("path")
    df["image_id"] = df["source"] + "/" + df["path"].map(lambda s: Path(s).stem)
    n = len(df)
    df = df.drop_duplicates("image_id")   # same dataset attached twice (e.g. two Kaggle mirrors)
    if len(df) < n:
        print(f"dropped {n - len(df)} files with a repeated image_id (same file in two mirrors)")
    out = work_dir() / "manifest.csv"
    df[["image_id", "source", "path", "label", "subclass", "patient_id"]].to_csv(out, index=False)
    print(df.groupby(["source", "label"]).size().unstack(fill_value=0))
    print("wrote", out)


if __name__ == "__main__":
    main()
