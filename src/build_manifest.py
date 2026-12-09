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


TBX_CLASS = {"health": 0, "healthy": 0, "tb": 1, "active_tb": 1, "latent_tb": 1}   # sick* handled below


def _tbx_label(value, sick_label):
    v = str(value).strip().lower().replace(" ", "_")
    if v.startswith("sick"):                      # "sick", "sick_but_no_tb"
        return "sick", sick_label
    return (v, TBX_CLASS[v]) if v in TBX_CLASS else (v, None)


def tbx11k(root, sick_label):
    """Two layouts are supported:
    1) official: TBX11K/imgs/{health,sick,tb}/*.png  (imgs/test has no labels, so it is skipped)
    2) Kaggle mirrors such as 'tbx11k-simplified': one image folder + a CSV with a file-name column
       and a class column (values like healthy / sick_but_no_tb / tb). One image may appear on several
       rows (one per bounding box); each image is kept once."""
    seen = set()
    for sub in ("health", "sick", "tb"):
        for p in _imgs(root, ["tbx11k", f"/imgs/{sub}/"]):
            name, lab = _tbx_label(sub, sick_label)
            seen.add(p.name)
            yield dict(source="tbx11k", path=p, label=lab, subclass=name, patient_id=f"tbx_{p.stem}")
    if seen:
        return
    imgs = {p.name: p for p in _imgs(root, ["tbx11k"])}
    for csv in [c for c in root.rglob("*.csv") if "tbx11k" in str(c).lower()]:
        df = pd.read_csv(csv)
        cols = {c.lower(): c for c in df.columns}
        fcol = next((cols[c] for c in ("fname", "filename", "file_name", "image", "image_name", "image_id") if c in cols), None)
        kcol = next((cols[c] for c in ("image_type", "class", "label_name", "category", "type") if c in cols), None)
        if fcol is None or kcol is None:
            print(f"TBX11K: skipping {csv.name}: columns {list(df.columns)} (need a file-name and a class column)")
            continue
        print(f"TBX11K: reading {csv.name} (file column '{fcol}', class column '{kcol}'), "
              f"classes {sorted(df[kcol].astype(str).unique())}")
        for f, k in df.drop_duplicates(fcol)[[fcol, kcol]].itertuples(index=False):
            p = imgs.get(str(f).split("/")[-1])
            name, lab = _tbx_label(k, sick_label)
            if p is None or lab is None or p.name in seen:
                continue
            seen.add(p.name)
            yield dict(source="tbx11k", path=p, label=lab, subclass=name, patient_id=f"tbx_{p.stem}")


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
    for src in ("montgomery", "shenzhen", "tbx11k", "kaggle_tb"):
        if (df["source"] == src).sum() == 0:
            print(f"WARNING: no {src} images found. Check its folder names against the patterns in build_manifest.py")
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
