"""Step 3: extract frozen features ONCE per (model, variant) and save to disk.
Every later experiment loads these .npy files and runs in seconds on CPU.

Variants:
  clean     the image as is
  marked    the shortcut marker from config.yaml added (on EVERY image; trap.py picks rows)
  lungmask  everything outside the lungs zeroed (needs masks.py first)

Writes features/<model>_<variant>.npy (main pooling = mean of patch tokens), rows in splits/splits.csv order
       features/<model>_<pool>_<variant>.npy for extra poolings (cls; NEPA: last)
       features/sanity_<model>_<variant>.csv (NaN / constant / collapse check; fails the run if bad)
       features/<model>_<variant>_patches.npy for the first --save-patches test images (heatmaps)
Run:  python src/extract.py --model raddino --variant clean
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from common import ROOT, data_path, load_cfg, seed_all, work_dir
from markers import add_marker, apply_lung_mask
from models import Encoder
from nepa_utils import sanity


class DS(torch.utils.data.Dataset):
    def __init__(self, df, variant, cfg):
        self.df, self.variant, self.cfg = df.reset_index(drop=True), variant, cfg

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(data_path(r.proc_path)).convert("L")
        if self.variant == "marked":
            img = add_marker(img, self.cfg["marker"])
        elif self.variant == "lungmask":
            src, stem = r.image_id.split("/", 1)
            img = apply_lung_mask(img, Image.open(data_path(f"processed/masks/{src}/{stem}.png")))
        return img


def as_list(batch):
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="clean", choices=["clean", "marked", "lungmask"])
    ap.add_argument("--save-patches", type=int, default=300)
    ap.add_argument("--tag", default="", help="suffix, e.g. a different marker setting for the viva")
    a = ap.parse_args()
    cfg = load_cfg()
    seed_all(cfg["seed"])
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    enc = Encoder(a.model, cfg)
    bs = cfg["models"][a.model]["batch"]
    dl = torch.utils.data.DataLoader(DS(df, a.variant, cfg), batch_size=bs, num_workers=2,
                                     collate_fn=as_list)
    test_rows = set(np.flatnonzero(df["split_indist"].eq("test").values)[: a.save_patches])
    feats, patches, patch_rows, i0 = {}, [], [], 0
    for ims in tqdm(dl, desc=f"{a.model}/{a.variant}"):
        pools, p = enc(ims)
        for k, v in pools.items():
            feats.setdefault(k, []).append(v)
        if p is not None:
            for k in range(len(ims)):
                if i0 + k in test_rows:
                    patches.append(p[k]); patch_rows.append(i0 + k)
        i0 += len(ims)
    out = work_dir() / "features"
    out.mkdir(exist_ok=True)
    report = []
    for pool, chunks in feats.items():
        # main pooling: <model>_<variant>.npy ; extras: <model>_<pool>_<variant>.npy (e.g. nepa_last_clean.npy)
        name = f"{a.model}_{a.variant}{a.tag}" if pool == "main" else f"{a.model}_{pool}_{a.variant}{a.tag}"
        X = np.concatenate(chunks).astype(np.float32)
        np.save(out / f"{name}.npy", X)
        report.append(sanity(X, name))
        print("saved", out / f"{name}.npy", X.shape)
    pd.DataFrame(report).to_csv(out / f"sanity_{a.model}_{a.variant}{a.tag}.csv", index=False)
    if patches:
        name = f"{a.model}_{a.variant}{a.tag}"
        np.save(out / f"{name}_patches.npy", np.stack(patches))
        np.save(out / f"{name}_patch_rows.npy", np.array(patch_rows))
    if not all(r["ok"] for r in report):
        raise SystemExit("Sanity check failed (NaN, constant or collapsed features): fix preprocessing "
                         "or the attention mode before running any experiment.")

if __name__ == "__main__":
    main()
