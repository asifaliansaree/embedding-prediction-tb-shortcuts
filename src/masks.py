"""Step 2: lung masks. Montgomery uses its manual masks; everything else uses the
torchxrayvision PSPNet lung segmenter. Check ~20 masks by eye before trusting them,
and report Dice of the segmenter vs Montgomery's manual masks.

Writes processed/masks/<source>/<stem>.png (255 = lung) and mask_dice_montgomery.csv
Run:  python src/masks.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from common import ROOT, data_path, input_root, load_cfg, work_dir


def load_segmenter():
    import torchxrayvision as xrv
    seg = xrv.baseline_models.chestx_det.PSPNet().eval()
    lung_idx = [seg.targets.index("Left Lung"), seg.targets.index("Right Lung")]
    return seg, lung_idx


@torch.no_grad()
def predict_mask(seg, lung_idx, gray_512, device):
    import torchxrayvision as xrv
    x = xrv.datasets.normalize(np.asarray(gray_512, dtype=np.float32), 255)[None, None]
    logits = seg(torch.from_numpy(x).to(device))[0, lung_idx]
    return (torch.sigmoid(logits).amax(0) > 0.5).cpu().numpy()


def index_manual_masks(root):
    """{(side, stem): path} for Montgomery's ManualMask/leftMask and rightMask folders."""
    idx = {}
    for side in ("leftMask", "rightMask"):
        for p in root.rglob(f"{side}/*.png"):
            idx[(side, p.stem)] = p
    return idx


def montgomery_manual(idx, stem, size):
    m = None
    for side in ("leftMask", "rightMask"):
        if (side, stem) in idx:
            a = np.asarray(Image.open(idx[(side, stem)]).convert("L").resize((size, size), Image.NEAREST)) > 127
            m = a if m is None else (m | a)
    return m


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def main():
    cfg = load_cfg()
    out = work_dir()
    size = cfg["image_size"]
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seg, lung_idx = load_segmenter()
    seg.to(device)
    manual_idx = index_manual_masks(input_root(cfg))
    dices = []
    for r in tqdm(df.itertuples(), total=len(df)):
        dst = out / "processed" / "masks" / r.source / (r.image_id.split("/", 1)[1] + ".png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(data_path(r.proc_path)).convert("L").resize((512, 512))
        pred = predict_mask(seg, lung_idx, img, device)
        pred = np.asarray(Image.fromarray(pred.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
        mask = pred
        if r.source == "montgomery":
            manual = montgomery_manual(manual_idx, Path(r.path).stem, size)
            if manual is not None:
                dices.append(dict(image_id=r.image_id, dice=dice(pred, manual)))
                mask = manual
        Image.fromarray(mask.astype(np.uint8) * 255).save(dst)
    if dices:
        d = pd.DataFrame(dices)
        d.to_csv(out / "mask_dice_montgomery.csv", index=False)
        print(f"segmenter vs manual Dice on Montgomery: {d.dice.mean():.3f} ± {d.dice.std():.3f}")


if __name__ == "__main__":
    main()
