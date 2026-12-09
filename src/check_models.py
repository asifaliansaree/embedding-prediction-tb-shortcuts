"""Load test for every encoder (synopsis Tue 8 / Wed 9 Dec) → models.md.
Runs each model on a few images, checks output shape and that features are not NaN or constant.
A model that fails is reported, not fatal, so you can decide its backup (see synopsis "Risks").

Run (GPU, internet on):   python src/check_models.py                      # all models
                          python src/check_models.py --models nepa        # just NEPA (its own notebook)
                          python src/check_models.py --models nepa --images path/to/cxr1.png path/to/cxr2.png
Rows are kept in models.csv and merged, so separate runs (e.g. NEPA with its own transformers
version) end up in one models.md table.
"""
import argparse
import time
import traceback

import numpy as np
import pandas as pd
from PIL import Image

from common import ROOT, load_cfg
from models import Encoder
from nepa_utils import sanity

LICENSES = {"nepa": "Apache-2.0 (HF card)", "radjepa": "Apache-2.0 (HF card)"}   # fill the rest from each model's HF page


def test_images(paths):
    if paths:
        return [Image.open(p).convert("L") for p in paths]
    rng = np.random.default_rng(0)   # 8 different images so "not constant" can be checked
    return [Image.fromarray((rng.random((512, 512)) * 255).astype(np.uint8)) for _ in range(8)]


def check(name, spec, cfg, imgs):
    enc = Encoder(name, cfg)
    x = enc.prep(imgs[:1])
    t = time.time()
    pools, patches = enc(imgs)
    dt = (time.time() - t) / len(imgs)
    main = pools["main"]
    s = sanity(main, name) if len(imgs) > 1 else {"ok": bool(np.isfinite(main).all())}
    row = dict(model=name, id=spec["id"], family=spec.get("family", ""), pretrain=spec.get("pretrain", ""),
               params_M=round(sum(p.numel() for p in enc.model.parameters()) / 1e6, 1),
               input_res=f"{x.shape[-2]}x{x.shape[-1]}", embed_dim=main.shape[1],
               n_patch_tokens=None if patches is None else patches.shape[1],
               pooling="avgpool" if spec["lib"] == "timm" else "mean of patch tokens",
               extra_pools=",".join(spec.get("extra_pools", [])), attention=enc.attention_mode,
               sec_per_image=round(dt, 3), status="OK" if s["ok"] else "SANITY FAIL",
               license=LICENSES.get(name, "TODO"))
    del enc
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--images", nargs="*")
    a = ap.parse_args()
    cfg = load_cfg()
    imgs = test_images(a.images)
    names = a.models or list(cfg["models"])
    rows = []
    for name in names:
        spec = cfg["models"][name]
        try:
            rows.append(check(name, spec, cfg, imgs))
        except BaseException as e:   # SystemExit too (id not set yet)
            traceback.print_exc()
            rows.append(dict(model=name, id=spec["id"], family=spec.get("family", ""),
                             pretrain=spec.get("pretrain", ""), status=f"FAILED: {str(e)[:80]}"))
        print(rows[-1])
    csv = ROOT / "models.csv"
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    df = pd.concat([old[~old.get("model", pd.Series(dtype=str)).isin(names)] if len(old) else old,
                    pd.DataFrame(rows)])
    order = {m: i for i, m in enumerate(cfg["models"])}
    df = df.sort_values("model", key=lambda s: s.map(order)).reset_index(drop=True)
    df.to_csv(csv, index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.values]
    (ROOT / "models.md").write_text(
        "# Encoders\n\n" + "\n".join(md) +
        "\n\nNotes: sizes differ (ViT-B vs ViT-H): a limitation. Main feature = mean of patch tokens for every ViT.\n"
        "NEPA: default causal attention (the mode it was pretrained in), run in fp32. Its outputs share a large "
        "common offset (raw cosine ~0.997 between unrelated images); the differences between images are small "
        "but informative, and the probe standardises features, so this is not collapse.\n")
    print("wrote models.md")


if __name__ == "__main__":
    main()
