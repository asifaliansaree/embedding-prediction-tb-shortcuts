"""Student B, Tue 8 Dec: load every encoder once on one test image and write models.md.
A model that fails is reported, not fatal, so you can decide its backup (see synopsis "Risks").
Run (GPU notebook, internet on):  python src/check_models.py
"""
import time
import traceback

import numpy as np
from PIL import Image

from common import ROOT, load_cfg
from models import Encoder


def main():
    cfg = load_cfg()
    img = Image.fromarray((np.random.default_rng(0).random((512, 512)) * 255).astype(np.uint8))
    lines = ["| Model | HF / timm id | Params (M) | Input res | Embedding dim | Pooling | s / image | Status | License |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, spec in cfg["models"].items():
        try:
            enc = Encoder(name, cfg)
            x = enc.prep([img])
            t = time.time()
            feat, _ = enc([img] * 4)
            dt = (time.time() - t) / 4
            n = sum(p.numel() for p in enc.model.parameters()) / 1e6
            row = [name, spec["id"], f"{n:.0f}", f"{x.shape[-2]}×{x.shape[-1]}", str(feat.shape[1]),
                   spec.get("pool", "avgpool"), f"{dt:.3f}", "OK", "TODO: check HF page"]
            del enc
        except BaseException as e:   # SystemExit too (radjepa id not set yet)
            traceback.print_exc()
            row = [name, str(spec["id"]), "", "", "", "", "", f"FAILED: {str(e)[:60]}", ""]
        lines.append("| " + " | ".join(row) + " |")
        print(lines[-1])
    (ROOT / "models.md").write_text("# Encoders\n\n" + "\n".join(lines) +
                                    "\n\nSizes differ (ViT-B vs ViT-H): note this as a limitation.\n")
    print("wrote", ROOT / "models.md")


if __name__ == "__main__":
    main()
