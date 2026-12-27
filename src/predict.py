"""One chest X-ray in, TB probability out, plus the evidence map and the shortcut test. Used by app.py.

    python src/predict.py path/to/xray.png --model raddino

Uses the frozen encoder and the probes from export_probes.py (probes/<model>.npz), trained WITHOUT
Shenzhen images. Research prototype: not for clinical use.
"""
import argparse

import numpy as np
from PIL import Image

from common import ROOT, load_cfg
from markers import add_marker


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Predictor:
    def __init__(self, model, cfg=None):
        from models import Encoder
        self.cfg = cfg or load_cfg()
        self.model = model
        self.enc = Encoder(model, self.cfg)
        self.pr = dict(np.load(ROOT / "probes" / f"{model}.npz"))
        self.n_seeds = sum(k.startswith("w") and k[1:].isdigit() for k in self.pr)

    def _prep(self, img):
        # same as the training data: grayscale, resized to config image_size (dedup.py)
        s = self.cfg["image_size"]
        return img.convert("L").resize((s, s), Image.BILINEAR)

    def _params(self, key):
        """key '0', '1', ... = TB probe of that seed; 'trap' = the shortcut-trap probe."""
        n = (lambda k: f"trap_{k}") if key == "trap" else (lambda k: f"{k}{key}")
        return self.pr[n("mu")], self.pr[n("sd")], self.pr[n("w")], float(self.pr[n("b")])

    def _logit(self, x, key):
        mu, sd, w, b = self._params(key)
        return float(((x - mu) / sd) @ w + b)

    def _features(self, img):
        pools, patches = self.enc([img])
        return pools["main"][0].astype(np.float32), (None if patches is None else patches[0].astype(np.float32))

    def heatmap(self, patches, seed=0):
        """Exact per-patch contribution to the seed-0 probe's logit (see heatmaps.py)."""
        if patches is None:
            return None
        w = self.pr[f"w{seed}"] / self.pr[f"sd{seed}"]
        c = (patches - self.pr[f"mu{seed}"]) @ w / len(patches)
        g = int(round(np.sqrt(len(c))))
        return c.reshape(g, g)

    def predict(self, img):
        img = self._prep(img)
        x, patches = self._features(img)
        ps = np.array([sigmoid(self._logit(x, str(k))) for k in range(self.n_seeds)])
        thr = float(np.mean([self.pr[f"thr{k}"] for k in range(self.n_seeds)]))
        if not np.isfinite(thr):   # degenerate validation ROC (never seen on the real data); fall back to 0.5
            thr = 0.5
        return dict(p=float(ps.mean()), p_low=float(ps.min()), p_high=float(ps.max()), p_seeds=ps.tolist(),
                    threshold=thr, tb_suspected=bool(ps.mean() >= thr), heatmap=self.heatmap(patches), image=img)

    def shortcut_test(self, img, marker=None):
        """Add the shortcut-trap marker. A probe trained where the marker meant TB (p = 0.9) shows how much
        a shortcut can move the prediction; the main probe should hardly move. marker overrides config settings."""
        img = self._prep(img)
        marked = add_marker(img, {**self.cfg["marker"], **(marker or {})})
        x0, _ = self._features(img)
        x1, _ = self._features(marked)
        main0 = float(np.mean([sigmoid(self._logit(x0, str(k))) for k in range(self.n_seeds)]))
        main1 = float(np.mean([sigmoid(self._logit(x1, str(k))) for k in range(self.n_seeds)]))
        return dict(marked=marked, main_before=main0, main_after=main1,
                    trap_before=sigmoid(self._logit(x0, "trap")), trap_after=sigmoid(self._logit(x1, "trap")))


def overlay(img, h, size=448, strength=0.45):
    """Heatmap on the X-ray as an RGB image (red = towards TB, blue = against)."""
    import matplotlib
    matplotlib.use("Agg")
    base = np.asarray(img.convert("L").resize((size, size)), dtype=np.float32) / 255
    if h is None:
        return Image.fromarray((np.stack([base] * 3, -1) * 255).astype(np.uint8))
    v = np.abs(h).max() + 1e-12
    hm = np.asarray(Image.fromarray(((h / v + 1) / 2).astype(np.float32)).resize((size, size), Image.BILINEAR))
    col = matplotlib.colormaps["bwr"](hm)[..., :3]
    a = strength * np.abs(hm * 2 - 1)[..., None]
    out = (1 - a) * base[..., None] + a * col
    return Image.fromarray((out.clip(0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="raddino")
    a = ap.parse_args()
    pr = Predictor(a.model)
    r = pr.predict(Image.open(a.image))
    print(f"P(TB) = {r['p']:.3f} (seeds {r['p_low']:.3f}-{r['p_high']:.3f}), threshold {r['threshold']:.3f} -> "
          f"{'TB suspected' if r['tb_suspected'] else 'no TB suspected'}")
    s = pr.shortcut_test(Image.open(a.image))
    print(f"shortcut test: main probe {s['main_before']:.3f} -> {s['main_after']:.3f}; "
          f"shortcut-trained probe {s['trap_before']:.3f} -> {s['trap_after']:.3f}")


if __name__ == "__main__":
    main()
