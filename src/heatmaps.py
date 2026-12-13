"""Heatmaps and "how much of the evidence is inside the lungs".

ViT encoders (exact, no gradients): the probe is linear on the MEAN of the patch tokens, so its logit splits
exactly into one term per patch:  logit = b + sum_i c_i,  c_i = w . ((p_i - mu) / sd) / N.
The map of c_i is the probe's heatmap. Uses the patch tokens extract.py saved for the first 300
split_indist test images (features/<model>_<variant>_patches.npy).

  in-lung share  = sum |c_i| over lung patches / sum |c_i|   (lung mask pooled onto the patch grid with the
                   encoder's own resize/crop). Chance level = the lung's share of the image (reported too).
  marker share   = the same for the marker square, on marked images, with the probe trained in the shortcut
                   trap (p = 0.9): how much of that probe's evidence sits on the marker.
  marker visible = share of the marker's pixels that survive each encoder's preprocessing (DINOv2's centre
                   crop removes most of it).

ResNet-50 baseline (--gradcam): Grad-CAM on the end-to-end model, same in-lung share.

Writes results/heatmap_shares.csv (per image), results/heatmap_summary.csv, results/marker_visibility.csv,
       figures/heatmaps_examples.png, figures/heatmaps_inlung.png, figures/heatmaps_marker.png
Run:   python src/heatmaps.py [--gradcam]     (CPU is fine; needs extract outputs + tb-02 masks attached)
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from common import ROOT, data_path, find_output, load_cfg, work_dir
from markers import add_marker

VIT_MODELS = ["dinov2", "ijepa", "nepa", "nepa_cxr", "raddino", "radjepa"]


# ---------- geometry: where each image pixel lands in the encoder's input ----------
_PROC = {}


def to_input(model, cfg, pil_l):
    """Apply the encoder's own spatial preprocessing (resize / centre crop) to a grayscale image.
    Returns a float array in [0, 1] at the encoder's input size."""
    spec = cfg["models"][model]
    if spec["lib"] == "hf":
        from transformers import AutoImageProcessor
        if model not in _PROC:
            _PROC[model] = AutoImageProcessor.from_pretrained(spec["id"])
        kw = {}
        if spec.get("no_crop"):
            kw = dict(do_center_crop=False, size={"height": spec["input"], "width": spec["input"]})
        x = _PROC[model](images=[pil_l.convert("RGB")], return_tensors="np",
                         do_normalize=False, do_rescale=False, **kw)["pixel_values"][0, 0]
        return x.astype(np.float32) / 255.0
    if spec["lib"] == "timm":
        import timm
        from torchvision import transforms as T
        dc = timm.data.resolve_data_config({}, pretrained_cfg=timm.models.get_pretrained_cfg(spec["id"]).to_dict())
        tf = timm.data.create_transform(**dc)
        geo = T.Compose([t for t in tf.transforms if isinstance(t, (T.Resize, T.CenterCrop))])
        return np.asarray(geo(pil_l.convert("L")), dtype=np.float32) / 255.0
    return np.asarray(pil_l.convert("L").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0


def to_grid(a, g):
    """Average-pool an input-sized array onto the g x g patch grid."""
    s = a.shape[0] // g
    return a[: g * s, : g * s].reshape(g, s, g, s).mean((1, 3))


def marker_image(cfg):
    return add_marker(Image.new("L", (cfg["image_size"], cfg["image_size"]), 0), cfg["marker"])


def marker_visibility(cfg, models):
    """Share of the marker's pixels that reach the encoder, counted on the original image's scale.
    A centred reference square (never cropped) gives the resize factor, so a crop that also zooms in
    is not mistaken for 'more marker'."""
    S = cfg["image_size"]
    m = marker_image(cfg)
    n_marker = (np.asarray(m) > 127).sum()
    ref = Image.new("L", (S, S), 0)
    ref.paste(255, (S // 2 - S // 8, S // 2 - S // 8, S // 2 + S // 8, S // 2 + S // 8))
    n_ref = (np.asarray(ref) > 127).sum()
    rows = []
    for name in models:
        px_per_input_px = n_ref / (to_input(name, cfg, ref) > 0.5).sum()   # original pixels per input pixel
        kept = (to_input(name, cfg, m) > 0.5).sum() * px_per_input_px
        rows.append(dict(model=name, input_px=to_input(name, cfg, m).shape[0],
                         marker_visible=float(min(kept / n_marker, 1.0))))
    return pd.DataFrame(rows)


# ---------- patch-probe heatmaps ----------
def fit_probe(X, y, tr, va, cfg):
    from experiments import fit_tuned
    clf, C = fit_tuned(X[tr], y[tr], X[va], y[va], cfg["probe"]["C_grid"])
    return clf


def patch_contrib(clf, P):
    """P: (n, N, D) patch tokens -> (n, N) exact per-patch logit contributions."""
    sc, lr = clf[0], clf[-1]
    w = lr.coef_[0] / sc.scale_
    return ((P.astype(np.float32) - sc.mean_) @ w) / P.shape[1]


def trap_probe(Xc, Xm, y, s, cfg, p=0.9, seed=0):
    from experiments import build_trap, fit_tuned
    rng = np.random.default_rng(cfg["seed"] + seed)
    tr, va = np.flatnonzero(s == "train"), np.flatnonzero(s == "val")
    clf, _ = fit_tuned(build_trap(Xc, Xm, y, tr, "train", p, rng), y[tr],
                       build_trap(Xc, Xm, y, va, "train", p, rng), y[va], cfg["probe"]["C_grid"])
    return clf


def share(c, m):
    a = np.abs(c)
    return float((a * m).sum() / max(a.sum(), 1e-12))


def run_vit(model, cfg, df, keep):
    y, s = df.label.values, df.split_indist.values
    tr, va = np.flatnonzero(s == "train"), np.flatnonzero(s == "val")
    Xc = np.load(find_output(f"features/{model}_clean.npy"))
    P = np.load(find_output(f"features/{model}_clean_patches.npy"))
    rows_idx = np.load(find_output(f"features/{model}_clean_patch_rows.npy"))
    g = int(round(np.sqrt(P.shape[1])))
    clf = fit_probe(Xc, y, tr, va, cfg)
    C = patch_contrib(clf, P)                                    # (n, N)
    out, maps = [], {}
    for k, ri in enumerate(rows_idx):
        r = df.iloc[ri]
        src, stem = r.image_id.split("/", 1)
        lung = to_grid(to_input(model, cfg, Image.open(data_path(f"processed/masks/{src}/{stem}.png"))), g)
        out.append(dict(model=model, image_id=r.image_id, source=src, y=int(r.label), variant="clean",
                        in_lung_share=share(C[k], lung.ravel()), lung_area=float(lung.mean())))
        if r.image_id in keep:
            maps[r.image_id] = C[k].reshape(g, g)
    # marker share with the trap probe, on marked images
    mk = {}
    try:
        Xm = np.load(find_output(f"features/{model}_marked.npy"))
        Pm = np.load(find_output(f"features/{model}_marked_patches.npy"))
        clf_t = trap_probe(Xc, Xm, y, s, cfg)
        Cm = patch_contrib(clf_t, Pm)
        mgrid = to_grid(to_input(model, cfg, marker_image(cfg)), g).ravel()
        for k, ri in enumerate(rows_idx):
            out.append(dict(model=model, image_id=df.image_id.iloc[ri], source=df.source.iloc[ri],
                            y=int(df.label.iloc[ri]), variant="marked_trap_p0.9",
                            marker_share=share(Cm[k], mgrid), marker_area=float(mgrid.mean())))
        mk = {df.image_id.iloc[ri]: Cm[k].reshape(g, g) for k, ri in enumerate(rows_idx)
              if df.image_id.iloc[ri] in keep}
    except FileNotFoundError as e:
        print(f"  {model}: no marked patches ({e}); marker share skipped")
    return out, maps, mk


# ---------- Grad-CAM for the end-to-end ResNet-50 ----------
def run_gradcam(cfg, df, rows_idx, keep, fold="heldout_shenzhen", seed=0):
    import timm
    import torch
    from torchvision import transforms as T
    ck = find_output(f"resnet50_{fold}_s{seed}.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("resnet50.a1_in1k", pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    model.eval().to(dev)
    feats = {}
    layer = model.layer4
    layer.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    layer.register_full_backward_hook(lambda m, gi, go: feats.__setitem__("g", go[0]))
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out, maps = [], {}
    for ri in rows_idx:
        r = df.iloc[ri]
        x = tf(Image.open(data_path(r.proc_path)).convert("RGB"))[None].to(dev).requires_grad_(True)
        model.zero_grad()
        model(x)[0, 0].backward()
        a, gr = feats["a"][0], feats["g"][0]
        cam = torch.relu((gr.mean((1, 2), keepdim=True) * a).sum(0)).detach().cpu().numpy()   # 7x7
        cam = np.asarray(Image.fromarray(cam).resize((224, 224), Image.BILINEAR))
        src, stem = r.image_id.split("/", 1)
        lung = np.asarray(Image.open(data_path(f"processed/masks/{src}/{stem}.png")).convert("L")
                          .resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255
        out.append(dict(model="resnet50_finetuned", image_id=r.image_id, source=src, y=int(r.label),
                        variant="clean", in_lung_share=share(cam, lung), lung_area=float(lung.mean())))
        if r.image_id in keep:
            maps[r.image_id] = cam
    return out, maps


# ---------- figures ----------
def plot_examples(df, keep, maps, models, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = [i for i in keep if all(i in maps.get(m, {}) for m in models)]
    if not ids or not models:
        return
    fig, axes = plt.subplots(len(ids), len(models) + 1, figsize=(2.1 * (len(models) + 1), 2.3 * len(ids)), squeeze=False)
    lab = df.set_index("image_id").label
    for r, iid in enumerate(ids):
        img = Image.open(data_path(df.set_index("image_id").proc_path[iid])).convert("L").resize((224, 224))
        axes[r, 0].imshow(img, cmap="gray")
        axes[r, 0].set_title(f"{iid.split('/')[0]} | {'TB' if lab[iid] else 'not TB'}", fontsize=7)
        for c, m in enumerate(models, 1):
            h = maps[m][iid]
            v = np.abs(h).max() + 1e-12
            axes[r, c].imshow(img, cmap="gray")
            axes[r, c].imshow(np.asarray(Image.fromarray(h.astype(np.float32)).resize((224, 224), Image.BILINEAR)),
                              cmap="bwr", vmin=-v, vmax=v, alpha=0.5)
            if r == 0:
                axes[r, c].set_title(m, fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140)


def plot_summary(summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from report import COLOURS
    s = summ.dropna(subset=["in_lung_share"])
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    ax.bar(s.model, s.in_lung_share, yerr=s.in_lung_share_sd, capsize=3,
           color=[COLOURS.get(m, "#4C72B0") for m in s.model])
    ax.scatter(s.model, s.lung_area, marker="_", s=600, color="k", label="lung share of the image (chance)")
    ax.set_ylabel("share of |heatmap| inside the lungs")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=VIT_MODELS)
    ap.add_argument("--gradcam", action="store_true", help="also Grad-CAM on the end-to-end ResNet-50")
    a = ap.parse_args()
    cfg = load_cfg()
    df = pd.read_csv(ROOT / "splits" / "splits.csv")
    out_r, out_f = work_dir() / "results", work_dir() / "figures"
    out_r.mkdir(exist_ok=True)
    out_f.mkdir(exist_ok=True)

    vis = marker_visibility(cfg, [m for m in ["resnet50"] + VIT_MODELS + ["dinov2_nocrop"] if m in cfg["models"]
                                  and (cfg["models"][m]["id"] or m == "nepa_cxr")])
    vis.to_csv(out_r / "marker_visibility.csv", index=False)
    print("share of the marker visible to each encoder:\n", vis.round(3).to_string(index=False))

    test_rows = np.flatnonzero(df.split_indist.eq("test").values)[:300]
    t = df.iloc[test_rows]
    keep = list(t[t.label == 1].image_id[:2]) + list(t[(t.label == 0) & (t.source == "tbx11k")].image_id[:1]) \
        + list(t[(t.label == 0) & (t.source != "tbx11k")].image_id[:1])
    rows, maps, mmaps = [], {}, {}
    for m in a.models:
        try:
            r, mp, mk = run_vit(m, cfg, df, set(keep))
        except FileNotFoundError as e:
            print(f"{m}: skipped ({e})")
            continue
        rows += r
        maps[m], mmaps[m] = mp, mk
        print(f"{m}: done")
    if a.gradcam:
        try:
            r, mp = run_gradcam(cfg, df, test_rows, set(keep))
            rows += r
            maps["resnet50_finetuned"] = mp
        except FileNotFoundError as e:
            print("Grad-CAM skipped:", e)
    per = pd.DataFrame(rows)
    per.to_csv(out_r / "heatmap_shares.csv", index=False)
    clean, mark = per[per.variant == "clean"], per[per.variant != "clean"]
    summ = clean.groupby("model").agg(in_lung_share=("in_lung_share", "mean"), in_lung_share_sd=("in_lung_share", "std"),
                                      lung_area=("lung_area", "mean"), n=("image_id", "size"))
    summ["in_lung_share_tb"] = clean[clean.y == 1].groupby("model").in_lung_share.mean()
    if len(mark):
        summ = summ.join(mark.groupby("model").agg(marker_share=("marker_share", "mean"),
                                                    marker_area=("marker_area", "mean")))
    summ = summ.join(vis.set_index("model").marker_visible)
    order = [m for m in ["resnet50_finetuned"] + VIT_MODELS if m in summ.index]
    summ = summ.reindex(order).reset_index()
    summ.to_csv(out_r / "heatmap_summary.csv", index=False)
    print("\n", summ.round(3).to_string(index=False))
    plot_summary(summ, out_f / "heatmaps_inlung.png")
    plot_examples(df, keep, maps, [m for m in ["resnet50_finetuned"] + VIT_MODELS if m in maps], out_f / "heatmaps_examples.png",
                  "Where the TB evidence is (red = towards TB, blue = against); clean test images")
    plot_examples(df, keep[:2], mmaps, [m for m in VIT_MODELS if mmaps.get(m)], out_f / "heatmaps_marker.png",
                  "Shortcut-trap probe (p = 0.9) on marked images: evidence on the bottom-left marker")


if __name__ == "__main__":
    main()
