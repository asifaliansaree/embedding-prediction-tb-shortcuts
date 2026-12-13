"""Failure analysis on the E1 test predictions (clean images, all labels, mean pooling).

1. Error rate by artifact type: uses the 1,000 artifact labels (data/annotations.csv; the shared 100
   use the adjudicated human labels) on the test images that have them.
2. Error rate by TBX11K subclass (healthy / sick-but-not-TB / TB).
3. The 20 hardest test images per fold: highest log loss averaged over every encoder and seed,
   with how many encoders got them wrong. With images available (Kaggle), also a picture grid.

An error = the prediction is on the wrong side of 0.5. The probes use class-balanced weights, so 0.5 is
their natural threshold; the per-seed validation threshold is not stored with the predictions.

Writes results/error_by_artifact.csv, results/error_by_subclass.csv, results/hardest20_<fold>.csv,
       figures/error_by_artifact.png, figures/hardest20_<fold>.png (if the images are found)
Run:   python src/error_analysis.py          (CPU, seconds; images only needed for the grid)
"""
import glob
import re

import numpy as np
import pandas as pd

from common import ROOT, data_path, find_output, load_cfg, work_dir

ARTIFACTS = {"text_marker": "text marker", "tubes_wires": "tubes / wires",
             "black_border": "black border", "low_quality": "low quality (1-2)"}


def load_preds():
    """All E1 test predictions for mean pooling, clean images, all labels, one row per image x model x seed."""
    pats = set(glob.glob(str(ROOT / "results/preds/exp1_*_clean_lf1.0_heldout_*_s*.csv")))
    pats |= set(glob.glob(str(work_dir() / "results/preds/exp1_*_clean_lf1.0_heldout_*_s*.csv")))
    rx = re.compile(r"exp1_(?P<model>.+)_clean_lf1\.0_heldout_(?P<fold>[a-z]+)_s(?P<seed>\d)\.csv$")
    out = {}
    for p in sorted(pats):
        m = rx.search(p)
        if not m or m["model"].endswith(("_last", "_cls")):     # pooling ablations are not main results
            continue
        out[(m["model"], m["fold"], int(m["seed"]))] = p        # work_dir copy wins over the repo copy
    rows = []
    for (model, fold, seed), p in out.items():
        d = pd.read_csv(p).assign(model=model, fold=fold, seed=seed)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    eps = 1e-6
    d["wrong"] = (d.p >= 0.5).astype(int) != d.y
    d["logloss"] = -(d.y * np.log(d.p.clip(eps)) + (1 - d.y) * np.log((1 - d.p).clip(eps)))
    return d


def load_artifacts():
    a = pd.read_csv(ROOT / "data/annotations.csv")
    final = ROOT / "annotations/human_check/final_shared100.csv"
    if final.exists():   # adjudicated human labels override the AI labels on the shared 100
        f = pd.read_csv(final).set_index("image_id")
        a = a.set_index("image_id")
        cols = [c for c in ["text_marker", "tubes_wires", "black_border", "rotated", "quality"] if c in f]
        a.update(f[cols])
        a = a.reset_index()
    a["low_quality"] = (a["quality"] <= 2).astype(int)
    return a[["image_id"] + list(ARTIFACTS)]


def rate_ci(x, rng, n_boot=1000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    b = rng.choice(x, (n_boot, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def by_artifact(d, art, rng):
    # per image: error rate averaged over seeds, so each image counts once per model
    img = d.groupby(["model", "fold", "split", "image_id", "y"]).wrong.mean().reset_index()
    img = img.merge(art, on="image_id", how="inner")
    # Split by true label: artifacts are much more common on Montgomery/Shenzhen images, which also hold
    # more TB, so a pooled error rate would partly measure "more TB cases". not_tb -> false-positive rate,
    # tb -> miss rate.
    rows = []
    for (model, split), g in img.groupby(["model", "split"]):
        for col, name in ARTIFACTS.items():
            for label, sub in (("all", g), ("not_tb", g[g.y == 0]), ("tb", g[g.y == 1])):
                for has in (1, 0):
                    s = sub[sub[col] == has]
                    m, lo, hi = rate_ci(s.wrong, rng)
                    rows.append(dict(model=model, split=split, label=label, artifact=name, present=has,
                                     n=len(s), error_rate=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def by_subclass(d, splits):
    sub = splits[["image_id", "subclass"]]
    img = d.groupby(["model", "split", "image_id"]).wrong.mean().reset_index().merge(sub, on="image_id")
    img = img[img.image_id.str.startswith("tbx11k/")]
    return img.groupby(["model", "split", "subclass"]).wrong.agg(["mean", "size"]).reset_index() \
              .rename(columns={"mean": "error_rate", "size": "n"})


def hardest(d, fold, art, splits, k=20):
    f = d[d.fold == fold]
    g = f.groupby(["image_id", "split", "y"]).agg(mean_logloss=("logloss", "mean"), mean_p=("p", "mean")).reset_index()
    wrong_models = f.groupby(["image_id", "model"]).wrong.mean().gt(0.5).groupby("image_id").sum()
    g["n_models_wrong"] = g.image_id.map(wrong_models).astype(int)
    g["n_models"] = f.model.nunique()
    top = g.sort_values("mean_logloss", ascending=False).head(k)
    top = top.merge(art, on="image_id", how="left").merge(splits[["image_id", "source", "subclass", "proc_path"]],
                                                         on="image_id", how="left")
    return top


def plot_artifacts(t, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = t[(t.split == "test_id") & (t.label == "not_tb")]
    models = [m for m in ["resnet50", "dinov2", "ijepa", "nepa", "nepa_cxr", "raddino", "radjepa"] if m in set(t.model)]
    fig, axes = plt.subplots(1, len(ARTIFACTS), figsize=(4 * len(ARTIFACTS), 3.4), sharey=True)
    x = np.arange(len(models))
    for ax, name in zip(axes, ARTIFACTS.values()):
        for off, has, col in ((-0.2, 1, "#d62728"), (0.2, 0, "#7f7f7f")):
            s = t[(t.artifact == name) & (t.present == has)].set_index("model").reindex(models)
            ax.bar(x + off, s.error_rate, 0.4, color=col, label="present" if has else "absent",
                   yerr=[s.error_rate - s.ci_lo, s.ci_hi - s.error_rate], capsize=2)
        n1 = int(t[(t.artifact == name) & (t.present == 1)].n.max())
        ax.set_title(f"{name} (n = {n1} with)")
        ax.set_xticks(x, models, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("false-positive rate (non-TB images)")
    axes[0].legend(fontsize=8)
    fig.suptitle("False positives by artifact type: non-TB seen-hospital test images with artifact labels (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_hardest(top, fold, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, axes = plt.subplots(4, 5, figsize=(12, 10.5))
    for ax, r in zip(axes.flat, top.itertuples()):
        ax.imshow(Image.open(data_path(r.proc_path)).convert("L"), cmap="gray")
        arts = [n for c, n in ARTIFACTS.items() if getattr(r, c, 0) == 1]
        ax.set_title(f"{r.image_id.split('/')[0]} | {'TB' if r.y else 'not TB'}"
                     f"{' (' + r.subclass + ')' if isinstance(r.subclass, str) and r.subclass else ''}\n"
                     f"mean P(TB) {r.mean_p:.2f} | wrong in {r.n_models_wrong}/{r.n_models}"
                     + (f"\n{', '.join(arts)}" if arts else ""), fontsize=7)
        ax.axis("off")
    fig.suptitle(f"20 hardest test images, fold held-out {fold} (highest mean log loss over all encoders and seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    cfg = load_cfg()
    rng = np.random.default_rng(cfg["seed"])
    out_r, out_f = work_dir() / "results", work_dir() / "figures"
    out_r.mkdir(exist_ok=True)
    out_f.mkdir(exist_ok=True)
    d = load_preds()
    splits = pd.read_csv(ROOT / "splits/splits.csv")
    art = load_artifacts()
    print(f"{len(d)} predictions: models {sorted(d.model.unique())}")

    t = by_artifact(d, art, rng)
    t.to_csv(out_r / "error_by_artifact.csv", index=False)
    plot_artifacts(t, out_f / "error_by_artifact.png")
    s = by_subclass(d, splits)
    s.to_csv(out_r / "error_by_subclass.csv", index=False)
    for lab, what in (("not_tb", "false-positive rate (non-TB)"), ("tb", "miss rate (TB)")):
        print(f"\n{what} on seen hospitals, artifact present (1) vs absent (0):")
        sel = t[(t.split == "test_id") & (t.label == lab)]
        print(sel.pivot_table(index="model", columns=["artifact", "present"], values="error_rate").round(3).to_string())
        print("n:", sel[sel.model == sel.model.iloc[0]].set_index(["artifact", "present"]).n.to_dict())
    print("\nTBX11K subclass error rates (seen hospitals):")
    print(s[s.split == "test_id"].pivot_table(index="model", columns="subclass", values="error_rate").round(3))

    for fold in sorted(d.fold.unique()):
        top = hardest(d, fold, art, splits)
        top.drop(columns=["proc_path"]).to_csv(out_r / f"hardest20_{fold}.csv", index=False)
        print(f"\nhardest 20, held-out {fold}: splits {top.split.value_counts().to_dict()}, "
              f"sources {top.source.value_counts().to_dict()}, TB {int(top.y.sum())}/20, "
              f"wrong in all models: {(top.n_models_wrong == top.n_models).sum()}")
        try:
            plot_hardest(top, fold, out_f / f"hardest20_{fold}.png")
        except FileNotFoundError:
            print("  (images not available here: picture grid skipped; run on Kaggle with tb-01-data attached)")


if __name__ == "__main__":
    main()
