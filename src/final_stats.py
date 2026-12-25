"""Extra statistics and figures for the final report (CPU, only needs the committed results/).

  1. paired bootstrap over the unseen-hospital images: fine-tuned vs frozen RAD-DINO / RadJEPA,
     NEPA-CXR vs NEPA, DINOv2 without vs with its centre crop (AUROC averaged over the 3 seeds)
  2. false positives by artifact WITHIN one source, because text markers and hospitals go together
  3. figures/report/f15_finetune.png, f16_nepa_cxr.png, f17_e3.png

Run: python src/final_stats.py   -> results/final_bootstrap.csv, results/artifact_by_source.csv
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

from error_analysis import load_artifacts, load_preds

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures" / "report"
C1, C2, C3 = "#4C72B0", "#DD8452", "#8c0000"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def probe(model, fold="heldout_shenzhen", seed=0):
    f = next((RES / "preds").glob(f"exp1_{model}_clean_lf1.0_{fold}_s{seed}.csv"))
    d = pd.read_csv(f)
    return d[d.split == "test_ood"].set_index("image_id").sort_index()


def tuned(model, seed=0):
    d = pd.read_csv(RES / "preds" / f"finetune_e1_{model}_s{seed}.csv")
    return d[d.split == "test_ood"].set_index("image_id").sort_index()


def paired(a, b, n=2000):
    """a, b: lists of per-seed frames. Difference of the seed-averaged AUROCs, resampling images."""
    y = a[0].y.values
    assert all((f.index == a[0].index).all() for f in a + b)
    A, B = np.array([f.p.values for f in a]), np.array([f.p.values for f in b])
    auc = lambda P, i: np.mean([roc_auc_score(y[i], p[i]) for p in P])
    rng, full = np.random.default_rng(0), np.arange(len(y))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(auc(B, i) - auc(A, i))
    return auc(A, full), auc(B, full), auc(B, full) - auc(A, full), *np.percentile(d, [2.5, 97.5])


def bootstraps():
    S = range(3)
    todo = [("NEPA -> NEPA-CXR", [probe("nepa", seed=s) for s in S], [probe("nepa_cxr", seed=s) for s in S]),
            ("DINOv2 -> DINOv2 no crop", [probe("dinov2", seed=s) for s in S], [probe("dinov2_nocrop", seed=s) for s in S])]
    for n, m in (("RAD-DINO", "raddino"), ("RadJEPA", "radjepa")):
        if (RES / "preds" / f"finetune_e1_{m}_s0.csv").exists():   # only in the tb-06-finetune Kaggle output
            todo.append((f"{n} frozen -> fine-tuned", [probe(m, seed=s) for s in S], [tuned(m, s) for s in S]))
        else:
            print(f"{n}: fine-tuned predictions not in results/preds, bootstrap skipped")
    r = pd.DataFrame([(n, len(a[0]), *paired(a, b)) for n, a, b in todo],
                     columns=["comparison", "n_images", "auroc_a", "auroc_b", "diff", "ci_lo", "ci_hi"])
    r.to_csv(RES / "final_bootstrap.csv", index=False)
    print(r.round(3).to_string())


def artifacts_by_source():
    d = load_preds()
    d = d[(d.split == "test_id") & (d.y == 0)]
    art = load_artifacts()
    d = d.merge(art, on="image_id")
    if "source" not in d:
        d["source"] = d.image_id.str.split("/").str[0]
    d["wrong"] = d.p >= 0.5
    rows = []
    for col in ["text_marker", "black_border"]:
        for (m, src, v), g in d.groupby(["model", "source", col]):
            rows.append((col, m, src, int(v), g.image_id.nunique(), g.wrong.mean()))
    r = pd.DataFrame(rows, columns=["artifact", "model", "source", "present", "n_images", "fp_rate"])
    r.to_csv(RES / "artifact_by_source.csv", index=False)
    print(r.pivot_table(index=["artifact", "source", "present"], columns="model", values="fp_rate").round(3).to_string())
    print(r.groupby(["artifact", "source", "present"]).n_images.max())


def fig_finetune():
    ft, e1, e3 = (pd.read_csv(RES / f) for f in ("finetune.csv", "exp1.csv", "exp3.csv"))
    e1 = e1[(e1.variant == "clean") & (e1.label_frac == 1) & (e1.fold == "heldout_shenzhen") & (e1.pooling == "mean")]
    e3 = e3[(e3.variant == "clean") & (e3.pooling == "mean") & (e3.p == 0.9)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, fr, st, col, t in [(axs[0], e1, "e1", "test_ood_auroc", "Unseen hospital (Shenzhen) AUROC"),
                               (axs[1], e3, "e3", "shortcut_gap", "Shortcut gap at p = 0.9 (lower is better)")]:
        for i, m in enumerate(["raddino", "radjepa"]):
            for off, d, c, l in [(-0.2, fr, C1, "Frozen probe"), (0.2, ft[ft.setting == st], C2, "Last 2 blocks tuned")]:
                v = d[d.model == m][col]
                ax.bar(i + off, v.mean(), 0.4, yerr=v.std(), capsize=2, color=c, label=l if i == 0 else None)
                ax.text(i + off, v.mean() + v.std() + 0.02, f"{v.mean():.2f}", ha="center", fontsize=7)
        ax.set_xticks([0, 1], ["RAD-DINO", "RadJEPA"]); ax.set_title(t, fontsize=9); ax.set_ylim(0, 1.05)
    axs[0].axhline(0.5, color="#999", lw=0.7, ls=":"); axs[1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "f15_finetune.png"); plt.close(fig)


def fig_nepa_cxr():
    e1, e3 = pd.read_csv(RES / "exp1.csv"), pd.read_csv(RES / "exp3.csv")
    e1 = e1[(e1.fold == "heldout_shenzhen") & (e1.pooling == "mean")]
    e3 = e3[(e3.variant == "clean") & (e3.pooling == "mean")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for off, m, c, l in [(-0.2, "nepa", C2, "NEPA (ImageNet)"), (0.2, "nepa_cxr", C3, "NEPA-CXR")]:
        for i, (v, f) in enumerate([("clean", 1.0), ("clean", 0.1), ("lungmask", 1.0)]):
            x = e1[(e1.model == m) & (e1.variant == v) & (e1.label_frac == f)].test_ood_auroc
            axs[0].bar(i + off, x.mean(), 0.4, yerr=x.std(), capsize=2, color=c, label=l if i == 0 else None)
        g = e3[e3.model == m].groupby("p").shortcut_gap.agg(["mean", "std"])
        axs[1].errorbar(g.index, g["mean"], g["std"], color=c, marker="o", ms=3, capsize=2, label=l)
    axs[0].set_xticks(range(3), ["Full image", "10% labels", "Lungs only"]); axs[0].set_ylim(0.4, 0.9)
    axs[0].axhline(0.5, color="#999", lw=0.7, ls=":"); axs[0].set_title("Unseen hospital (Shenzhen) AUROC", fontsize=9)
    axs[1].set_title("Shortcut gap", fontsize=9); axs[1].set_xlabel("p (share of TB training images with the marker)")
    axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "f16_nepa_cxr.png"); plt.close(fig)


def fig_e3():
    d = pd.read_csv(RES / "exp3.csv")
    d = d[(d.variant == "clean") & (d.pooling == "mean")]
    names = [("dinov2", "DINOv2 (its own crop)", "#1f77b4", "-"), ("dinov2_nocrop", "DINOv2, no crop", "#1f77b4", "--"),
             ("radjepa", "RadJEPA", "#98a800", "-"), ("nepa", "NEPA", "#d62728", "-"), ("nepa_cxr", "NEPA-CXR", "#d62728", "--"),
             ("resnet50", "ResNet-50", "#7f7f7f", "-"), ("ijepa", "I-JEPA", "#2ca02c", "-"), ("raddino", "RAD-DINO", "#9467bd", "-")]
    fig, ax = plt.subplots(figsize=(6.2, 3))
    for m, n, c, ls in names:
        g = d[d.model == m].groupby("p").shortcut_gap.agg(["mean", "std"])
        ax.errorbar(g.index * 100, g["mean"], g["std"], color=c, ls=ls, marker="o", ms=3, capsize=2, lw=1.4, label=n)
    ax.set_xlabel("TB training images with the marker (%)"); ax.set_ylabel("Shortcut gap (aligned - flipped)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(FIG / "f17_e3.png"); plt.close(fig)


if __name__ == "__main__":
    bootstraps()
    artifacts_by_source()
    fig_finetune()
    fig_nepa_cxr()
    fig_e3()
