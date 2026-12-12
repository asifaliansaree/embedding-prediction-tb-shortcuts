"""Figures for the interim report, built from results/, splits/ and annotations/.

python3 src/report_figures.py [--images DIR]

--images: folder with the 100 shared PNGs (named source__id.png) for the example panels.
Writes PNGs to figures/report/.
"""
import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "report"
ENC = ["resnet50", "dinov2", "ijepa", "nepa", "raddino", "radjepa"]
NAME = dict(resnet50="ResNet-50", dinov2="DINOv2", ijepa="I-JEPA", nepa="NEPA",
            raddino="RAD-DINO", radjepa="RadJEPA")
FOLDS = {"heldout_montgomery": "Unseen: Montgomery", "heldout_shenzhen": "Unseen: Shenzhen"}
C1, C2, C3 = "#4C72B0", "#DD8452", "#55A868"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    if fig._suptitle is not None:
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def ms(d, col):
    g = d.groupby("model")[col]
    return g.mean().reindex(ENC), g.std().reindex(ENC)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    boxes = [(0.1, "Chest X-ray\n3 hospitals\n512 px", "#eeeeee"),
             (2.05, "Frozen encoder\n(6 models)\nmean-pooled", "#dbe6f4"),
             (4.0, "Saved features\n(.npy, once\nper variant)", "#eeeeee"),
             (5.95, "Linear probe\nL2 logistic\nC, threshold\non validation", "#f8e1d0"),
             (7.9, "Metrics\nAUROC, sens/spec,\nECE, site acc.", "#dcefdc")]
    for x, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.3), 1.75, 1.4, boxstyle="round,pad=0.05", fc=c, ec="#555"))
        ax.text(x + 0.875, 2.0, t, ha="center", va="center", fontsize=8)
    for x in (1.85, 3.8, 5.75, 7.7):
        ax.annotate("", (x + 0.2, 2.0), (x, 2.0), arrowprops=dict(arrowstyle="->", color="#333"))
    ax.text(5.0, 0.75, "Probe heads: TB vs normal (E1, E3–E5)   ·   which hospital? (E2)   ·   "
            "INLP removes hospital directions before the TB probe (E4)", ha="center", fontsize=7.5)
    ax.text(5.0, 0.25, "Variants: clean · lungs-only (lung mask) · marker trap (E3) · 10% labels · "
            "NEPA last-token pooling", ha="center", fontsize=7.5, color="#444")
    save(fig, "f1_pipeline.png")


def data_counts():
    s = pd.read_csv(ROOT / "splits" / "splits.csv")
    t = s.groupby(["source", "label"]).size().unstack(fill_value=0)
    t = t.loc[[x for x in ["montgomery", "shenzhen", "tbx11k"] if x in t.index]]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(len(t))
    axs[0].bar(x - 0.2, t[0], 0.4, label="Normal", color=C1)
    axs[0].bar(x + 0.2, t[1], 0.4, label="TB", color=C2)
    axs[0].set_yscale("log"); axs[0].set_xticks(x, [s.capitalize() for s in t.index])
    axs[0].set_ylabel("Images (log scale)"); axs[0].legend(frameon=False)
    for i, (a, b) in enumerate(zip(t[0], t[1])):
        axs[0].text(i - 0.2, a, a, ha="center", va="bottom", fontsize=7)
        axs[0].text(i + 0.2, b, b, ha="center", va="bottom", fontsize=7)
    axs[0].set_title("Images per hospital and label")
    prev = t[1] / t.sum(axis=1)
    axs[1].bar(x, prev * 100, color=C3)
    axs[1].set_xticks(x, [s.capitalize() for s in t.index]); axs[1].set_ylabel("TB prevalence (%)")
    for i, v in enumerate(prev):
        axs[1].text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=7)
    axs[1].set_title("TB prevalence differs by hospital")
    save(fig, "f2_data.png")


def examples(img_dir):
    if not img_dir or not os.path.isdir(img_dir):
        print("skip examples: no --images folder"); return
    from PIL import Image
    s = pd.read_csv(ROOT / "splits" / "splits.csv").set_index("image_id")
    f = pd.read_csv(ROOT / "annotations" / "human_check" / "final_shared100.csv").set_index("image_id")
    f = f.join(s["label"], how="left")
    load = lambda i: Image.open(os.path.join(img_dir, i.replace("/", "__", 1) + ".png")).convert("L")
    # row 1: one normal and one TB image per hospital
    pick = []
    for src in ["montgomery", "shenzhen", "tbx11k"]:
        for lab in (0, 1):
            c = f[(f.source == src) & (f.label == lab)]
            if len(c):
                pick.append((c.index[0], f"{src.capitalize()} · {'TB' if lab else 'Normal'}"))
    # row 2: artifact examples from the adjudicated labels
    arts = []
    for col, t in [("text_marker", "Text marker"), ("tubes_wires", "Tubes / wires"),
                   ("black_border", "Border"), ("quality", "Quality = 1 (poor)")]:
        c = f[f[col] == 1] if col != "quality" else f[f.quality == 1]
        if len(c):
            arts.append((c.index[0], t))
    n = max(len(pick), len(arts) + 2)
    fig, axs = plt.subplots(2, n, figsize=(1.25 * n, 3.1))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (i, t) in zip(axs[0], pick):
        ax.imshow(load(i), cmap="gray"); ax.set_title(t, fontsize=7)
    for ax, (i, t) in zip(axs[1], arts):
        ax.imshow(load(i), cmap="gray"); ax.set_title(t, fontsize=7)
    # E3 trap: the same normal image without and with the planted 24 px square (at 512 px)
    i = pick[0][0]
    im = np.array(load(i).resize((512, 512)))
    st = im.copy(); st[-24 - 8:-8, 8:8 + 24] = 255
    k = len(arts)
    axs[1, k].imshow(im, cmap="gray"); axs[1, k].set_title("E3: clean", fontsize=7)
    axs[1, k + 1].imshow(st, cmap="gray"); axs[1, k + 1].set_title("E3: + marker", fontsize=7)
    axs[1, k + 1].add_patch(plt.Rectangle((2, 512 - 38), 36, 36, fill=False, ec="red", lw=1))
    fig.subplots_adjust(hspace=0.35, wspace=0.05)
    save(fig, "f3_examples.png")


def agreement():
    rows = []
    path = ROOT / "annotations" / "human_check" / "agreement.md"
    part = None
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            part = line[3:].split(" (")[0]
        elif line.startswith("| ") and not line.startswith("| column") and part:
            c = [x.strip() for x in line.strip("|").split("|")]
            rows.append(dict(part=part, column=c[0], kappa=float(c[2]), agree=float(c[3])))
    d = pd.DataFrame(rows)
    cols = ["text_marker", "tubes_wires", "black_border", "quality", "rotated"]
    parts = d.part.unique()
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    x = np.arange(len(cols)); w = 0.26
    for j, (p, c) in enumerate(zip(parts, [C1, C2, C3])):
        v = d[d.part == p].set_index("column").reindex(cols)
        b = ax.bar(x + (j - 1) * w, v.kappa, w, label=p, color=c)
        for r, (k, a) in zip(b, zip(v.kappa, v.agree)):
            ax.text(r.get_x() + w / 2, max(k, 0) + 0.02, f"{a:.0%}", ha="center", fontsize=6)
    for y, t in [(0.4, "moderate"), (0.6, "substantial"), (0.8, "almost perfect")]:
        ax.axhline(y, color="#bbb", lw=0.6, ls="--"); ax.text(4.55, y, t, fontsize=6, va="bottom", color="#777")
    ax.set_xticks(x, ["Text marker", "Tubes / wires", "Black border", "Quality (1–3)", "Rotated"])
    ax.set_ylabel("Cohen's κ"); ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.set_title("Artifact labels on the 100 shared images (bar = κ, number = raw agreement)", pad=22)
    save(fig, "f4_agreement.png")


def baseline():
    id_, ood = [0.997, 0.995, 0.990], [0.647, 0.610, 0.691]  # from the tb-02 baseline run (report §4)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    x = np.arange(3)
    ax.bar(x - 0.2, id_, 0.4, label="Seen hospitals", color=C1)
    ax.bar(x + 0.2, ood, 0.4, label="Unseen (Shenzhen)", color=C2)
    ax.axhline(0.5, color="#999", lw=0.7, ls=":")
    ax.set_xticks(x, [f"seed {i}" for i in x]); ax.set_ylim(0.4, 1.05); ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("End-to-end ResNet-50 baseline", fontsize=9)
    save(fig, "f5_baseline.png")


def e1():
    d = pd.read_csv(RES / "exp1.csv")
    d = d[(d.variant == "clean") & (d.label_frac == 1.0) & (d.pooling == "mean")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    x = np.arange(len(ENC))
    for ax, (fold, t) in zip(axs, FOLDS.items()):
        f = d[d.fold == fold]
        for col, off, c, lab in [("test_id_auroc", -0.2, C1, "Seen hospitals"),
                                 ("test_ood_auroc", 0.2, C2, "Unseen hospital")]:
            m, s = ms(f, col)
            ax.bar(x + off, m, 0.4, yerr=s, capsize=2, color=c, label=lab)
            if col == "test_ood_auroc":
                for i, v in enumerate(m):
                    ax.text(i + off, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
        ax.axhline(0.5, color="#999", lw=0.7, ls=":")
        ax.set_xticks(x, [NAME[e] for e in ENC], rotation=30, ha="right"); ax.set_title(t)
        ax.set_ylim(0.4, 1.05)
    axs[0].set_ylabel("TB AUROC (mean ± SD, 3 seeds)"); axs[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(1.05, 1.13), ncol=2)
    fig.suptitle("E1: every encoder drops sharply at an unseen hospital", fontsize=9)
    save(fig, "f6_e1.png")


def lungmask():
    d = pd.read_csv(RES / "exp1.csv")
    d = d[(d.label_frac == 1.0) & (d.pooling == "mean")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    x = np.arange(len(ENC))
    for ax, (fold, t) in zip(axs, FOLDS.items()):
        for var, off, c, lab in [("clean", -0.2, C1, "Full image"), ("lungmask", 0.2, C3, "Lungs only")]:
            m, s = ms(d[(d.fold == fold) & (d.variant == var)], "test_ood_auroc")
            ax.bar(x + off, m, 0.4, yerr=s, capsize=2, color=c, label=lab)
        ax.axhline(0.5, color="#999", lw=0.7, ls=":")
        ax.set_xticks(x, [NAME[e] for e in ENC], rotation=30, ha="right"); ax.set_title(t)
        ax.set_ylim(0.4, 1.0)
    axs[0].set_ylabel("Unseen-hospital AUROC"); axs[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(1.05, 1.13), ncol=2)
    fig.suptitle("E5: masking everything outside the lungs helps at an unseen hospital", fontsize=9)
    save(fig, "f7_lungmask.png")


def inlp():
    d = pd.read_csv(RES / "exp4.csv")
    g = d.groupby(["model", "fold", "inlp_iters"])[["site_bal_acc", "test_ood_auroc"]].mean().reset_index()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    cmap = dict(zip(ENC, plt.cm.tab10.colors))
    for e in ENC:
        a = g[(g.model == e)].groupby("inlp_iters").site_bal_acc.mean()
        axs[0].plot(a.index, a.values, color=cmap[e], label=NAME[e], lw=1.2)
        for ax, (fold, t) in zip(axs[1:], FOLDS.items()):
            b = g[(g.model == e) & (g.fold == fold)].set_index("inlp_iters").test_ood_auroc
            ax.plot(b.index, b.values, color=cmap[e], lw=1.2); ax.set_title(t, fontsize=8)
    axs[0].axhline(1 / 3, color="#999", ls=":", lw=0.7); axs[0].text(0, 0.35, "chance", fontsize=6)
    axs[0].set_title("Hospital accuracy", fontsize=8); axs[0].set_ylim(0.3, 1.02)
    axs[0].set_ylabel("Balanced accuracy"); axs[1].set_ylabel("TB AUROC (unseen)")
    for ax in axs:
        ax.set_xlabel("INLP iterations")
    axs[0].legend(frameon=False, fontsize=6)
    fig.suptitle("E4: INLP barely removes the hospital, and unseen-hospital AUROC hardly moves", fontsize=9)
    fig.tight_layout()
    save(fig, "f8_inlp.png")


def e3_inlp():
    d = pd.read_csv(RES / "exp3.csv")
    d = d[(d.pooling == "mean") & (d.p == 0.9)]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    x = np.arange(len(ENC))
    for var, off, c, lab in [("clean", -0.2, C1, "Probe on raw features"), ("inlp", 0.2, C2, "After INLP")]:
        m, s = ms(d[d.variant == var], "shortcut_gap")
        ax.bar(x + off, m, 0.4, yerr=s, capsize=2, color=c, label=lab)
    ax.set_xticks(x, [NAME[e] for e in ENC], rotation=30, ha="right")
    ax.set_ylabel("Shortcut gap at p = 0.9"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("E3 + E4: INLP makes the marker gap larger", fontsize=9)
    save(fig, "f9_e3_inlp.png")


def labels10():
    d = pd.read_csv(RES / "exp1.csv")
    d = d[(d.variant == "clean") & (d.pooling == "mean")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    x = np.arange(len(ENC))
    for ax, (col, t) in zip(axs, [("test_id_auroc", "Seen hospitals"), ("test_ood_auroc", "Unseen hospital")]):
        for lf, off, c, lab in [(1.0, -0.2, C1, "100% labels"), (0.1, 0.2, C2, "10% labels")]:
            m, s = ms(d[d.label_frac == lf], col)
            ax.bar(x + off, m, 0.4, yerr=s, capsize=2, color=c, label=lab)
        ax.set_xticks(x, [NAME[e] for e in ENC], rotation=30, ha="right"); ax.set_title(t + " (both folds)")
        ax.set_ylim(0.4, 1.05); ax.axhline(0.5, color="#999", lw=0.7, ls=":")
    axs[0].set_ylabel("TB AUROC"); axs[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(1.05, 1.13), ncol=2)
    fig.suptitle("E5: 10% of the labels costs a little in-distribution, little change out of distribution",
                 fontsize=9)
    save(fig, "f10_labels.png")


def nepa_pool():
    d1 = pd.read_csv(RES / "exp1.csv"); d3 = pd.read_csv(RES / "exp3.csv")
    d1 = d1[(d1.model == "nepa") & (d1.variant == "clean") & (d1.label_frac == 1.0)]
    d3 = d3[(d3.model == "nepa") & (d3.variant == "clean")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    x = np.arange(2)
    for pool, off, c in [("mean", -0.2, C1), ("last", 0.2, C2)]:
        g = d1[d1.pooling == pool].groupby("fold").test_ood_auroc
        axs[0].bar(x + off, g.mean().reindex(FOLDS), 0.4, yerr=g.std().reindex(FOLDS), capsize=2,
                   color=c, label=f"{pool} pooling")
        h = d3[d3.pooling == pool].groupby("p").shortcut_gap
        axs[1].errorbar(h.mean().index, h.mean().values, h.std().values, color=c, marker="o", ms=3,
                        capsize=2, label=f"{pool} pooling")
    axs[0].set_xticks(x, list(FOLDS.values())); axs[0].axhline(0.5, color="#999", lw=0.7, ls=":")
    axs[0].set_ylabel("Unseen-hospital AUROC"); axs[0].set_ylim(0.3, 0.8); axs[0].legend(frameon=False, fontsize=7)
    axs[1].set_xlabel("Fraction p of TB images with the marker"); axs[1].set_ylabel("Shortcut gap")
    axs[1].axhline(0, color="#999", lw=0.7); axs[1].legend(frameon=False, fontsize=7)
    fig.suptitle("E5: NEPA last-token pooling transfers worse and grabs the marker more", fontsize=9)
    fig.tight_layout()
    save(fig, "f11_nepa_pooling.png")


def hypotheses():
    d3 = pd.read_csv(RES / "exp3.csv"); d3 = d3[(d3.variant == "clean") & (d3.pooling == "mean") & (d3.p == 0.9)]
    d2 = pd.read_csv(RES / "exp2.csv"); d2 = d2[d2.variant == "normals_only"]
    d1 = pd.read_csv(RES / "exp1.csv")
    d1 = d1[(d1.variant == "clean") & (d1.label_frac == 1.0) & (d1.pooling == "mean")]
    trio = ["dinov2", "ijepa", "nepa"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, (d, col, t) in zip(axs, [(d3, "shortcut_gap", "H1: E3 gap at p = 0.9"),
                                      (d2, "site_bal_acc", "H2: hospital acc. (normals)"),
                                      (d1, "test_id_auroc", "H3: seen-hospital TB AUROC")]):
        g = d[d.model.isin(trio)].groupby("model")[col]
        m, s = g.mean().reindex(trio), g.std().reindex(trio)
        ax.bar(range(3), m, yerr=s, capsize=3, color=[C1, C3, C2])
        for i, v in enumerate(m):
            ax.text(i, v + s.iloc[i], f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3), [NAME[e] for e in trio]); ax.set_title(t, fontsize=8)
        lo = 0 if col == "shortcut_gap" else 0.9
        ax.set_ylim(lo, max(m + s) * 1.12 if lo == 0 else 1.01)
    fig.suptitle("NEPA vs its fair comparisons (all pretrained on natural images)", fontsize=9)
    fig.tight_layout()
    save(fig, "f12_hypotheses.png")


def reliability_grid():
    fig, axs = plt.subplots(2, 6, figsize=(9, 3.6))
    for j, e in enumerate(ENC):
        for i, fold in enumerate(FOLDS):
            p = ROOT / "figures" / f"reliability_exp1_{e}_clean_lf1.0_{fold}.png"
            ax = axs[i, j]; ax.axis("off")
            if p.exists():
                ax.imshow(plt.imread(p))
            if i == 0:
                ax.set_title(NAME[e], fontsize=8)
        axs[0, 0].text(-0.15, 0.5, "Unseen:\nMontgomery", transform=axs[0, 0].transAxes, ha="right",
                       va="center", fontsize=7)
        axs[1, 0].text(-0.15, 0.5, "Unseen:\nShenzhen", transform=axs[1, 0].transAxes, ha="right",
                       va="center", fontsize=7)
    fig.suptitle("Calibration at the unseen hospital (reliability diagrams, E1 clean probes)", fontsize=9)
    save(fig, "f13_reliability.png")


def timeline():
    tasks = [("E5 frozen vs partly fine-tuned", 13, 18), ("E3/E4/E5 follow-ups + example images", 13, 17),
             ("Stretch S1 go/no-go (16 Dec), NEPA-CXR", 16, 21), ("Failure analysis: errors by artifact,\n"
             "Grad-CAM / attention, calibration", 17, 22), ("Gradio prototype on unseen-hospital images", 20, 24),
             ("Final report, figures, code clean-up", 22, 28)]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for i, (t, a, b) in enumerate(tasks[::-1]):
        ax.barh(i, b - a, left=a, color=C1 if "S1" not in t else C2, height=0.55)
        ax.text(a - 0.2, i, t, ha="right", va="center", fontsize=7)
    for dday, lab in [(14, "Interim\n14 Dec"), (28, "Final\n28 Dec")]:
        ax.axvline(dday, color="#c00", lw=0.8, ls="--"); ax.text(dday, len(tasks) - 0.3, lab, fontsize=7,
                                                               ha="center", color="#c00")
    ax.set_yticks([]); ax.set_xlim(12, 29); ax.set_xticks(range(13, 29, 2), [f"{d} Dec" for d in range(13, 29, 2)])
    ax.spines["left"].set_visible(False)
    ax.set_title("Plan from interim to final (orange = stretch goal)", fontsize=9, pad=14)
    save(fig, "f14_timeline.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.expanduser("~/Downloads/shared100_images"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (pipeline, data_counts, agreement, baseline, e1, lungmask, inlp, e3_inlp, labels10,
              nepa_pool, hypotheses, reliability_grid, timeline):
        f()
    examples(a.images)
