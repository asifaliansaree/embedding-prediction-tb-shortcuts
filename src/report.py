"""Tables and figures for the reports, regenerated from results/ only (synopsis: "one script").
Run:  python src/report.py
Writes figures/*.png and results/tables.md. Skips anything whose results don't exist yet.
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, work_dir
from metrics import reliability, ece

# Fixed colour per encoder so every figure matches; NEPA gets its own strong colour (synopsis).
COLOURS = {"resnet50": "#7f7f7f", "dinov2": "#1f77b4", "dinov2_nocrop": "#6baed6", "raddino": "#9ecae1", "ijepa": "#2ca02c",
           "radjepa": "#a1d99b", "nepa": "#d62728", "nepa_cxr": "#8c0000", "resnet50_finetuned": "#3f3f3f"}
ORDER = list(COLOURS)

RES = work_dir() / "results"
FIG = work_dir() / "figures"
FIG.mkdir(exist_ok=True)


def pm(g, col):
    """'mean ± std' per group."""
    a = g[col].agg(["mean", "std"])
    return a["mean"].map("{:.3f}".format) + " ± " + a["std"].fillna(0).map("{:.3f}".format)


def md(df):
    cols = [str(c) for c in df.reset_index().columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.reset_index().values]
    return "\n".join(rows)


def read(f):
    d = pd.read_csv(f)
    if "pooling" not in d:
        d["pooling"] = "mean"
    return d


def e1_table(out):
    tabs = []
    for f, name in [(RES / "exp1.csv", "linear probe"), (RES / "baseline_resnet50.csv", "fine-tuned")]:
        if f.exists():
            d = read(f)
            if "variant" not in d:
                d["variant"] = name
            if "label_frac" not in d:
                d["label_frac"] = 1.0
            tabs.append(d)
    if not tabs:
        return
    d = pd.concat(tabs)
    g = d.groupby(["model", "pooling", "variant", "label_frac", "fold"])
    t = pd.DataFrame({c: pm(g, c) for c in ["test_id_auroc", "test_ood_auroc", "drop_auroc",
                                            "test_ood_sens", "test_ood_spec", "test_ood_ece"] if c in d})
    t["seeds"] = g.size()
    out.append("## E1: TB detection (same hospital vs unseen hospital)\n\n" + md(t))


def e2_table(out):
    f = RES / "exp2.csv"
    if not f.exists():
        return
    d = read(f)
    g = d.groupby(["model", "pooling", "variant"])
    t = pd.DataFrame({"site balanced acc": pm(g, "site_bal_acc"), "chance": g["chance"].first().round(3)})
    out.append("## E2: hospital detector\n\n" + md(t))
    s = d[(d.variant == "normals_only") & (d.pooling == "mean")].groupby("model").site_bal_acc.agg(["mean", "std"])
    s = s.reindex([m for m in ORDER if m in s.index])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(s.index, s["mean"], yerr=s["std"], capsize=4, color=[COLOURS.get(m, "#4C72B0") for m in s.index])
    ax.axhline(d["chance"].iloc[0], ls="--", c="grey", label="chance")
    ax.set_ylabel("site balanced accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    ax.set_title("E2: hospital identified from features\n(normal images only)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "e2_site_accuracy.png", dpi=200); plt.close(fig)


def e3_plot(out):
    f = RES / "exp3.csv"
    if not f.exists():
        return
    d = read(f)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for (m, pool, v), g in sorted(d.groupby(["model", "pooling", "variant"]),
                                  key=lambda kv: ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99):
        s = g.groupby("p").shortcut_gap.agg(["mean", "std"])
        dashed = pool != "mean" or v != "clean"
        label = m + ("" if pool == "mean" else f" [{pool}]") + ("" if v == "clean" else f" ({v})")
        ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o", capsize=3, label=label,
                    color=COLOURS.get(m), ls="--" if dashed else "-", lw=2.5 if m.startswith("nepa") else 1.5)
    ax.set_xlabel("marker on p% of TB training images"); ax.set_ylabel("AUROC aligned − flipped")
    ax.set_title("E3: shortcut sensitivity"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "e3_shortcut_gap.png", dpi=200); plt.close(fig)
    g = d.groupby(["model", "pooling", "variant", "p"])
    out.append("## E3: shortcut trap\n\n" + md(pd.DataFrame({c: pm(g, c) for c in
               ["auroc_aligned", "auroc_flipped", "shortcut_gap", "auroc_clean"]})))


def reliability_plots():
    """One reliability diagram per (model, fold): seen vs unseen hospital, seed 0, full labels."""
    files = sorted(glob.glob(str(RES / "preds" / "*_s0.csv")))
    files = [f for f in files if "_clean_lf1.0_" in f or "baseline_resnet50" in f]
    for f in files:
        p = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
        for split, c in [("test_id", "#4C72B0"), ("test_ood", "#DD8452")]:
            q = p[p.split == split]
            if len(q) == 0:
                continue
            pts = reliability(q.y.values, q.p.values)
            ax.plot([a for a, _, _ in pts], [b for _, b, _ in pts], "o-", c=c,
                    label=f"{'seen' if split == 'test_id' else 'unseen'} hospital (ECE {ece(q.y, q.p):.3f})")
        name = f.split("/")[-1].replace("_s0.csv", "")
        ax.set_xlabel("predicted P(TB)"); ax.set_ylabel("observed TB rate"); ax.set_title(name, fontsize=8)
        ax.legend(frameon=False, fontsize=7); fig.tight_layout()
        fig.savefig(FIG / f"reliability_{name}.png", dpi=200); plt.close(fig)


def _mean(f, query, col):
    if not f.exists():
        return {}
    d = read(f).query(query)
    return d.groupby("model")[col].agg(["mean", "std"]).to_dict("index")


def _fmt(v):
    return "n/a" if v is None else f"{v['mean']:.3f} ± {v['std']:.3f}"


def hypotheses(out):
    """NEPA hypotheses H1–H3 (synopsis). NEPA is compared only with DINOv2 and I-JEPA:
    the encoders that, like NEPA, saw only natural images."""
    lines = ["## NEPA hypotheses (NEPA vs natural-image encoders only)", "",
             "3 seeds per number; with this few, read differences smaller than the std as 'no clear difference'.", ""]
    e3 = _mean(RES / "exp3.csv", "pooling == 'mean' and variant == 'clean' and p == 0.9", "shortcut_gap")
    n, j, dn = e3.get("nepa"), e3.get("ijepa"), e3.get("dinov2")
    if n and j and dn:
        closer = "I-JEPA" if abs(n["mean"] - j["mean"]) < abs(n["mean"] - dn["mean"]) else "DINOv2"
        lines.append(f"- **H1** (E3 gap at p = 90%): NEPA {_fmt(n)}, I-JEPA {_fmt(j)}, DINOv2 {_fmt(dn)} → "
                     f"NEPA is closer to {closer}: H1 {'supported' if closer == 'I-JEPA' else 'not supported'}.")
    else:
        lines.append("- **H1**: needs E3 results for nepa, ijepa and dinov2.")
    e2 = _mean(RES / "exp2.csv", "pooling == 'mean' and variant == 'normals_only'", "site_bal_acc")
    n, dn = e2.get("nepa"), e2.get("dinov2")
    if n and dn:
        lines.append(f"- **H2** (E2 site accuracy, normals only): NEPA {_fmt(n)} vs DINOv2 {_fmt(dn)} → "
                     f"H2 {'supported' if n['mean'] < dn['mean'] else 'not supported'}.")
    else:
        lines.append("- **H2**: needs E2 results for nepa and dinov2.")
    e1 = _mean(RES / "exp1.csv", "pooling == 'mean' and variant == 'clean' and label_frac == 1.0", "test_id_auroc")
    n, dn = e1.get("nepa"), e1.get("dinov2")
    if n and dn:
        lines.append(f"- **H3** (E1 same-hospital AUROC, frozen probe, both folds): NEPA {_fmt(n)} vs DINOv2 {_fmt(dn)} → "
                     f"NEPA {'trails' if n['mean'] < dn['mean'] else 'does not trail'} DINOv2.")
        if n["mean"] < 0.6:
            lines.append("  - NEPA same-hospital AUROC is near chance: run the sanity checks, check preprocessing "
                         "and attention mode, try --pooling last before calling it a result.")
    else:
        lines.append("- **H3**: needs E1 results for nepa and dinov2.")
    out.append("\n".join(lines))


def long_format():
    """Synopsis results format, one row per (run, condition):
    experiment, encoder, pooling, fold, seed, p, condition, auroc, auprc, sens, spec, ece (+ site_bal_acc for E2).
    Writes results/e1_e2.csv (E1 + E2) and results/all_runs_long.csv (everything)."""
    rows = []
    if (RES / "exp1.csv").exists():
        for r in read(RES / "exp1.csv").to_dict("records"):
            for c in ("test_id", "test_ood"):
                rows.append(dict(experiment="E1", encoder=r["model"], pooling=r["pooling"], fold=r["fold"],
                                 seed=r["seed"], p=None, condition=f"{c}|{r['variant']}|lf{r['label_frac']}",
                                 **{m: r.get(f"{c}_{m}") for m in ("auroc", "auprc", "sens", "spec", "ece")}))
    if (RES / "baseline_resnet50.csv").exists():
        for r in read(RES / "baseline_resnet50.csv").to_dict("records"):
            for c in ("test_id", "test_ood"):
                rows.append(dict(experiment="E1", encoder="resnet50_finetuned", pooling="avgpool", fold=r["fold"],
                                 seed=r["seed"], p=None, condition=f"{c}|finetuned",
                                 **{m: r.get(f"{c}_{m}") for m in ("auroc", "auprc", "sens", "spec", "ece")}))
    if (RES / "exp2.csv").exists():
        for r in read(RES / "exp2.csv").to_dict("records"):
            rows.append(dict(experiment="E2", encoder=r["model"], pooling=r["pooling"], fold="indist",
                             seed=r["seed"], p=None, condition=r["variant"], site_bal_acc=r["site_bal_acc"]))
    e12 = pd.DataFrame(rows)
    if (RES / "exp3.csv").exists():
        for r in read(RES / "exp3.csv").to_dict("records"):
            for c in ("aligned", "flipped", "clean"):
                rows.append(dict(experiment="E3", encoder=r["model"], pooling=r["pooling"], fold="indist",
                                 seed=r["seed"], p=r["p"], condition=f"{c}|{r['variant']}", auroc=r[f"auroc_{c}"]))
    if rows:
        e12.to_csv(RES / "e1_e2.csv", index=False)
        pd.DataFrame(rows).to_csv(RES / "all_runs_long.csv", index=False)


def main():
    out = []
    e1_table(out); e2_table(out); e3_plot(out); hypotheses(out); reliability_plots(); long_format()
    (RES / "tables.md").write_text("\n\n".join(out) + "\n")
    print("\n\n".join(out))
    print("figures in", FIG)

if __name__ == "__main__":
    main()
