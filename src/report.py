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


def e1_table(out):
    tabs = []
    for f, name in [(RES / "exp1.csv", "linear probe"), (RES / "baseline_resnet50.csv", "fine-tuned")]:
        if f.exists():
            d = pd.read_csv(f)
            if "variant" not in d:
                d["variant"] = name
            if "label_frac" not in d:
                d["label_frac"] = 1.0
            tabs.append(d)
    if not tabs:
        return
    d = pd.concat(tabs)
    g = d.groupby(["model", "variant", "label_frac", "fold"])
    t = pd.DataFrame({c: pm(g, c) for c in ["test_id_auroc", "test_ood_auroc", "drop_auroc",
                                            "test_ood_sens", "test_ood_spec", "test_ood_ece"] if c in d})
    t["seeds"] = g.size()
    out.append("## E1: TB detection (same hospital vs unseen hospital)\n\n" + md(t))


def e2_table(out):
    f = RES / "exp2.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    g = d.groupby(["model", "variant"])
    t = pd.DataFrame({"site balanced acc": pm(g, "site_bal_acc"), "chance": g["chance"].first().round(3)})
    out.append("## E2: hospital detector\n\n" + md(t))
    s = d[d.variant == "normals_only"].groupby("model").site_bal_acc.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(s.index, s["mean"], yerr=s["std"], capsize=4, color="#4C72B0")
    ax.axhline(d["chance"].iloc[0], ls="--", c="grey", label="chance")
    ax.set_ylabel("site balanced accuracy"); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
    ax.set_title("E2: how well features identify the hospital (normals only)")
    fig.tight_layout(); fig.savefig(FIG / "e2_site_accuracy.png", dpi=200); plt.close(fig)


def e3_plot(out):
    f = RES / "exp3.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for (m, v), g in d.groupby(["model", "variant"]):
        s = g.groupby("p").shortcut_gap.agg(["mean", "std"])
        ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o", capsize=3, label=f"{m} ({v})")
    ax.set_xlabel("marker on p% of TB training images"); ax.set_ylabel("AUROC aligned − flipped")
    ax.set_title("E3: shortcut sensitivity"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "e3_shortcut_gap.png", dpi=200); plt.close(fig)
    g = d.groupby(["model", "variant", "p"])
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


def main():
    out = []
    e1_table(out); e2_table(out); e3_plot(out); reliability_plots()
    (RES / "tables.md").write_text("\n\n".join(out) + "\n")
    print("\n\n".join(out))
    print("figures in", FIG)


if __name__ == "__main__":
    main()
