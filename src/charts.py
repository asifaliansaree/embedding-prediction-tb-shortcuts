"""Interactive charts and tables for app.py. Every number is read from results/*.csv, nothing is typed in by hand."""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from common import ROOT

R = ROOT / "results"
NAMES = {"raddino": "RAD-DINO", "ijepa": "I-JEPA", "nepa": "NEPA", "dinov2": "DINOv2", "dinov2_nocrop": "DINOv2, no crop",
         "nepa_cxr": "NEPA-CXR (ours)", "radjepa": "RadJEPA", "resnet50": "ResNet-50"}
KEYS = {v: k for k, v in NAMES.items()}
# colour follows the encoder everywhere
COLOR = {"raddino": "#257de0", "ijepa": "#00b894", "nepa": "#f47230", "dinov2": "#6a4ce2", "dinov2_nocrop": "#ee7fac",
         "nepa_cxr": "#f2a600", "radjepa": "#008a17", "resnet50": "#ec4647"}
ABOUT = {"raddino": "Self-distillation, chest X-rays, ViT-B at 518 px", "ijepa": "Embedding prediction, natural images, ViT-H",
         "nepa": "Next-embedding prediction, natural images, ViT-B", "dinov2": "Self-distillation, natural images, ViT-B",
         "dinov2_nocrop": "DINOv2 shown the whole image, without its default crop",
         "nepa_cxr": "NEPA with our 30 extra epochs on 5,853 chest X-rays",
         "radjepa": "Embedding prediction, chest X-rays, ViT-B", "resnet50": "Supervised, natural images, CNN"}
MEDICAL = {"raddino", "radjepa", "nepa_cxr"}
SEEN, UNSEEN = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#5f6670", "#e6e9ed", "#b9c0c8"
FONT = "Avenir Next, Segoe UI, system-ui, sans-serif"
FOLDS = {"Shenzhen": "heldout_shenzhen", "Montgomery": "heldout_montgomery"}


@lru_cache(None)
def csv(name):
    return pd.read_csv(R / f"{name}.csv")


def style(fig, height=430, x=None, y=None, legend=True, left=10):
    fig.update_layout(height=height, autosize=True, paper_bgcolor="white", plot_bgcolor="white", showlegend=legend,
                      font=dict(family=FONT, size=14, color=INK), margin=dict(l=left, r=24, t=44 if legend else 16, b=52),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None, font=dict(size=13)),
                      hoverlabel=dict(bgcolor="#14202b", bordercolor="#14202b", font=dict(color="white", family=FONT, size=13)),
                      modebar=dict(remove=["zoom", "pan", "select", "lasso", "zoomin", "zoomout", "autoscale", "resetscale"]),
                      dragmode=False)
    ax = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED, size=13), automargin=True,
              title_font=dict(color=MUTED, size=13), fixedrange=True)
    fig.update_xaxes(title=x, **ax)
    fig.update_yaxes(title=y, **ax)
    return fig


def vref(fig, x, text):
    fig.add_vline(x=x, line=dict(color=MUTED, width=1.5, dash="6px,4px"))
    fig.add_annotation(x=x, y=1, yref="paper", yanchor="bottom", text=text, showarrow=False, font=dict(size=12, color=MUTED))


# ---------- tidy tables ----------
def e1(variant="clean", frac=1.0):
    d = csv("exp1")
    d = d[(d.pooling == "mean") & (d.variant == variant) & (d.label_frac == frac)]
    g = d.groupby(["model", "fold"])
    m = g[["test_id_auroc", "test_ood_auroc", "test_ood_sens", "test_ood_spec", "test_ood_ece"]].mean()
    m["seen_sd"], m["unseen_sd"] = g.test_id_auroc.std(), g.test_ood_auroc.std()
    return m.rename(columns={"test_id_auroc": "seen", "test_ood_auroc": "unseen"}).reset_index()


def e2():
    return csv("exp2").groupby(["model", "variant"]).site_bal_acc.mean().unstack()


def e3(variant="clean"):
    d = csv("exp3")
    d = d[(d.pooling == "mean") & (d.variant == variant)]
    return d.groupby(["model", "p"]).shortcut_gap.agg(["mean", "std"]).reset_index()


def gap(variant="clean", p=0.9):
    d = e3(variant)
    return d[d.p == p].set_index("model")["mean"]


def summary():
    a = e1()
    sh, mo = (a[a.fold == FOLDS[f]].set_index("model") for f in FOLDS)
    lung = e1("lungmask")
    s = pd.DataFrame({"seen": sh.seen, "unseen_sh": sh.unseen, "unseen_mo": mo.unseen,
                      "lungs_sh": lung[lung.fold == FOLDS["Shenzhen"]].set_index("model").unseen,
                      "gap": gap(), "site": e2()["normals_only"], "ece": sh.test_ood_ece})
    return s.join(csv("heatmap_summary").set_index("model")[["in_lung_share", "lung_area"]]).loc[list(NAMES)]


def nice(df):
    return df.rename(index=NAMES).round(3)


# ---------- overview ----------
def tradeoff():
    s, fig = summary(), go.Figure()
    for med, lab, col in ((True, "Pre-trained on chest X-rays", SEEN), (False, "Pre-trained on natural images", UNSEEN)):
        d = s[[k in MEDICAL for k in s.index]] if med else s[[k not in MEDICAL for k in s.index]]
        pos = {"dinov2_nocrop": "bottom center", "resnet50": "bottom center"}
        fig.add_trace(go.Scatter(
            x=d.gap, y=d.unseen_sh, mode="markers+text", name=lab, text=[NAMES[k] for k in d.index],
            textposition=[pos.get(k, "top center") for k in d.index], textfont=dict(color=INK, size=13), cliponaxis=False,
            marker=dict(size=15, color=col, line=dict(color="white", width=2)),
            customdata=[ABOUT[k] for k in d.index],
            hovertemplate="<b>%{text}</b><br>%{customdata}<br>AUROC at unseen Shenzhen: %{y:.3f}<br>"
                          "Shortcut gap: %{x:.3f}<extra></extra>"))
    style(fig, 470, "Reliance on the planted shortcut (gap at p = 0.9, lower is better)", "TB AUROC at unseen Shenzhen")
    fig.update_xaxes(range=[-0.06, max(0.62, s.gap.max() + 0.08)])
    fig.update_yaxes(range=[min(0.54, s.unseen_sh.min() - 0.04), 0.87])
    fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False, font=dict(color=MUTED, size=12),
                       text="↖ better on both tests")
    return fig


# ---------- experiments ----------
def fig_e1(fold, variant="clean", models=None):
    d = e1(variant)
    d = d[(d.fold == FOLDS[fold]) & d.model.isin(models or NAMES)].sort_values("unseen")
    y = d.model.map(NAMES)
    fig = go.Figure()
    for a, b, n in zip(d.unseen, d.seen, y):
        fig.add_trace(go.Scatter(x=[a, b], y=[n, n], mode="lines", line=dict(color="#d3d9df", width=5), hoverinfo="skip", showlegend=False))
    for col, sd, lab, c in (("seen", "seen_sd", "Hospitals seen in training", SEEN), ("unseen", "unseen_sd", f"{fold}, never seen", UNSEEN)):
        fig.add_trace(go.Scatter(
            x=d[col], y=y, mode="markers+text", name=lab, marker=dict(size=14, color=c, line=dict(color="white", width=2)),
            text=[f"{v:.2f}" for v in d[col]], textposition="top center", textfont=dict(size=12, color=INK), cliponaxis=False,
            error_x=dict(array=d[sd], color=c, thickness=1.5, width=0), customdata=np.c_[d[sd], d.seen - d.unseen],
            hovertemplate="<b>%{y}</b><br>" + lab + ": %{x:.3f} ± %{customdata[0]:.3f}<br>Drop: %{customdata[1]:.3f}<extra></extra>"))
    style(fig, 110 + 52 * len(d), "TB AUROC (mean of 3 seeds)")
    fig.update_xaxes(range=[0.44, 1.03])
    vref(fig, 0.5, "")
    fig.add_annotation(x=0.5, y=0, yref="paper", yanchor="bottom", xanchor="left", text=" chance 0.50", showarrow=False, font=dict(size=12, color=MUTED))
    return fig


def fig_e2(models=None):
    d = e2().loc[lambda t: t.index.isin(models or NAMES)].sort_values("normals_only")
    fig = go.Figure(go.Bar(x=d.normals_only, y=[NAMES[m] for m in d.index], orientation="h", width=0.45,
                           marker=dict(color=SEEN, cornerradius=4), text=[f"{v:.3f}" for v in d.normals_only], textposition="outside",
                           customdata=d.all_images, cliponaxis=False,
                           hovertemplate="<b>%{y}</b><br>Normal images only: %{x:.3f}<br>All images: %{customdata:.3f}<extra></extra>"))
    style(fig, 90 + 46 * len(d), "Accuracy at naming the hospital (balanced, normal images only)", legend=False)
    fig.update_xaxes(range=[0, 1.08])
    fig.update_layout(margin_t=34)
    vref(fig, 1 / 3, "chance 0.33")
    return fig


def fig_e3(models=None, inlp=False):
    d, fig = e3("inlp" if inlp else "clean"), go.Figure()
    for m in [k for k in NAMES if k in (models or NAMES)]:
        t = d[d.model == m]
        fig.add_trace(go.Scatter(x=t.p * 100, y=t["mean"], mode="lines+markers", name=NAMES[m], customdata=t["std"],
                                 line=dict(color=COLOR[m], width=2.5), marker=dict(size=9, line=dict(color="white", width=2)),
                                 hovertemplate="%{y:.3f} ± %{customdata:.3f}"))
    style(fig, 470, "TB training images that carry the marker (%)", "Shortcut gap (AUROC)")
    fig.update_layout(hovermode="x unified", hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK)))
    fig.update_xaxes(tickvals=[0, 50, 90, 100], range=[-3, 103], unifiedhovertitle=dict(text="%{x}% of TB images marked"))
    fig.update_yaxes(range=[-0.08, 1.0])
    return fig


def fig_lungs(fold, models=None):
    a, b = (e1(v).query("fold == @f", local_dict={"f": FOLDS[fold]}).set_index("model").unseen for v in ("clean", "lungmask"))
    d = pd.DataFrame({"full": a, "lungs": b}).loc[lambda t: t.index.isin(models or NAMES)].sort_values("lungs")
    fig, y = go.Figure(), [NAMES[m] for m in d.index]
    for p, q, n in zip(d.full, d.lungs, y):
        fig.add_trace(go.Scatter(x=[p, q], y=[n, n], mode="lines", line=dict(color="#d3d9df", width=5), hoverinfo="skip", showlegend=False))
    for c, lab, col in (("full", "Full image", UNSEEN), ("lungs", "Lungs only", "#00b894")):
        fig.add_trace(go.Scatter(x=d[c], y=y, mode="markers", name=lab, marker=dict(size=14, color=col, line=dict(color="white", width=2)),
                                 customdata=d.lungs - d.full,
                                 hovertemplate="<b>%{y}</b><br>" + lab + ": %{x:.3f}<br>Change with lungs only: %{customdata:+.3f}<extra></extra>"))
    style(fig, 110 + 48 * len(d), f"TB AUROC at unseen {fold}")
    fig.update_xaxes(range=[0.48, 0.92])
    return fig


def fig_inlp(what, fold, models=None):
    d, fig = csv("exp4"), go.Figure()
    col = {"Hospital accuracy": "site_bal_acc", "TB AUROC, unseen hospital": "test_ood_auroc"}[what]
    d = d[(d.fold == FOLDS[fold]) & (d.pooling == "mean")].groupby(["model", "inlp_iters"])[col].mean().reset_index()
    for m in [k for k in NAMES if k in (models or NAMES) and k in set(d.model)]:
        t = d[d.model == m]
        fig.add_trace(go.Scatter(x=t.inlp_iters, y=t[col], mode="lines", name=NAMES[m], line=dict(color=COLOR[m], width=2.5),
                                 hovertemplate="%{y:.3f}"))
    style(fig, 470, "Rounds of hospital-information removal (INLP)", what)
    fig.update_layout(hovermode="x unified", hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK)))
    fig.update_yaxes(range=[0.3, 1.02] if col == "site_bal_acc" else [0.45, 0.9])
    return fig


def finetune_table():
    f = csv("finetune")
    t = pd.DataFrame({"Unseen Shenzhen": f[f.setting == "e1"].groupby("model").test_ood_auroc.mean(),
                      "Seen hospitals": f[f.setting == "e1"].groupby("model").test_id_auroc.mean(),
                      "Shortcut gap": f[f.setting == "e3"].groupby("model").shortcut_gap.mean()})
    s = summary().loc[t.index]
    fr = pd.DataFrame({"Unseen Shenzhen": s.unseen_sh, "Seen hospitals": s.seen, "Shortcut gap": s.gap})
    return fr, t


def fig_finetune(model):
    fr, tu = finetune_table()
    x, fig = list(fr.columns), go.Figure()
    for d, lab, c in ((fr, "Frozen encoder", "#9aa5b1"), (tu, "Last 2 blocks fine-tuned", COLOR[model])):
        fig.add_trace(go.Bar(x=x, y=d.loc[model], name=lab, marker=dict(color=c, cornerradius=4), text=[f"{v:.3f}" for v in d.loc[model]],
                             textposition="outside", cliponaxis=False, hovertemplate="<b>%{x}</b><br>" + lab + ": %{y:.3f}<extra></extra>"))
    style(fig, 440, None, "AUROC, or AUROC difference for the gap")
    fig.update_layout(bargap=0.6, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.1])
    return fig


# ---------- threshold lab ----------
@lru_cache(None)
def preds(model, fold, variant="clean"):
    fs = sorted((R / "preds").glob(f"exp1_{model}_{variant}_lf1.0_{FOLDS[fold]}_s?.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs])
    return d.groupby(["image_id", "split", "y"]).p.mean().reset_index()


def study_threshold(model):
    """Threshold chosen on validation images of the seen hospitals (Shenzhen fold). None if no probe was exported."""
    f = ROOT / "probes" / f"{model}.npz"
    if not f.exists():
        return None
    p = np.load(f)
    return float(np.mean([p[f"thr{k}"] for k in range(3)]))


def confusion(model, fold, thr, unseen=True, variant="clean"):
    d = preds(model, fold, variant)
    d = d[d.split == ("test_ood" if unseen else "test_id")]
    pos, tb = d.p >= thr, d.y == 1
    return dict(tp=int((pos & tb).sum()), fn=int((~pos & tb).sum()), fp=int((pos & ~tb).sum()), tn=int((~pos & ~tb).sum()))


def fig_hist(model, fold, thr, variant="clean"):
    d, fig = preds(model, fold, variant), go.Figure()
    d, edges = d[d.split == "test_ood"], np.linspace(0, 1, 26)
    for y, lab, c in ((0, "Not TB", SEEN), (1, "TB", UNSEEN)):
        h, _ = np.histogram(d[d.y == y].p, edges)
        fig.add_trace(go.Bar(x=edges[:-1] + 0.02, y=h, name=lab, marker_color=c, width=0.036, customdata=np.c_[edges[:-1], edges[1:]],
                             hovertemplate=lab + ": %{y} images<br>P(TB) %{customdata[0]:.2f} to %{customdata[1]:.2f}<extra></extra>"))
    style(fig, 330, "Predicted P(TB)", f"{fold} images")
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_xaxes(range=[0, 1])
    vref(fig, thr, "")
    fig.add_annotation(x=thr, y=1, yref="paper", yanchor="top", xanchor="left" if thr < 0.75 else "right", showarrow=False,
                       text=f" threshold {thr:.2f} ", font=dict(size=12, color=INK), bgcolor="rgba(255,255,255,.85)")
    return fig


def fig_reliability(model, fold, variant="clean"):
    d, fig = preds(model, fold, variant), go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, width=1.5, dash="6px,4px"), name="Perfect calibration", hoverinfo="skip"))
    for sp, lab, c in (("test_id", "Seen hospitals", SEEN), ("test_ood", f"{fold}, unseen", UNSEEN)):
        t = d[d.split == sp]
        g = t.groupby(np.minimum((t.p * 10).astype(int), 9)).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        g = g[g.n >= 5]
        fig.add_trace(go.Scatter(x=g.p, y=g.y, mode="lines+markers", name=lab, line=dict(color=c, width=2.5), customdata=g.n,
                                 marker=dict(size=9, line=dict(color="white", width=2)),
                                 hovertemplate=lab + "<br>Model says %{x:.0%} TB<br>Actually TB: %{y:.0%}<br>%{customdata} images<extra></extra>"))
    style(fig, 330, "Predicted P(TB)", "Actual share with TB")
    fig.update_xaxes(range=[0, 1.02]); fig.update_yaxes(range=[-0.03, 1.03])
    return fig


# ---------- failures ----------
def artifacts():
    return list(csv("error_by_artifact").artifact.unique())


def fig_artifact(art):
    d = csv("error_by_artifact")
    d = d[(d.split == "test_id") & (d.label == "not_tb") & (d.artifact == art)].pivot(index="model", columns="present", values=["error_rate", "n"])
    d = d.loc[[m for m in NAMES if m in d.index]].sort_values(("error_rate", 1))
    fig, y = go.Figure(), [NAMES[m] for m in d.index]
    for present, lab, c in ((0, f"Without {art}", "#9aa5b1"), (1, f"With {art}", UNSEEN)):
        fig.add_trace(go.Scatter(x=d[("error_rate", present)], y=y, mode="markers", name=lab, customdata=d[("n", present)],
                                 marker=dict(size=14, color=c, line=dict(color="white", width=2)),
                                 hovertemplate="<b>%{y}</b><br>" + lab + ": %{x:.1%} called TB<br>%{customdata} image results<extra></extra>"))
    style(fig, 110 + 44 * len(d), "Non-TB X-rays wrongly called TB, seen hospitals")
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1])
    return fig
