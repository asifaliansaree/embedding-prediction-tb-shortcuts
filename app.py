"""Interactive demo and results explorer. RESEARCH PROTOTYPE, NOT FOR CLINICAL USE.

    pip install -r requirements.txt
    python app.py                 # then open http://127.0.0.1:7860

Live test: frozen encoder + linear probe (probes/<model>.npz, trained WITHOUT Shenzhen images, so Shenzhen X-rays are
an unseen hospital). All other tabs read results/*.csv through src/charts.py.
Optional: put original X-rays (PNG/JPG) in examples/ to get one-click samples. Files named like the NLM sets
(CHNCXR_0001_0.png: last digit 0 = not TB, 1 = TB) also show the true label.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

_CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"


def _downloaded(model):
    """True if the encoder's weights are already on this computer."""
    spec = _CFG["models"][model]
    if spec["id"] is None:
        return True
    repo = spec["id"] if "/" in spec["id"] else f"timm/{spec['id']}"
    d = _HUB / f"models--{repo.replace('/', '--')}"
    return d.is_dir() and any((d / "snapshots").glob("*/*")) and not any((d / "blobs").glob("*.incomplete"))


MODELS = [m for m in ("raddino", "ijepa", "nepa", "nepa_cxr", "dinov2", "radjepa", "resnet50") if (ROOT / "probes" / f"{m}.npz").exists()]
if MODELS and all(_downloaded(m) for m in MODELS):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")      # everything is here: no internet needed during a presentation

import gradio as gr  # noqa: E402

import charts as C  # noqa: E402
from markers import add_marker  # noqa: E402
from predict import Predictor, overlay  # noqa: E402


def has_cxr_weights():
    """NEPA-CXR is our own model: its weights exist only where tb-05-nepa-cxr's output was downloaded."""
    from nepa_utils import find_cxr_checkpoint
    try:
        return bool(find_cxr_checkpoint(_CFG))
    except (Exception, SystemExit):
        return False


if "nepa_cxr" in MODELS and not has_cxr_weights():
    MODELS.remove("nepa_cxr")
LIVE = [(C.NAMES[m], m) for m in MODELS]
ALL = [(v, k) for k, v in C.NAMES.items()]
DEFAULT4 = ["raddino", "ijepa", "nepa", "dinov2"]
FIRST_USE = {"ijepa": "2.5 GB", "radjepa": "1.6 GB", "resnet50": "0.1 GB"}
PROVISIONAL = set()            # encoders whose results are not final; the app shows a yellow note for them
_cache = {}


def get(model):
    if model not in _cache:
        if not _downloaded(model):
            gr.Info(f"First use of {C.NAMES[model]}: downloading about {FIRST_USE.get(model, '0.35 GB')}. Keep the app running.")
        try:
            _cache[model] = Predictor(model)
        except (Exception, SystemExit) as e:
            raise gr.Error(f"Could not load {C.NAMES[model]}: {type(e).__name__}: {str(e)[:300]}")
    return _cache[model]


# ------------------------------------------------------------------ small HTML pieces
def note(text, kind=""):
    return f"<div class='note {kind}'>{text}</div>"


def provisional(models):
    hit = [C.NAMES[m] for m in models if m in PROVISIONAL]
    return note(f"{', '.join(hit)}: provisional numbers.", "warn") if hit else ""


def scale(rows, thr=None):
    """Horizontal probability tracks from 0 to 1. rows: (label, value, low, high, colour)."""
    out = ""
    for label, v, lo, hi, col in rows:
        band = f"<i class='band' style='left:{lo:.1%};width:{max(hi - lo, .004):.1%}'></i>" if lo is not None else ""
        t = f"<i class='thr' style='left:{thr:.1%}'></i>" if thr is not None else ""
        out += (f"<div class='track-row'><span>{label}</span><div class='track'><i class='fill' style='width:{v:.1%};background:{col}'></i>"
                f"{band}{t}</div><b>{v:.2f}</b></div>")
    return out


# ------------------------------------------------------------------ live test
def samples():
    fs = sorted(p for p in (ROOT / "examples").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if (ROOT / "examples").is_dir() else []
    return [str(p) for p in fs]


def truth_of(path):
    m = re.search(r"(CHNCXR|MCUCXR)_\d+_([01])", Path(path).name)
    return None if not m else {"hospital": "Shenzhen" if m[1] == "CHNCXR" else "Montgomery", "tb": m[2] == "1"}


def sample_caption(p):
    t = truth_of(p)
    return Path(p).stem if t is None else f"{t['hospital']}, {'TB' if t['tb'] else 'not TB'}"


def pick_sample(evt: gr.SelectData):
    p = samples()[evt.index]
    return p, truth_of(p)          # the file itself: re-saving it as WebP (Gradio's default) moves DINOv2 from 0.44 to 0.04


EMPTY = "<div class='empty'><b>No X-ray analysed yet</b><span>Add a chest X-ray on the left, choose an encoder and press Analyse.</span></div>"


def analyse(img, model, strength, truth):
    if img is None:
        raise gr.Error("Add a chest X-ray first.")
    r = get(model).predict(img)
    tb = r["tb_suspected"]
    check = ""
    if truth:
        ok = truth["tb"] == tb
        check = (f"<p class='truth'><b>{'Correct' if ok else 'Wrong'}.</b> The true label is {'TB' if truth['tb'] else 'not TB'} "
                 f"({truth['hospital']}).</p>")
    html = (f"<div class='verdict {'pos' if tb else 'neg'}'><div class='v-head'><span>{C.NAMES[model]}</span>"
            f"<h3>{'TB suspected' if tb else 'No TB suspected'}</h3></div><div class='v-num'>{r['p']:.0%}<small>P(TB)</small></div></div>"
            + scale([("Average of 3 probes", r["p"], r["p_low"], r["p_high"], "#f47230" if tb else "#257de0")], r["threshold"])
            + f"<p class='fine'>Dashed line: decision threshold {r['threshold']:.2f}, chosen at the training hospitals. Dark band: range over the "
              f"3 probes ({r['p_low']:.2f} to {r['p_high']:.2f}). Neither is reliable at a new hospital.</p>" + check + provisional([model]))
    state = dict(image=r["image"], heatmap=r["heatmap"], model=model)
    return html, evidence(state, strength), state, evidence_note(state)


def evidence(state, strength):
    if not state:
        return None
    base = overlay(state["image"], None, 640)
    return base, overlay(state["image"], state["heatmap"], 640, strength)


def evidence_note(state):
    if state["heatmap"] is None:
        return note("ResNet-50 has no patch tokens, so there is no evidence map for it.")
    return ("<p class='fine'>Drag the handle: original on the left, evidence on the right. <span class='key red'></span>towards TB "
            "<span class='key blue'></span>against TB. The probe is linear, so these patch contributions are exact.</p>")


def marker_settings(kind, size, pos, bright):
    return dict(kind=kind.lower(), size_frac=size / 100, position=pos.lower().replace(" ", "_"), intensity=int(bright))


def preview(img, *m):
    if img is None:
        return None
    s = _CFG["image_size"]
    return add_marker(img.convert("L").resize((s, s)), {**_CFG["marker"], **marker_settings(*m)})


def shortcut(img, model, *m):
    if img is None:
        raise gr.Error("Add a chest X-ray first.")
    s = get(model).shortcut_test(img, marker_settings(*m))
    d0, d1 = (round(s[f"{k}_after"] - s[f"{k}_before"], 2) + 0.0 for k in ("main", "trap"))
    say = ("The marker moved the shortcut-trained probe a lot: it learned the square, not only the disease." if d1 > 0.2 else
           "The marker pushed the shortcut-trained probe down on this image." if d1 < -0.2 else
           "The marker barely moved the shortcut-trained probe on this image.")
    grey, col = "#9aa5b1", "#f47230"
    html = (f"<h4>Normal probe <em>{d0:+.2f}</em></h4>" + scale([("Before", s["main_before"], None, None, grey), ("With marker", s["main_after"], None, None, col)])
            + f"<h4>Probe trained where the marker meant TB <em>{d1:+.2f}</em></h4>"
            + scale([("Before", s["trap_before"], None, None, grey), ("With marker", s["trap_after"], None, None, col)])
            + f"<p class='say'>{say}</p><p class='fine'>Training used a 4.7% white square, bottom left. One image is an illustration; "
              f"the average effect is under Experiments.</p>" + provisional([model]))
    return html, s["marked"]


def compare(img, models, truth):
    if img is None:
        raise gr.Error("Add a chest X-ray first.")
    if not models:
        raise gr.Error("Choose at least one encoder.")
    done = []
    order = [m for m in MODELS if m in models]
    for i, m in enumerate(order):
        yield votes(done, truth, f"Running {C.NAMES[m]} ({i + 1} of {len(order)})")
        done.append((m, get(m).predict(img)))
    yield votes(done, truth)


def votes(done, truth, busy=""):
    n = sum(r["tb_suspected"] for _, r in done)
    head = f"<h4>{busy or f'{n} of {len(done)} encoders suspect TB'}</h4>"
    if truth and not busy:
        wrong = sum(r["tb_suspected"] != truth["tb"] for _, r in done)
        head += f"<p class='truth'>True label: {'TB' if truth['tb'] else 'not TB'} ({truth['hospital']}). {wrong} of {len(done)} are wrong.</p>"
    rows = "".join(f"<tr><td>{C.NAMES[m]}</td><td class='w'>{scale([('', r['p'], r['p_low'], r['p_high'], C.COLOR[m])], r['threshold'])}</td>"
                   f"<td>{r['threshold']:.2f}</td><td><span class='tag {'pos' if r['tb_suspected'] else 'neg'}'>"
                   f"{'TB suspected' if r['tb_suspected'] else 'Not suspected'}</span></td></tr>" for m, r in done)
    body = f"<table class='votes'><tr><th>Encoder</th><th>P(TB)</th><th>Threshold</th><th>Decision</th></tr>{rows}</table>" if done else ""
    return head + body + ("" if busy else provisional([m for m, _ in done]))


# ------------------------------------------------------------------ experiments
QUESTIONS = ["Does it work at a new hospital?", "Can it tell which hospital?", "Does it learn a planted shortcut?",
             "Does showing only the lungs help?", "Does removing hospital information help?", "Does fine-tuning help?"]
CODE = dict(zip(QUESTIONS, ("E1", "E2", "E3", "E5", "E4", "E5")))


def experiment(q, fold, view, models, ft):
    i = QUESTIONS.index(q)
    models = models or list(C.NAMES)
    if i == 0:
        fig, d = C.fig_e1(fold, "clean", models), C.e1()
        d = d[(d.fold == C.FOLDS[fold]) & d.model.isin(models)].set_index("model")
        best = d.unseen.idxmax()
        say = (f"Every encoder shown does better at hospitals it knows than at {fold}. The drop ranges from {(d.seen - d.unseen).min():.2f} to "
               f"{(d.seen - d.unseen).max():.2f} AUROC. {C.NAMES[best]} holds up best, at {d.unseen[best]:.3f}.")
        t = d[["seen", "seen_sd", "unseen", "unseen_sd", "test_ood_sens", "test_ood_spec", "test_ood_ece"]]
        t.columns = ["Seen AUROC", "SD", "Unseen AUROC", "SD ", "Unseen sensitivity", "Unseen specificity", "Unseen ECE"]
    elif i == 1:
        fig, t = C.fig_e2(models), C.e2().loc[lambda x: x.index.isin(models)]
        say = (f"Yes, almost perfectly. Even with normal images only, accuracy is {t.normals_only.min():.3f} to {t.normals_only.max():.3f}; "
               "guessing gives 0.333. So the hospital is always readable. What matters is whether the TB probe uses it.")
        t = t.rename(columns={"all_images": "All images", "normals_only": "Normal images only"})
    elif i == 2:
        inlp = view == "After hospital removal (INLP)"
        fig, g = C.fig_e3(models, inlp), C.gap("inlp" if inlp else "clean").loc[lambda x: x.index.isin(models)]
        say = (f"We put a white square on some TB training images and measured how much the model came to rely on it. With 90% marked, "
               f"{C.NAMES[g.idxmin()]} relies on it least ({g.min():.3f}) and {C.NAMES[g.idxmax()]} most ({g.max():.3f}).")
        t = C.e3("inlp" if inlp else "clean").query("model in @models", local_dict={"models": models}).pivot(index="model", columns="p", values="mean")
        t.columns = [f"{p:.0%} marked" for p in t.columns]
    elif i == 3:
        fig = C.fig_lungs(fold, models)
        t = C.e1().merge(C.e1("lungmask"), on=["model", "fold"], suffixes=("", "_l"))
        t = t[(t.fold == C.FOLDS[fold]) & t.model.isin(models)].set_index("model")[["unseen", "unseen_l"]]
        t.columns = ["Full image", "Lungs only"]
        t["Change"] = t["Lungs only"] - t["Full image"]
        say = (f"At {fold}, blacking out everything except the lungs raises AUROC for {(t.Change > 0).sum()} of {len(t)} encoders "
               f"(change {t.Change.min():+.2f} to {t.Change.max():+.2f}). "
               + ("Cues outside the lungs cause part of the drop." if t.Change.min() > 0 else "The effect is mixed here."))
    elif i == 4:
        what = view if view in ("Hospital accuracy", "TB AUROC, unseen hospital") else "Hospital accuracy"
        fig = C.fig_inlp(what, fold, models)
        d = C.csv("exp4").query("pooling == 'mean' and fold == @f and model in @models", local_dict={"f": C.FOLDS[fold], "models": models})
        t = d[d.inlp_iters.isin([0, 15])].groupby(["model", "inlp_iters"])[["site_bal_acc", "test_ood_auroc"]].mean().unstack()
        t.columns = ["Hospital accuracy, start", "Hospital accuracy, 15 rounds", "Unseen AUROC, start", "Unseen AUROC, 15 rounds"]
        if len(t):
            a, u = t["Hospital accuracy, 15 rounds"], t["Unseen AUROC, 15 rounds"] - t["Unseen AUROC, start"]
            say = (f"Not reliably. After 15 rounds the hospital is still read with {a.min():.2f} to {a.max():.2f} accuracy, "
                   f"and AUROC at {fold} changes by {u.min():+.2f} to {u.max():+.2f}" + (", with no consistent direction." if u.min() < 0 < u.max() else "."))
        else:
            say = f"No result for this choice at {fold}."
    else:
        fig, (fr, tu) = C.fig_finetune(ft), C.finetune_table()
        a, b = fr.loc[ft], tu.loc[ft]
        say = f"{C.NAMES[ft]} at unseen Shenzhen goes from {a.iloc[0]:.3f} to {b.iloc[0]:.3f}, while its shortcut gap goes from {a.iloc[2]:.3f} to {b.iloc[2]:.3f}. "
        say += ("Better transfer, but much easier to fool: a real trade-off." if ft == "raddino" else
                "It was probably under-trained (its last epoch was always the best), so this says little about fine-tuning RadJEPA in general.")
        t = fr.add_suffix(", frozen").join(tu.add_suffix(", tuned"))
        models = [ft]
    if fold == "Montgomery" and i in (0, 3, 4) and "nepa_cxr" in models:
        say += " NEPA-CXR is left out here because its pre-training included Montgomery images."
    shown = [m for m in t.index if m in PROVISIONAL] if i != 5 else models
    t = C.nice(t).reset_index().rename(columns={"model": "Encoder", "index": "Encoder"})
    return f"<div class='take'><span>{CODE[q]}</span><p>{say}</p></div>" + provisional(shown), fig, t


def controls(q):
    i = QUESTIONS.index(q)
    views = {2: ["Original features", "After hospital removal (INLP)"], 4: ["Hospital accuracy", "TB AUROC, unseen hospital"]}.get(i)
    return (gr.update(visible=i in (0, 3, 4)), gr.update(visible=bool(views), choices=views or ["-"], value=(views or ["-"])[0]),
            gr.update(visible=i != 5), gr.update(visible=i == 5))


# ------------------------------------------------------------------ head to head
METRICS = [("seen", "AUROC at seen hospitals", 1, (.5, 1)), ("unseen_sh", "AUROC at unseen Shenzhen", 1, (.5, 1)),
           ("unseen_mo", "AUROC at unseen Montgomery", 1, (.5, 1)), ("lungs_sh", "AUROC at Shenzhen, lungs only", 1, (.5, 1)),
           ("gap", "Shortcut gap at p = 0.9", -1, (0, 1)), ("ece", "Calibration error at Shenzhen", -1, (0, .5)),
           ("in_lung_share", "Share of evidence inside the lungs", 0, (0, 1))]


def duel(a, b):
    s, rows, wins = C.summary(), "", {a: 0, b: 0}
    for col, lab, sign, (lo, hi) in METRICS:
        va, vb = s.loc[a, col], s.loc[b, col]
        ok = va == va and vb == vb
        win = None if not ok or not sign or round(va, 3) == round(vb, 3) else (a if (va - vb) * sign > 0 else b)
        if win:
            wins[win] += 1

        def cell(m, v, side):
            if v != v:
                why = "not tested: Montgomery X-rays were in its pre-training" if (m, col) == ("nepa_cxr", "unseen_mo") else "not available"
                return f"<td class='{side}'><small>{why}</small></td>"
            w = min(max((v - lo) / (hi - lo), 0), 1)
            return (f"<td class='{side}'><div class='duel'><b class='{'win' if win == m else ''}'>{v:.3f}</b>"
                    f"<div class='dbar'><i style='width:{w:.0%};background:{C.COLOR[m]}'></i></div></div></td>")
        hint = {1: "higher is better", -1: "lower is better", 0: "for information"}[sign]
        rows += f"<tr>{cell(a, va, 'l')}<th>{lab}<small>{hint}</small></th>{cell(b, vb, 'r')}</tr>"
    who = "".join(f"<td class='{c}'><h3>{C.NAMES[m]}</h3><small>{C.ABOUT[m]}</small></td>" + ("<th></th>" if c == "l" else "") for m, c in ((a, "l"), (b, "r")))
    foot = "Choose two different encoders." if a == b else f"{C.NAMES[a]} is ahead on {wins[a]} measures, {C.NAMES[b]} on {wins[b]}. Bold marks the better value; small differences may be within seed noise."
    return f"<table class='duel-t'><tr>{who}</tr>{rows}</table><p class='fine'>{foot}</p>" + provisional({a, b})


# ------------------------------------------------------------------ threshold lab
def lab_default(model, fold):
    t = C.study_threshold(model) if fold == "Shenzhen" else None
    return gr.update(value=round(t, 2) if t is not None else 0.5)


def lab(model, fold, view, thr):
    v = "lungmask" if view == "Lungs only" else "clean"
    if model == "nepa_cxr" and fold == "Montgomery":
        return note("NEPA-CXR's pre-training included Montgomery images, so it was only tested on Shenzhen."), None, None
    c = C.confusion(model, fold, thr, True, v)
    s = C.confusion(model, fold, thr, False, v)
    rate = lambda q: (q["tp"] / max(q["tp"] + q["fn"], 1), q["tn"] / max(q["tn"] + q["fp"], 1))  # noqa: E731
    (se, sp), (se0, sp0) = rate(c), rate(s)
    html = (f"<div class='lab'><div class='big'><b>{se:.0%}</b><span>of TB cases found at {fold}</span><small>{se0:.0%} at seen hospitals</small></div>"
            f"<div class='big'><b>{sp:.0%}</b><span>of non-TB X-rays correctly cleared</span><small>{sp0:.0%} at seen hospitals</small></div>"
            f"<table class='cm'><tr><td></td><th>Model says TB</th><th>Model says not TB</th></tr>"
            f"<tr><th>Has TB</th><td class='ok'>{c['tp']}<small>found</small></td><td class='bad'>{c['fn']}<small>missed</small></td></tr>"
            f"<tr><th>No TB</th><td class='bad'>{c['fp']}<small>false alarms</small></td><td class='ok'>{c['tn']}<small>cleared</small></td></tr></table></div>")
    t = C.study_threshold(model) if fold == "Shenzhen" and v == "clean" else None
    html += ("<p class='fine'>" + (f"Threshold chosen at the training hospitals for this encoder: {t:.2f}. " if t is not None else "")
             + "Scores are averaged over the 3 seeds first, so values can differ slightly from the report, which averages the results.</p>") + provisional([model])
    return html, C.fig_hist(model, fold, thr, v), C.fig_reliability(model, fold, v)


# ------------------------------------------------------------------ failures and overview
def fig(name):
    return str(ROOT / "figures" / name)


def _hard(h):
    y = C.csv(f"hardest20_{h}").y
    return f"The {len(y)} X-rays that all encoders together got most wrong: {(y == 0).sum()} false alarms (no TB, called TB) and {(y == 1).sum()} missed TB cases."


GALLERY = {"Evidence maps": ("heatmaps_examples.png", "Red pushes towards TB, blue against. The evidence often sits on borders, corners and text, not only in the lungs."),
           "Evidence on the planted marker": ("heatmaps_marker.png", "Evidence maps from probes trained with the shortcut, on images that carry the white square."),
           "Hardest images, Shenzhen": ("hardest20_shenzhen.png", _hard("shenzhen")),
           "Hardest images, Montgomery": ("hardest20_montgomery.png", _hard("montgomery")),
           "Evidence inside the lungs": ("heatmaps_inlung.png", "Share of the evidence inside the lungs. The black line is what an even spread would give.")}
GALLERY = {k: v for k, v in GALLERY.items() if (ROOT / "figures" / v[0]).exists()}


def overview_html():
    s = C.summary()
    drop = (s.seen - s.unseen_sh)
    b = s.unseen_sh.idxmax()
    tiles = [("9,028", "chest X-rays from 3 sources, after removing duplicates"), (str(len(s)), "encoder variants, same data, splits and probe"),
             (f"{drop.min():.2f} to {drop.max():.2f}", "AUROC lost at unseen Shenzhen"), (f"{s.unseen_sh[b]:.2f}", f"best frozen AUROC there, {C.NAMES[b]}")]
    return "<div class='tiles'>" + "".join(f"<div><b>{v}</b><span>{t}</span></div>" for v, t in tiles) + "</div>"


def hypotheses_html():
    s = C.summary()
    g, site, seen = s.gap, s.site, s.seen
    a = C.e1().groupby("model").seen.mean()
    items = [("H1", "NEPA's marker sensitivity is closer to I-JEPA's than to DINOv2's", "Not supported",
              f"Gap: NEPA {g.nepa:.3f}, I-JEPA {g.ijepa:.3f}, DINOv2 {g.dinov2:.3f}. Once DINOv2 sees the whole image it is {g.dinov2_nocrop:.3f}, almost the same as NEPA."),
             ("H2", "The hospital is harder to read from NEPA than from DINOv2", "Not supported",
              f"Hospital accuracy: NEPA {site.nepa:.3f}, DINOv2 {site.dinov2:.3f}. Both are near the ceiling."),
             ("H3", "NEPA's TB score may trail DINOv2's", "It does not trail",
              f"Seen-hospital AUROC: NEPA {a.nepa:.3f}, DINOv2 {a.dinov2:.3f}, DINOv2 without crop {a.dinov2_nocrop:.3f}.")]
    return "<div class='hyp'>" + "".join(f"<div><span>{h}</span><h4>{q}</h4><b>{v}</b><p>{d}</p></div>" for h, q, v, d in items) + "</div>"


ABOUT_MD = """
### How it works
1. Each **frozen encoder** turns an X-ray into features. We do not change the encoder.
2. A **linear probe** (logistic regression) learns TB from those features, with 3 seeds.
3. We test on a hospital that was **never seen in training** (Shenzhen or Montgomery).
4. We also plant a **known shortcut**, a white square on TB training images, and measure how much each encoder comes to rely on it.

### What to keep in mind
- Only two unseen hospitals. Montgomery has 138 images, so its results are noisy.
- The encoders differ in size, resolution and training data. We compare these encoders, not training methods in general.
- One marker type was tested in the experiments. The live marker controls are for exploration.
- No radiologist reviewed the images. Most artifact labels were made by an AI assistant.
- **Not for clinical use.** All data are public and de-identified.

### Links
[Code on GitHub](https://github.com/asifaliansaree/embedding-prediction-tb-shortcuts) · every Kaggle run is linked in the README · AI use is listed in `AI_USAGE.md`
"""

# ------------------------------------------------------------------ look
theme = gr.themes.Base(primary_hue=gr.themes.colors.blue, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_md,
                       font=[gr.themes.Font(f) for f in ("Avenir Next", "Segoe UI", "system-ui", "sans-serif")],
                       font_mono=[gr.themes.Font(f) for f in ("ui-monospace", "Menlo", "monospace")]).set(
    body_background_fill="#eef1f4", block_background_fill="#ffffff", block_border_color="#dbe1e7", block_shadow="none",
    button_primary_background_fill="#1757ac", button_primary_background_fill_hover="#0f4a96", button_primary_text_color="#ffffff",
    body_text_color="#191919", body_text_color_subdued="#5f6670", block_label_text_color="#5f6670")
CSS = """
.gradio-container{max-width:1240px!important;width:100%!important;margin:auto!important;padding:0 20px 40px!important}
footer{display:none!important}
.gradio-container main,.gradio-container .wrap{width:100%}
#top{background:#14202b;color:#fff;border-radius:0 0 14px 14px;padding:22px 30px 20px;margin-bottom:2px;border:0;position:relative}
#top h1{color:#fff;font-size:clamp(25px,3.2vw,36px);line-height:1.12;font-weight:650;letter-spacing:-.015em;margin:0 0 10px;text-wrap:balance}
#top p{color:#c4ced8;font-size:16px;line-height:1.5;max-width:68ch;margin:0}
#top .who{margin-top:10px;font-size:14px;color:#93a1af}
#top .safe{position:absolute;right:30px;bottom:20px;background:#b3261e;color:#fff;font-weight:600;font-size:14px;padding:6px 12px;border-radius:6px}
.tab-container button{font-size:15px!important;font-weight:550!important;padding:0 16px!important}
.sec h2{font-size:23px;font-weight:650;letter-spacing:-.01em;margin:14px 0 4px;color:#191919}.sec p{color:#4d5560;margin:0;max-width:76ch;font-size:15.5px;line-height:1.5}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:#dbe1e7;border:1px solid #dbe1e7;border-radius:10px;overflow:hidden}
.tiles div{background:#fff;padding:18px 20px}.tiles b{display:block;font-size:30px;font-weight:650;letter-spacing:-.02em;color:#14202b;white-space:nowrap}.tiles span{color:#5f6670;font-size:14px;line-height:1.35;display:block;margin-top:2px}
.hyp{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.hyp>div{background:#fff;border:1px solid #dbe1e7;border-radius:10px;padding:18px 20px}
.hyp span{color:#5f6670;font-size:13px;font-weight:600}.hyp h4{margin:4px 0 10px;font-size:16px;line-height:1.35;color:#191919}.hyp b{font-size:15px;color:#1757ac}.hyp p{margin:4px 0 0;font-size:14px;color:#4d5560;line-height:1.45}
.note{background:#eaf1fa;border-radius:8px;padding:10px 14px;font-size:14px;color:#23364a;margin-top:10px}.note.warn{background:#fff3d6;color:#5a4100}
.empty{display:flex;flex-direction:column;gap:4px;align-items:center;justify-content:center;min-height:150px;color:#5f6670;text-align:center}.empty b{color:#191919;font-size:17px}
.verdict{display:flex;justify-content:space-between;align-items:center;gap:16px;border-radius:10px;padding:16px 20px;margin-bottom:14px}
.verdict.pos{background:#fdeee4}.verdict.neg{background:#e8f1fc}.v-head span{font-size:14px;color:#4d5560}.v-head h3{margin:0;font-size:25px;font-weight:650;color:#191919}
.v-num{font-size:44px;font-weight:650;letter-spacing:-.03em;color:#191919;line-height:1;text-align:right}.v-num small{display:block;font-size:13px;font-weight:500;letter-spacing:0;color:#4d5560;margin-top:4px}
.track-row{display:grid;grid-template-columns:minmax(0,140px) 1fr 44px;gap:12px;align-items:center;margin:8px 0;font-size:14px;color:#4d5560}.track-row b{font-variant-numeric:tabular-nums;color:#191919;text-align:right}
.track{position:relative;height:14px;background:#e6eaee;border-radius:4px}.track i{position:absolute;top:0;height:100%;display:block}.track .fill{left:0;border-radius:4px;transition:width .5s ease-out}
.track .band{top:5px;height:4px;background:#14202b;border-radius:2px}.track .thr{top:-5px;height:24px;border-left:2px dashed #14202b}
.fine{font-size:13.5px;color:#5f6670;line-height:1.5;margin:8px 0 0!important}.truth{margin:10px 0 0!important;font-size:15px;color:#191919}.say{font-size:15.5px;color:#191919;margin:14px 0 0!important}
.key{display:inline-block;width:11px;height:11px;border-radius:3px;margin:0 5px 0 8px;vertical-align:-1px}.key.red{background:#e0413a}.key.blue{background:#3a5fe0}
h4 em{font-style:normal;float:right;font-variant-numeric:tabular-nums;color:#191919}.pad h4{margin:14px 0 4px;font-size:15px;color:#191919}
.votes{width:100%;border-collapse:collapse;font-size:14.5px}.votes th{text-align:left;font-weight:550;color:#5f6670;font-size:13px;padding:6px 8px}.votes td{border-top:1px solid #e6e9ed;padding:4px 8px;color:#191919;white-space:nowrap}
.votes .w{width:52%}.votes .track-row{grid-template-columns:0 1fr 40px;gap:8px}
.tag{padding:3px 10px;border-radius:6px;font-size:13px;font-weight:550}.tag.pos{background:#fdeee4;color:#8a3508}.tag.neg{background:#e8f1fc;color:#0f4a96}
.take{display:flex;gap:16px;align-items:flex-start;background:#fff;border:1px solid #dbe1e7;border-radius:10px;padding:16px 20px}.take span{background:#14202b;color:#fff;font-weight:600;font-size:14px;padding:3px 10px;border-radius:6px}.take p{margin:0;font-size:16.5px;line-height:1.5;color:#191919;max-width:85ch}
.duel-t{width:100%;border-collapse:collapse;table-layout:fixed}.duel-t td,.duel-t th{padding:11px 10px;border-bottom:1px solid #e6e9ed;vertical-align:middle}.duel-t th{width:30%;text-align:center;font-weight:550;color:#191919;font-size:14.5px}
.duel-t small{display:block;font-weight:400;color:#5f6670;font-size:13px}.duel-t h3{margin:0;font-size:21px;color:#191919}.duel-t .l{text-align:right}.duel-t .r{text-align:left}
.duel{display:flex;gap:12px;align-items:center}.r .duel{flex-direction:row}.l .duel{flex-direction:row}.duel b{font-weight:450;font-variant-numeric:tabular-nums;color:#4d5560;min-width:46px}.duel b.win{font-weight:700;color:#191919}
.dbar{flex:1;height:12px;background:#eef1f4;border-radius:4px;display:flex}.dbar i{height:100%;border-radius:4px;transition:width .4s ease-out}.l .duel{flex-direction:row-reverse}.l .dbar{justify-content:flex-end}
.lab{display:grid;grid-template-columns:1fr 1fr 1.7fr;gap:14px;align-items:stretch}.big{background:#f4f6f8;border-radius:10px;padding:16px 18px}.big b{display:block;font-size:44px;font-weight:650;letter-spacing:-.03em;line-height:1.05;color:#14202b}.big span{display:block;color:#191919;font-size:15px;line-height:1.35}.big small{color:#5f6670;font-size:13px}
.cm{width:100%;border-collapse:separate;border-spacing:4px;font-size:14px}.cm th{font-weight:550;color:#5f6670;font-size:13px}.cm td.ok,.cm td.bad{text-align:center;border-radius:8px;font-size:22px;font-weight:650;color:#191919;padding:8px}.cm td.ok{background:#e8f1fc}.cm td.bad{background:#fdeee4}.cm small{display:block;font-size:12.5px;font-weight:450;color:#4d5560}
.film,.film img{background:#0d151d!important}
.samples .grid-container{grid-template-columns:repeat(3,1fr)!important}.samples .grid-wrap{max-height:none}
.votes,.votes tr,.duel-t,.duel-t tr,.cm,.cm tr{border:0!important}.votes td,.votes th,.duel-t td,.duel-t th{border-left:0!important;border-right:0!important;border-bottom:0!important}.votes tr:first-child th{border:0!important}
.votes td{border-top:1px solid #e6e9ed!important;vertical-align:middle!important}.duel-t td,.duel-t th{border-top:0!important;border-bottom:1px solid #e6e9ed!important}.cm td,.cm th{border:0!important}
@media(max-width:820px){.gradio-container{padding:0 6px 30px!important}.gradio-container main{padding:0 6px!important}.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}.tiles div{padding:14px}.hyp,.lab{grid-template-columns:1fr}#top{padding:20px}#top .safe{position:static;display:inline-block;margin-top:14px}.tiles b{font-size:21px}.duel{flex-direction:column!important;gap:4px}.dbar{width:100%;flex:none}.l .duel{align-items:flex-end}.r .duel{align-items:flex-start}.votes .w{width:40%}.track-row{grid-template-columns:90px 1fr 40px}.votes td,.votes th{padding:4px}.votes tr>:nth-child(3){display:none}.tag{white-space:normal;display:inline-block}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""
# charts are drawn for a light page, so the app always opens in light mode
HEAD = ("<script>const u=new URL(location);if(u.searchParams.get('__theme')!=='light'){u.searchParams.set('__theme','light');location.replace(u)}"
        # a chart drawn while its tab is still opening gets a default width: ask it to refit
        "document.addEventListener('click',e=>{if(e.target.closest('[role=tab]'))[300,800,1600,3000].forEach(t=>setTimeout(()=>"
        "window.dispatchEvent(new Event('resize')),t))});</script>")


def html(value="", **kw):
    kw.setdefault("padding", False)
    return gr.HTML(value, **kw)


def sec(title, text):
    return html(f"<div class='sec'><h2>{title}</h2><p>{text}</p></div>")


def plot(value=None):
    return gr.Plot(value, show_label=False, container=False)


with gr.Blocks(title="TB or the hospital?", theme=theme, css=CSS, head=HEAD) as demo:
    html("<div id='top'><h1>Is the model reading TB, or the hospital?</h1><p>A TB classifier can score well by recognising where an X-ray was taken. "
            "We tested whether encoders trained by embedding prediction (I-JEPA, NEPA, RadJEPA) avoid such shortcuts better than others.</p>"
            "<p class='who'>Asif Ali Ansaree and Ali Ahmad, deep learning project, December 2026</p><div class='safe'>Research prototype. Not for clinical use. Not a medical device.</div></div>")
    truth, last = gr.State(None), gr.State(None)
    with gr.Tabs():
        with gr.Tab("Overview"):
            html(overview_html())
            sec("Two tests, one picture", "A model you could trust at a new hospital sits in the top left: accurate where it has never been, "
                "and not fooled by the planted marker. Hover over a point for details.")
            plot(C.tradeoff())
            html(provisional(C.NAMES))
            sec("What we expected, and what we found", "Three hypotheses about NEPA, checked against the results.")
            html(hypotheses_html())

        with gr.Tab("Live X-ray test", render_children=True):
            sec("Try it on an X-ray", "The probes never saw a Shenzhen image, so a Shenzhen X-ray shows how the model behaves at a new hospital. "
                "Use the original image file: a screenshot or a compressed copy can change the score a lot.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    img = gr.Image(type="pil", label="Chest X-ray (PNG or JPG)", image_mode="L", format="png", height=330, sources=["upload", "clipboard"], elem_classes="film")
                    if samples():
                        gal = gr.Gallery([(p, sample_caption(p)) for p in samples()], label="Sample X-rays: click one", columns=4, height=170, elem_classes="samples",
                                         allow_preview=False, object_fit="cover")
                        gal.select(pick_sample, None, [img, truth])
                    model = gr.Dropdown(LIVE, value=MODELS[0] if MODELS else None, label="Encoder")
                    go_btn = gr.Button("Analyse", variant="primary", size="lg")
                with gr.Column(scale=6):
                    verdict = html(EMPTY, elem_classes="pad", container=True, padding=True)
                    slider = gr.ImageSlider(label="Original and evidence map", height=470, show_download_button=False, elem_classes="film")
                    ev_note = html()
                    strength = gr.Slider(0.1, 0.9, 0.45, step=0.05, label="Evidence map strength")
            sec("Try to fool it", "Add a marker and see whether the prediction moves. One probe was trained normally; the other was trained where the marker meant TB.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    fool = gr.Dropdown(LIVE, value="nepa" if "nepa" in MODELS else MODELS[0], label="Encoder to fool")
                    with gr.Row():
                        kind = gr.Radio(["Square", "Text"], value="Square", label="Marker")
                        size = gr.Slider(2, 20, 4.7, step=0.1, label="Size (% of width)")
                    with gr.Row():
                        pos = gr.Dropdown(["Bottom left", "Bottom right", "Top left", "Top right"], value="Bottom left", label="Corner")
                        bright = gr.Slider(0, 255, 255, step=5, label="Brightness")
                    trap_btn = gr.Button("Add marker and test", variant="primary")
                    trap_out = html(elem_classes="pad")
                with gr.Column(scale=6):
                    marked = gr.Image(label="X-ray with marker", height=420, interactive=False, elem_classes="film")
            sec("Ask every encoder", "Run the same X-ray through several encoders and compare their decisions. The first run is slower because each model has to load.")
            many = gr.CheckboxGroup(LIVE, value=MODELS, label="Encoders")
            many_btn = gr.Button("Compare encoders", variant="primary")
            many_out = html(elem_classes="pad")

            mk = [kind, size, pos, bright]
            img.upload(lambda: None, None, truth)
            img.clear(lambda: None, None, truth)
            img.change(lambda i, *m: (EMPTY, None, None, "", "", "", preview(i, *m)), [img, *mk], [verdict, slider, last, ev_note, trap_out, many_out, marked], show_progress="hidden")
            go_btn.click(analyse, [img, model, strength, truth], [verdict, slider, last, ev_note])
            strength.release(evidence, [last, strength], slider, show_progress="hidden")
            for c in mk:
                c.change(preview, [img, *mk], marked, show_progress="hidden")
            trap_btn.click(shortcut, [img, fool, *mk], [trap_out, marked])
            many_btn.click(compare, [img, many, truth], many_out)

        with gr.Tab("Experiments"):
            sec("Pick a question", "Each one is an experiment from the report. Hover over any mark for exact values.")
            q = gr.Radio(QUESTIONS, value=QUESTIONS[0], show_label=False, container=False)
            with gr.Row():
                fold = gr.Radio(list(C.FOLDS), value="Shenzhen", label="Unseen hospital")
                view = gr.Radio(["-"], value="-", label="Show", visible=False)
                ft = gr.Radio([("RAD-DINO", "raddino"), ("RadJEPA", "radjepa")], value="raddino", label="Encoder", visible=False)
            pick = gr.CheckboxGroup(ALL, value=list(C.NAMES), label="Encoders shown")
            _t, _f, _d = experiment(QUESTIONS[0], "Shenzhen", "-", list(C.NAMES), "raddino")
            take, e_plot = html(_t), plot(_f)
            with gr.Accordion("Exact numbers", open=False):
                e_table = gr.Dataframe(_d, interactive=False, show_label=False, wrap=True)
            inp, out = [q, fold, view, pick, ft], [take, e_plot, e_table]
            q.input(controls, q, [fold, view, pick, ft], show_progress="hidden").then(
                lambda x: list(C.NAMES) if QUESTIONS.index(x) not in (2, 4) else DEFAULT4, q, pick, show_progress="hidden").then(
                experiment, inp, out, show_progress="hidden")
            for c in (fold, view, pick, ft):
                c.input(experiment, inp, out, show_progress="hidden")

        with gr.Tab("Head to head"):
            sec("Compare two encoders", "The same measures side by side. Start with NEPA against DINOv2, the comparison our hypotheses are about.")
            with gr.Row():
                a = gr.Dropdown(ALL, value="nepa", label="Left")
                b = gr.Dropdown(ALL, value="dinov2_nocrop", label="Right")
            duel_out = html(duel("nepa", "dinov2_nocrop"), container=True, padding=True)
            for c in (a, b):
                c.change(duel, [a, b], duel_out, show_progress="hidden")

        with gr.Tab("Threshold lab"):
            sec("Move the decision threshold", "A threshold chosen at familiar hospitals can fail at a new one. Drag it and count the missed cases and false alarms.")
            with gr.Row():
                lm = gr.Dropdown(ALL, value="ijepa", label="Encoder")
                lf = gr.Radio(list(C.FOLDS), value="Shenzhen", label="Unseen hospital")
                lv = gr.Radio(["Full image", "Lungs only"], value="Full image", label="Input")
            _thr = round(C.study_threshold("ijepa") or 0.5, 2)
            th = gr.Slider(0, 1, _thr, step=0.01, label="Call it TB when P(TB) is at least")
            _h, _p, _r = lab("ijepa", "Shenzhen", "Full image", _thr)
            lab_html = html(_h, container=True, padding=True)
            with gr.Row():
                with gr.Column():
                    html("<div class='sec'><p>Where the predictions fall</p></div>")
                    p1 = plot(_p)
                with gr.Column():
                    html("<div class='sec'><p>Can the probability be believed?</p></div>")
                    p2 = plot(_r)
            li, lo = [lm, lf, lv, th], [lab_html, p1, p2]
            for c in (lm, lf):
                c.input(lab_default, [lm, lf], th, show_progress="hidden").then(lab, li, lo, show_progress="hidden")
            lv.input(lab, li, lo, show_progress="hidden")
            th.input(lab, li, lo, show_progress="hidden", trigger_mode="always_last")

        with gr.Tab("Where it fails"):
            sec("Which images fool the model?", "Non-TB X-rays from seen hospitals, with and without each artifact. Text markers appear almost only in two hospitals, "
                "so their effect cannot be separated from the hospital itself.")
            arts = C.artifacts()
            art = gr.Radio(arts, value="text marker" if "text marker" in arts else arts[0], label="Artifact")
            art_plot = plot(C.fig_artifact(art.value))
            art.input(C.fig_artifact, art, art_plot, show_progress="hidden")
            sec("Look at the evidence", "Figures from the report. Use the full-screen button on the image to zoom in.")
            gk = gr.Radio(list(GALLERY), value=next(iter(GALLERY)), show_label=False, container=False)
            first = GALLERY[gk.value]
            gt = html(note(first[1]))
            gi = gr.Image(fig(first[0]), show_label=False, interactive=False, show_download_button=False)
            gk.input(lambda k: (note(GALLERY[k][1]), fig(GALLERY[k][0])), gk, [gt, gi], show_progress="hidden")

        with gr.Tab("About"):
            with gr.Row(equal_height=False):
                gr.Markdown(ABOUT_MD)
                with gr.Column():
                    gr.Image(fig("report/f1_pipeline.png"), label="Pipeline", interactive=False, show_download_button=False)
                    gr.Image(fig("report/f3_examples.png"), label="Data and artifact examples", interactive=False, show_download_button=False)

if __name__ == "__main__":
    if not MODELS:
        sys.exit("No probes found in probes/. Run src/export_probes.py (Kaggle) and commit probes/*.npz first.")
    demo.launch(allowed_paths=[str(ROOT / "figures"), str(ROOT / "examples")])
