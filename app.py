"""Gradio demo: TB from a chest X-ray with a frozen encoder + linear probe. RESEARCH PROTOTYPE, NOT FOR CLINICAL USE.

    pip install -r requirements.txt
    python app.py                 # then open http://127.0.0.1:7860

Needs probes/<model>.npz (python src/export_probes.py on Kaggle, then committed). The probes were trained
without Shenzhen images, so Shenzhen X-rays are an unseen hospital here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402

from common import load_cfg  # noqa: E402
from predict import Predictor, overlay  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS = sorted(p.stem for p in (ROOT / "probes").glob("*.npz"))


def has_cxr_weights():
    """NEPA-CXR is our own model: its weights exist only where tb-05-nepa-cxr's output was downloaded."""
    from nepa_utils import find_cxr_checkpoint
    try:
        return bool(find_cxr_checkpoint(load_cfg()))
    except (Exception, SystemExit):
        return False


if "nepa_cxr" in MODELS and not has_cxr_weights():
    MODELS.remove("nepa_cxr")
_cache = {}
FIRST_USE = {"ijepa": "2.5 GB", "radjepa": "1.6 GB", "raddino": "0.35 GB", "dinov2": "0.35 GB", "nepa": "0.35 GB",
             "resnet50": "0.1 GB"}


def get(model):
    if model not in _cache:
        gr.Info(f"Loading {model}. The very first time it downloads about {FIRST_USE.get(model, '?')}: "
                "keep the app running until it finishes.")
        try:
            _cache[model] = Predictor(model)
        except (Exception, SystemExit) as e:
            raise gr.Error(f"Could not load {model}: {type(e).__name__}: {str(e)[:300]}")
    return _cache[model]


def run(img, model):
    if img is None:
        return "Upload a chest X-ray first.", None
    r = get(model).predict(img)
    verdict = "TB suspected" if r["tb_suspected"] else "No TB suspected"
    seeds = ", ".join(f"{p:.2f}" for p in r["p_seeds"])
    txt = (f"### {verdict}\n"
           f"**P(TB) = {r['p']:.2f}** (uncertainty band over {len(r['p_seeds'])} probe seeds: "
           f"{r['p_low']:.2f} - {r['p_high']:.2f}; seeds {seeds})\n\n"
           f"Decision threshold {r['threshold']:.2f} (chosen on validation images from the training hospitals; "
           f"it does not transfer well to new hospitals, see the report).\n\n"
           + ("Heatmap: red = evidence towards TB, blue = against (exact per-patch contributions of the probe)."
              if r["heatmap"] is not None else "No heatmap for ResNet-50 (no patch tokens)."))
    return txt, overlay(r["image"], r["heatmap"])


def shortcut(img, model):
    if img is None:
        return "Upload a chest X-ray first.", None
    s = get(model).shortcut_test(img)
    txt = (f"A white square was added in the bottom-left corner (the shortcut-trap marker).\n\n"
           f"- **Main probe:** P(TB) {s['main_before']:.2f} -> {s['main_after']:.2f}\n"
           f"- **Probe trained where the marker meant TB (90% of TB images):** "
           f"P(TB) {s['trap_before']:.2f} -> {s['trap_after']:.2f}\n\n"
           f"A large jump for the second probe means this encoder makes the shortcut easy to learn.")
    return txt, s["marked"]


with gr.Blocks(title="TB shortcut demo") as demo:
    gr.Markdown("# Is the model reading TB or the hospital?\n"
                "<div style='background:#b00020;color:white;padding:8px;border-radius:6px;font-weight:bold'>"
                "Research prototype. Not for clinical use. Not a medical device.</div>")
    with gr.Row():
        with gr.Column():
            img = gr.Image(type="pil", label="Chest X-ray (PNG/JPG)", image_mode="L")
            model = gr.Dropdown(MODELS, value="raddino" if "raddino" in MODELS else (MODELS or [None])[0],
                                label="Frozen encoder")
            with gr.Row():
                b1 = gr.Button("Predict", variant="primary")
                b2 = gr.Button("Shortcut test")
            gr.Markdown("Probes were trained without Shenzhen images: Shenzhen X-rays are an **unseen hospital**.")
        with gr.Column():
            out_txt = gr.Markdown()
            out_img = gr.Image(label="Evidence map / marked image")
    b1.click(run, [img, model], [out_txt, out_img])
    b2.click(shortcut, [img, model], [out_txt, out_img])

if __name__ == "__main__":
    if not MODELS:
        sys.exit("No probes found in probes/. Run src/export_probes.py (Kaggle) and commit probes/*.npz first.")
    demo.launch()
