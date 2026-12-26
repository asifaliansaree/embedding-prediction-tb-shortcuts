"""Rerun everything that uses RadJEPA, now in full precision (fp32).

Why: on Kaggle the encoders ran in half precision (fp16). That moves some RadJEPA features by up to 5 standard
deviations (DINOv2: 0.03), so its earlier scores may partly be rounding noise. config.yaml now has fp32: true for it.

The committed results of the other encoders are kept: they are copied to the output folder without the old RadJEPA
rows, and the new RadJEPA rows are added. RadJEPA fine-tuning is unaffected (its weights were already fp32).

Kaggle (CPU is enough, Internet ON; attach the same notebooks as tb-04-experiments):
    python src/rerun_radjepa.py        -> /kaggle/working/radjepa_fp32.zip
"""
import shutil
import subprocess
import sys
import time
import zipfile

import pandas as pd

from common import ON_KAGGLE, ROOT, load_cfg, work_dir

M = "radjepa"


def run(*cmd):
    t = time.time()
    print("\n>>", *cmd, flush=True)
    subprocess.run([sys.executable, *[str(c) for c in cmd]], cwd=ROOT, check=True)
    print(f"   done in {time.time() - t:.0f} s", flush=True)


def keep_other_encoders(res):
    """Committed results minus RadJEPA -> output folder, so the experiments append only the new rows."""
    if res.exists():
        shutil.rmtree(res)
    (res / "preds").mkdir(parents=True)
    for f in ("exp1.csv", "exp2.csv", "exp3.csv", "exp4.csv"):
        d = pd.read_csv(ROOT / "results" / f)
        d[d.model != M].to_csv(res / f, index=False)
    for f in (ROOT / "results" / "preds").glob("*.csv"):
        if f"_{M}_" not in f.name:
            shutil.copy(f, res / "preds")


def main():
    assert load_cfg()["models"][M].get("fp32"), "config.yaml: radjepa needs fp32: true"
    out, src = work_dir(), ROOT / "src"
    if "--skip-extract" not in sys.argv:
        for v in ("clean", "marked", "lungmask"):
            run(src / "extract.py", "--model", M, "--variant", v)
    keep_other_encoders(out / "results")
    e = src / "experiments.py"
    for extra in (["exp1"], ["exp2"], ["exp3"], ["exp4"], ["exp3", "--inlp"], ["exp1", "--variant", "lungmask"],
                  ["exp1", "--label-frac", "0.1"]):
        run(e, extra[0], "--models", M, *extra[1:])
    run(src / "export_probes.py", "--models", M)
    run(src / "report.py")
    if ON_KAGGLE:                                  # these two need the images / other encoders' patch tokens
        for s in ("heatmaps.py", "error_analysis.py"):
            try:
                run(src / s)
            except subprocess.CalledProcessError as err:
                print(f"!! {s} failed ({err}); the main results are still saved")
    z = out / "radjepa_fp32.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for d in ("results", "figures", "probes"):
            for p in sorted((out / d).rglob("*")):
                if p.is_file():
                    f.write(p, p.relative_to(out))
    d = pd.read_csv(out / "results" / "exp1.csv")
    print("\nRadJEPA, full precision:")
    print(d[d.model == M].groupby(["variant", "label_frac", "fold"])[["test_id_auroc", "test_ood_auroc"]].mean().round(3))
    print("ALL DONE. Download", z)


if __name__ == "__main__":
    main()
