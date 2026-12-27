# Are TB chest X-ray models reading the disease or the hospital? (JEPA and NEPA shortcut stress test)

Six frozen encoders (ResNet-50, DINOv2, I-JEPA, NEPA, RAD-DINO, RadJEPA; stretch: NEPA-CXR) + linear probes, tested for
cross-hospital transfer, hospital leakage, a controlled shortcut trap, and INLP site removal.
**Research prototype. Not for clinical use.**

## Layout
```
config.yaml              every setting (models, marker, seeds, splits)
splits/splits.csv        FROZEN splits (committed; never regenerated)
src/build_manifest.py    find all images → manifest.csv
src/dedup.py             perceptual-hash dedup + resize → manifest_dedup.csv, processed/
src/make_splits.py       patient-disjoint + leave-one-hospital-out splits (refuses to overwrite)
src/masks.py             lung masks (Montgomery manual, torchxrayvision PSPNet for the rest)
src/markers.py           shortcut marker + lung masking
src/models.py            one Encoder wrapper for all encoders (main = mean of patch tokens)
src/nepa_utils.py        NEPA loading (authors' repo), preprocessing, mean/last pooling, feature sanity checks
src/nepa_pretrain_cxr.py stretch S1: export one fold's unlabeled train images + NEPA-CXR training command
src/extract.py           features once per (model, variant) → features/*.npy
src/experiments.py       Experiments 1–4 + ablations on saved features (CPU)
src/metrics.py           AUROC, AUPRC, sens/spec (val-chosen threshold), ECE, bootstrap CI
src/check_models.py      load each encoder once → models.md
src/datasheet.py         counts, dedup and confound notes → data/datasheet.md
src/annotation.py        sample 1,000 images (+100 shared) and compute Cohen's kappa
src/baseline_resnet.py   ResNet-50 fine-tuned end-to-end (BCE), one LOHO fold, 3 seeds
src/report.py            all tables + figures, NEPA hypotheses H1–H3, results/e1_e2.csv (synopsis format)
src/error_analysis.py    errors by artifact and subgroup, hardest images
src/heatmaps.py          exact patch-evidence maps, in-lung and marker share
src/finetune.py          partial fine-tuning of the last blocks
src/final_stats.py       paired bootstrap and extra figures for the final report
src/rerun_radjepa.py     repeats every frozen RadJEPA experiment in full precision
src/export_probes.py, src/predict.py, src/charts.py, app.py   the demo
notebooks/kaggle_runner.ipynb   how to run every stage on Kaggle
```
Outputs go to `/kaggle/working` on Kaggle and `outputs/` locally.

## Run order
| # | Command | Where |
|---|---|---|
| 1 | `python src/build_manifest.py` | CPU |
| 2 | `python src/dedup.py` | CPU |
| 3 | `python src/make_splits.py` → commit `splits/` | CPU |
| 4 | `python src/masks.py` | GPU |
| 5 | `python src/extract.py --model M --variant {clean,marked,lungmask}` | GPU |
| 6 | `python src/experiments.py {exp1,exp2,exp3,exp4} --models ...` | CPU |
| 7 | `python src/report.py` | CPU |

Interim extras: `check_models.py` (GPU), `datasheet.py`, `annotation.py sample` / `kappa`,
`baseline_resnet.py --heldout shenzhen` (GPU).

Ablations: `exp1 --variant lungmask` (lungs only), `exp1 --label-frac 0.1` (10% labels),
`exp3 --inlp` (trap after site removal), `exp4` (with/without INLP, every iteration count).

Viva live task (new marker): edit `marker:` in config.yaml, then
`python src/extract.py --model raddino --variant marked --tag _big` and
`python src/experiments.py exp3 --models raddino --tag _big`.

## NEPA
- Weights `SixAILab/nepa-base-patch14-224` (ViT-B/14, Apache-2.0); code cloned from github.com/SihanXU/nepa.
- transformers 4.56.2 (pinned in requirements.txt). Input 224×224, mean = std = 0.5, causal attention (default).
- Features: `nepa_<variant>.npy` = mean of patch tokens (main), `nepa_last_<variant>.npy` = last token (E5 ablation:
  `experiments.py exp1/exp3 --models nepa --pooling last`).
- Fair comparisons: NEPA vs DINOv2 and I-JEPA only (all natural-image pretraining). Never vs RAD-DINO/RadJEPA unless S1 ran.
- Every extraction runs a sanity check (NaN, constant, collapsed features) and stops if it fails.

## Splits
- `split_indist`: 70/15/15 by patient, stratified per source × label.
- `split_loho_<h>`: hospital `h` = `test_ood`; other sources keep train/val and their test becomes `test_id`.
  One fold therefore gives same-hospital and new-hospital AUROC.
- Kaggle TB database is `exclude`d from training (TB and Normal come from different sources: confounded).
- sha256 of splits.csv is in `splits/splits.sha256`.

## Status (interim, 12 Dec)
- [x] NEPA load test passed on real CXRs (recorded in `models.md`)
- [x] RadJEPA: `AIDElab-IITBombay/RadJEPA` (ViT-B/14, Apache-2.0; normalisation not stated by the authors, ImageNet assumed)
- [x] Dataset folder layouts confirmed on Kaggle (counts in `data/datasheet.md`)
- [x] Lung masks: Dice 0.870 on Montgomery, 30 masks checked by eye
- [ ] Final (week 2): heatmaps / lung-energy %, error-by-artifact analysis, fine-tuning ablation, Gradio app

## Kaggle runs (public)
All computation ran on Kaggle. Each notebook clones this repository and runs the scripts in `src/`
(the cells are also in `notebooks/kaggle_runner.ipynb`). Notebooks are chained through their outputs.

| Notebook | What it does |
|---|---|
| [tb-01-data](https://www.kaggle.com/code/asifaliansaree/tb-01-data) | Download TBX11K / Shenzhen / Montgomery, preprocess, de-duplicate, frozen splits (CPU) |
| [tb-02-gpu-a](https://www.kaggle.com/code/asifaliansaree/tb-02-gpu-a) | Lung masks and the supervised ResNet-50 baseline (GPU) |
| [tb-03-extract](https://www.kaggle.com/code/asifaliansaree/tb-03-extract) | Frozen-encoder feature extraction, part 1 (GPU) |
| [tb-03-extract-b](https://www.kaggle.com/code/asifaliansaree/tb-03-extract-b) | Frozen-encoder feature extraction, part 2 (GPU) |
| [tb-03-extract-c](https://www.kaggle.com/code/asifaliansaree/tb-03-extract-c) | Frozen-encoder feature extraction, part 3 (GPU) |
| [tb-04-experiments](https://www.kaggle.com/code/asifaliansaree/tb-04-experiments) | Linear probes, experiments E1-E5, INLP, tables and figures (CPU) |
| [tb-05-nepa-cxr](https://www.kaggle.com/code/asifaliansaree/tb-05-nepa-cxr) | NEPA continued pre-training on chest X-rays (NEPA-CXR, GPU; after the interim) |
| [tb-06-finetune](https://www.kaggle.com/code/asifaliansaree/tb-06-finetune) | DINOv2 without its centre crop, partial fine-tuning of RAD-DINO and RadJEPA (GPU; after the interim) |
| [tb-07-radjepa-fp32](https://www.kaggle.com/code/asifaliansaree/tb-07-radjepa-fp32) | All frozen RadJEPA experiments repeated in full precision (CPU; after the interim). These are the RadJEPA results in this repository |

## Demo (Gradio, runs on a laptop CPU)
Research prototype, not for clinical use. Needs `probes/*.npz` (made by `src/export_probes.py` on Kaggle).
```bash
pip install -r requirements.txt
python app.py        # open http://127.0.0.1:7860
```
| Tab | What it does |
|---|---|
| Overview | Transfer against shortcut reliance in one chart, and the three hypotheses |
| Live X-ray test | P(TB), evidence map, a marker you can design to fool the probe, all encoders side by side |
| Experiments | Six questions (E1-E5) with charts and exact numbers |
| Head to head | Any two encoders on the same measures |
| Threshold lab | Move the threshold and count missed cases and false alarms at an unseen hospital |
| Where it fails | Errors by artifact, evidence maps, hardest images |

All numbers are read from `results/`. Put original X-rays in `examples/` (not in git) for one-click samples; names like
`CHNCXR_0001_0.png` also show the true label. Use original files: on one test image, re-saving as compressed WebP
moved DINOv2's P(TB) from 0.44 to 0.04. Without internet the app works once every encoder has been downloaded.