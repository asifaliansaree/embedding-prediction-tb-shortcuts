# AI usage log

The handout requires disclosure. One line per piece of code or text an AI tool helped write, and how we checked it.

| Date | Tool | What it helped with | How we checked it |
|---|---|---|---|
| 2026-12-08 | Claude (Claude Code) | Project scaffold: data prep, dedup, splits, masks, feature extraction, probes, shortcut trap, INLP, metrics, Kaggle notebook | Ran on synthetic data first, then on the real Kaggle data (all stages ran; counts, Dice and sanity checks reviewed by us) |
| 2026-12-08 | Claude (Claude Code) | check_models, datasheet, annotation/kappa, ResNet-50 baseline, report script | Synthetic smoke tests, then real Kaggle runs; report numbers recomputed from results/*.csv |
| 2026-12-09 | Claude (Claude Code) | NEPA extension: nepa_utils, mean/last pooling, sanity checks, check_models rewrite, pooling option in experiments, H1–H3 + long-format results in report, NEPA-CXR export script | Synthetic tests; NEPA load test on real CXRs passed (models.md); NEPA features extracted and sanity-checked on Kaggle |
| 2026-12-10 | Claude (Claude Code) | Fixes after real Kaggle runs (data_path), annotation `human` agreement command, E2 figure layout, interim report draft, datasheet licenses | Ran on real Kaggle data (all stages succeeded, no tracebacks); report numbers checked against results/tables.md; licenses from the dataset pages |
| 2026-12-10 | Separate AI assistant | Filled all 1,000 artifact labels in annotations/sheet_A.csv and sheet_B.csv, and reviewed them | Both students labelled the 100 shared images blind (annotations/human_check/); human–human and human–AI κ in agreement.md; the 1,000 AI labels outside the shared 100 are not person-verified |
| 2026-12-12 | Claude (Claude Code) | `annotation.py human` / `adjudicate` commands, report section 2.5, `report_figures.py` (16 report figures), PDF export | Agreement and conflicts checked by both students during adjudication; figures and report numbers checked against results/*.csv |
| 2026-12-12 | Claude (Claude Code) | NEPA-CXR (S1): export/train/curve commands in nepa_pretrain_cxr.py, auto-finding the trained weights, Shenzhen-fold-only evaluation, notebook cells | Leak check on the real splits (5,853 train images, none from Shenzhen/val/test); 2-step CPU training run with the authors' run_nepa.py on test images, then extraction from the trained weights (sanity OK) |
