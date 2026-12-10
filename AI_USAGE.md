# AI usage log

The handout requires disclosure. One line per piece of code or text an AI tool helped write, and how we checked it.

| Date | Tool | What it helped with | How we checked it |
|---|---|---|---|
| 2026-12-08 | Claude (Claude Code) | Project scaffold: data prep, dedup, splits, masks, feature extraction, probes, shortcut trap, INLP, metrics, Kaggle notebook | Ran on synthetic data before real runs; TODO: note checks on real data |
| 2026-12-08 | Claude (Claude Code) | check_models, datasheet, annotation/kappa, ResNet-50 baseline, report script | Synthetic smoke tests; TODO: note checks on real data |
| 2026-12-09 | Claude (Claude Code) | NEPA extension: nepa_utils, mean/last pooling, sanity checks, check_models rewrite, pooling option in experiments, H1–H3 + long-format results in report, NEPA-CXR export script | Synthetic tests; NEPA weights load test (see commit message); TODO: real-data checks |
| 2026-12-10 | Claude (Claude Code) | Fixes after real Kaggle runs (data_path), annotation `human` agreement command, E2 figure layout, interim report draft, datasheet licenses | Ran on real Kaggle data (all stages succeeded, no tracebacks); report numbers checked against results/tables.md; licenses from the dataset pages (Kaggle TB to verify) |
| 2026-12-10 | Separate AI assistant | Filled all 1,000 artifact labels in annotations/sheet_A.csv and sheet_B.csv, and reviewed them | Not yet verified by a person; both students label the 100 shared images independently (annotations/human_check/) to measure human–human and human–AI agreement |
