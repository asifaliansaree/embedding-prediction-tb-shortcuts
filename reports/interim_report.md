# Are TB chest X-ray models reading the disease or the hospital?
## Interim progress report — JEPA and NEPA shortcut stress test

**Team:** Student A (Data & Evaluation), Student B (Models & Methods) · **Date:** Mon 14 Dec 2026 · **Repo tag:** `v0.1-interim`
**Research prototype. Not for clinical use.**

---

### 1. Summary

We ask whether embedding-prediction encoders (JEPA: masked-block prediction; NEPA: autoregressive next-embedding prediction) depend less on hospital-specific shortcuts than DINO-based and supervised encoders for TB detection, and whether removing site information helps at an unseen hospital. To our knowledge, this is the first evaluation of NEPA for TB detection and the first test of its shortcut robustness.

Status: the planned Week-1 work is done, and Week 2 is ahead of schedule. Data are curated and de-duplicated, splits are frozen, the ResNet-50 baseline has been run, and features from **all six encoders** (not only the required three) have been extracted for clean, marked and lungs-only images. Preliminary E1–E5 results exist for all six encoders with 3 seeds each.

Headline so far:
- Every encoder loses **0.18–0.43 AUROC** at an unseen hospital, and every encoder identifies the hospital from its features at **≥ 0.96 balanced accuracy** (chance 0.33).
- In the shortcut trap, **I-JEPA relies on the marker much less than DINOv2** (gap 0.21 vs 0.54 at p = 90%). **NEPA falls in between** (0.39), so H1 is not supported. RadJEPA is not more robust than ResNet-50.
- **Lungs-only input** gives the largest unseen-hospital gain (Shenzhen: up to +0.15 AUROC). INLP site removal lowers hospital accuracy only partly and does not protect against a new shortcut.

---

### 2. Data

#### 2.1 Sources

| Source | Origin | License | Notes |
|---|---|---|---|
| Montgomery | USA, Montgomery County MD (NLM) | Public, free for research; NLM asks for attribution and citation of Jaeger et al. 2014 | 138 images, manual lung masks |
| Shenzhen | China, Shenzhen No.3 People's Hospital (NLM) | Public, free for research; NLM asks for attribution and citation of Jaeger et al. 2014 | 662 images, ~50% TB |
| TBX11K | China, multiple hospitals | CC BY 4.0 (Nankai University) | healthy / sick-not-TB / TB; "sick" counted as not-TB |
| Kaggle TB database | mixed sources | "Data files © Original Authors" (Kaggle; no open license). Authors per the paper: Rahman, Khandakar, Chowdhury et al., IEEE Access 2020. Excluded from training | TB and Normal from different sources (confounded): **excluded from training** |

#### 2.2 Counts and de-duplication

| Source | not TB | TB | Total (after dedup) | Duplicates removed |
|---|---|---|---|---|
| Montgomery | 80 | 58 | 138 | 0 |
| Shenzhen | 326 | 336 | 662 | 0 |
| TBX11K | 7,428 | 800 | 8,228 | 172 |
| Kaggle TB (excluded) | 3,488 | 690 | 4,178 | 22 |
| **Total** | | | **13,206** | **194** |

**De-duplication:** we hashed every image with a perceptual hash (pHash), using Hamming distance ≤ 4 to find candidate pairs. We then confirmed each candidate pair by pixel correlation on the resized images. Of 3,722 candidate pairs, 197 were confirmed duplicates; we removed 194 images, and no duplicate group had conflicting labels.

**Confound check:** In the Kaggle TB database, TB and Normal come from different sources, so a model could separate them by source alone. We therefore never train or evaluate on it. Shenzhen has about 50% TB prevalence, while the training pool has about 10%. This affects threshold-dependent metrics (sensitivity, specificity, ECE), but not AUROC.

![Figure 1](../figures/report/f2_data.png)

*Figure 1. Images per hospital and label after de-duplication (left, log scale) and TB prevalence (right). Prevalence differs strongly between hospitals, which is why hospital identity is a possible shortcut.*

#### 2.3 Frozen splits

`splits/splits.csv` is committed (sha256 `c933a9260e39…cb666`, in `splits/splits.sha256`) and never regenerated.

- **`split_indist`**: 70/15/15 by patient, stratified per source × label.
- **Leave-one-hospital-out (LOHO)**: in fold `split_loho_<h>`, hospital *h* is `test_ood` (unseen). The other sources keep train/val, and their test part becomes `test_id` (seen). One fold therefore gives both same-hospital and unseen-hospital AUROC. We use two folds, held-out **Montgomery** and held-out **Shenzhen**. TBX11K is too large to hold out without losing most of the training data.

| Source (in-distribution split) | train | val | test |
|---|---|---|---|
| Montgomery | 96 | 21 | 21 |
| Shenzhen | 462 | 100 | 100 |
| TBX11K | 5,757 | 1,236 | 1,235 |

#### 2.4 Lung masks

We use Montgomery's manual lung masks, and torchxrayvision's pretrained PSPNet lung segmenter for the other sources. On Montgomery, the predicted masks agree with the manual ones at **Dice 0.870 ± 0.024**. We checked 30 masks by eye (10 per source); all covered both lungs without leaking outside them.

#### 2.5 Artifact annotation

We sampled 1,000 training-source images, stratified by source × label: 550 per sheet, with 100 shared between the sheets. Each image is labelled for `text_marker`, `tubes_wires`, `black_border`, `rotated` (0/1) and `quality` (1 = poor to 3 = good).

**How the labels were made (disclosed in `AI_USAGE.md`):** an AI assistant filled in all 1,000 images, and a second AI pass reviewed them. Because the same tool filled both sheets, their agreement on the shared 100 (κ = 1.0 on every column) measures the tool's consistency, not inter-rater agreement, so we do not report it as such.

**Human check:** each student then labelled the 100 shared images independently, without seeing the AI labels or each other's sheet (`annotations/human_check/`, `python src/annotation.py human`). Human B's first sheet had labels in folder order rather than row order (κ ≈ 0 against everyone); B relabelled by image ID and only the corrected sheet is used. Quality uses quadratic-weighted κ.

| Column | A vs B: κ / agreement | A vs AI | B vs AI | Use |
|---|---|---|---|---|
| Text marker | 0.94 / 99% | 0.94 / 99% | 1.00 / 100% | AI labels used on all 1,000 |
| Tubes / wires | 0.91 / 97% | 0.83 / 94% | 0.91 / 97% | AI labels used on all 1,000 |
| Black border | 0.43 / 83% | 0.45 / 90% | 0.48 / 85% | Used with caution (moderate) |
| Rotated | 0.26 / 91% | 0.24 / 94% | 0.27 / 95% | Not used (rare, 1–7%; κ unreliable) |
| Quality (1–3) | 0.56 / 67% | 0.56 / 78% | 0.49 / 67% | Used with caution (moderate) |

The AI agrees with each human about as well as the two humans agree with each other, so for text markers and tubes/wires we treat the AI labels as human-level. Black border disagreements are mostly about whether a white strip or visible film edge counts; quality disagreements are mostly 2 vs 3. Both rules will be written down more precisely for the final report.
**Adjudication:** 63 column-level conflicts between A and B (quality 33, black border 17, rotated 9, tubes 3, text 1) are listed in `annotations/human_check/conflicts.csv`; each is settled by discussion, falling back to the majority of A, B and AI (median for quality). All 63 were decided by discussion: 57 agreed with the majority rule, and the other 6 were all black border, where we kept B's "border" call against A and AI. Final labels are in `final_shared100.csv`; the raw human sheets are kept unchanged and κ above is computed before adjudication.

![Figure 2](../figures/report/f4_agreement.png)

*Figure 2. Agreement on the 100 shared images before adjudication. Text markers and tubes are reliable; black border and quality are moderate; rotated is too rare for κ to be meaningful.*

**Artifact frequencies per group** (AI labels, 1,000 images):

| Group | n | Text marker | Tubes / wires | Black border | Mean quality |
|---|---|---|---|---|---|
| Montgomery | 15 | 100% | 0% | 73% | 2.60 |
| Shenzhen | 73 | 100% | 5% | 1% | 2.99 |
| TBX11K healthy | 425 | 0% | 14% | 1% | 3.00 |
| TBX11K sick, not TB | 398 | 5% | 29% | 13% | 2.37 |
| TBX11K TB | 89 | 13% | 7% | 18% | 2.96 |

Text markers alone separate Montgomery and Shenzhen from healthy TBX11K, which is consistent with E2 (hospital identified at ≥ 0.96). "Sick, not TB" images (labelled not-TB) have lower quality and more devices: a confound to watch in the error analysis. `rotated` is too rare (about 1%) to analyse.

![Figure 3](../figures/report/f3_examples.png)

*Figure 3. Top: one normal and one TB image from each hospital. Bottom: examples of each artifact type (adjudicated labels) and the E3 marker trap, the same image without and with the 24 px square (red box).*

---

### 3. Proposed architecture

**Frozen encoder + linear probe.** Each encoder runs once over all images, and its features are saved to disk (one `.npy` per encoder and variant). The main pooling is the mean of the patch tokens. A logistic-regression probe then runs on those saved features:
- standardisation, then L2-regularised logistic regression;
- binary cross-entropy (logistic) loss, with class-balanced weights;
- C chosen on the validation split;
- the decision threshold chosen on validation;
- 3 seeds for every result.

**Encoder design: a 2×2 grid plus the NEPA extension.**

| | DINO (self-distillation) | JEPA (masked-block embedding prediction) | NEPA (autoregressive embedding prediction) |
|---|---|---|---|
| **Natural images** | DINOv2 | I-JEPA (ViT-H) | NEPA ViT-B/14 (ImageNet-1K) |
| **Chest X-rays** | RAD-DINO | RadJEPA | NEPA-CXR (stretch S1) |

Supervised baseline: **ResNet-50** (ImageNet).

NEPA's fair comparisons are DINOv2 and I-JEPA, which were also pretrained on natural images only. Without stretch S1, we do not compare NEPA with RAD-DINO or RadJEPA.

**NEPA load test:** passed on 9 Dec, using the authors' code, transformers 4.56.2 and real chest X-rays as input. The outputs have the expected shape, with no NaN and no constant dimensions. All encoders are recorded in `models.md`.

Every feature extraction runs a sanity check for NaN, dead dimensions and collapse. On real CXRs, NEPA's first principal component explains 99% of the variance; we record this as a limitation.

![Figure 4](../figures/report/f1_pipeline.png)

*Figure 4. Pipeline. Each frozen encoder is run once and its pooled features are saved; all experiments are linear probes on those features.*

---

### 4. Baseline: ResNet-50 fine-tuned end-to-end

We trained the baseline on the held-out-Shenzhen fold for 8 epochs, with BCE loss, over 3 seeds.

| Seed | Same hospital AUROC | Unseen hospital (Shenzhen) AUROC |
|---|---|---|
| 0 | 0.997 | 0.647 |
| 1 | 0.995 | 0.610 |
| 2 | 0.990 | 0.691 |
| **Mean ± SD** | **0.994 ± 0.003** | **0.649 ± 0.041** |

The drop is **≈ 0.35 AUROC**. On Shenzhen at the validation threshold, sensitivity is about 0.98 but specificity is only about 0.07, and ECE is 0.42 versus 0.02 in-distribution. Fine-tuning end-to-end does no better at the unseen hospital than a frozen ResNet-50 probe (0.645).

![Figure 5](../figures/report/f5_baseline.png)

*Figure 5. Baseline: end-to-end ResNet-50, held-out Shenzhen fold, 3 seeds. Near-perfect at seen hospitals, about 0.65 at the unseen one.*

---

### 5. Preliminary results (all six encoders, mean ± SD over 3 seeds)

#### 5.1 E1: TB detection, seen vs unseen hospital (clean images, all labels)

| Encoder | ID AUROC (Montgomery fold) | **OOD AUROC (Montgomery)** | ID AUROC (Shenzhen fold) | **OOD AUROC (Shenzhen)** |
|---|---|---|---|---|
| ResNet-50 | 0.952 ± 0.001 | 0.518 ± 0.007 | 0.956 ± 0.003 | 0.645 ± 0.027 |
| DINOv2 | 0.967 ± 0.001 | 0.641 ± 0.033 | 0.964 ± 0.000 | 0.642 ± 0.009 |
| I-JEPA | 0.981 ± 0.001 | 0.641 ± 0.021 | 0.980 ± 0.002 | 0.700 ± 0.017 |
| NEPA (mean) | 0.983 ± 0.001 | 0.590 ± 0.002 | 0.979 ± 0.001 | 0.656 ± 0.015 |
| RAD-DINO | 0.998 ± 0.000 | **0.704 ± 0.002** | 0.998 ± 0.000 | **0.817 ± 0.020** |
| RadJEPA | 0.945 ± 0.007 | 0.516 ± 0.019 | 0.939 ± 0.001 | 0.594 ± 0.005 |

Every encoder scores ≥ 0.94 on seen hospitals and drops by 0.18–0.43 at an unseen one. RAD-DINO transfers best, and I-JEPA is the best encoder pretrained on natural images.

![Figure 6](../figures/report/f6_e1.png)

*Figure 6. E1: TB AUROC at seen hospitals (blue) and at the unseen hospital (orange), for both leave-one-hospital-out folds. Error bars: SD over 3 seeds; dotted line: chance.*

#### 5.2 E2: hospital detector (balanced accuracy over 3 sites, chance 0.333)

| Encoder | All images | Normal images only |
|---|---|---|
| ResNet-50 | 0.987 ± 0.003 | 0.981 ± 0.004 |
| DINOv2 | 0.992 ± 0.002 | 0.991 ± 0.016 |
| I-JEPA | 0.998 ± 0.000 | 1.000 ± 0.000 |
| NEPA | 0.994 ± 0.000 | 0.991 ± 0.000 |
| RAD-DINO | 0.999 ± 0.000 | 1.000 ± 0.000 |
| RadJEPA | 0.990 ± 0.002 | 0.962 ± 0.004 |

Every encoder encodes the hospital almost perfectly, even when trained on normal images only, so this is not explained by TB prevalence. Hospital information alone does not predict unseen-hospital performance: RAD-DINO is both the best hospital detector and the best at transfer.

![Figure 7](../figures/e2_site_accuracy.png)

*Figure 7. E2: a linear probe identifies the hospital from frozen features almost perfectly for every encoder, also when trained on normal images only.*

#### 5.3 E3: shortcut trap (first run, ahead of plan)

We stamp a 24 px white square in the bottom-left corner onto a fraction *p* of the TB training images. We then test on **aligned** images (marker on TB) and **flipped** images (marker on normal images only). The shortcut gap is AUROC(aligned) − AUROC(flipped).

| Encoder | p = 0 | p = 0.5 | p = 0.9 | p = 1.0 |
|---|---|---|---|---|
| ResNet-50 | 0.008 | 0.162 | 0.301 | 0.449 |
| DINOv2 | 0.001 | 0.197 | 0.543 | 0.923 |
| I-JEPA | 0.020 | 0.081 | **0.211** | 0.513 |
| NEPA (mean) | −0.012 | 0.121 | 0.385 | 0.799 |
| RAD-DINO | −0.002 | 0.003 | **0.013** | 0.018 |
| RadJEPA | −0.026 | 0.166 | 0.473 | 0.679 |

![Figure 8](../figures/e3_shortcut_gap.png)

*Figure 8. E3: shortcut gap (AUROC aligned − AUROC flipped) as the fraction p of marked TB training images grows. Higher means the probe relies more on the planted marker.*

#### 5.4 Early ablation results (E4, E5)

- **Lungs-only input (E5), unseen-hospital AUROC on Shenzhen:**

  | Encoder | Full image | Lungs only |
  |---|---|---|
  | ResNet-50 | 0.645 | 0.793 |
  | DINOv2 | 0.642 | 0.804 |
  | I-JEPA | 0.700 | 0.849 |
  | RAD-DINO | 0.817 | 0.872 |

  On Montgomery, AUROC rises for 5 of 6 encoders (I-JEPA falls, 0.641 → 0.597). Sensitivity falls to about 0.1 there, because the validation threshold does not transfer.
![Figure 9](../figures/report/f7_lungmask.png)

*Figure 9. E5 lungs-only: unseen-hospital AUROC on the full image vs the lungs-only image (everything outside the predicted lung mask removed).*

- **INLP site removal (E4):** 15 iterations lower hospital accuracy from about 1.0 to only 0.80–0.97. That changes unseen-hospital AUROC by −0.07 to +0.06. In E3, INLP makes the marker gap *larger* for every encoder. Removing hospital directions does not protect against a new shortcut, and it costs a little clean accuracy.
![Figure 10](../figures/report/f8_inlp.png)

*Figure 10. E4 INLP: hospital accuracy (left) and unseen-hospital TB AUROC (middle, right) as hospital directions are removed, mean over seeds.*

![Figure 11](../figures/report/f9_e3_inlp.png)

*Figure 11. E3 shortcut gap at p = 0.9 before and after INLP: removing hospital directions makes every encoder rely more on the marker.*

- **10% labels (E5):** same-hospital AUROC falls by 0.02–0.06. Unseen-hospital AUROC changes by −0.09 to +0.07, mostly within its seed variation (SD up to 0.08 with 10% labels).
![Figure 12](../figures/report/f10_labels.png)

*Figure 12. E5 label scarcity: TB AUROC with all vs 10% of the training labels, averaged over both folds.*

- **NEPA pooling (E5):** last-token pooling is much worse than mean pooling:
  - unseen-hospital AUROC is 0.49 / 0.40, versus 0.59 / 0.66 with mean pooling;
  - the E3 gap at p = 0.9 is 0.72, versus 0.39.

  The last token reacts strongly to the pasted marker even when the marker is unrelated to TB (gap −0.33 at p = 0).

![Figure 13](../figures/report/f11_nepa_pooling.png)

*Figure 13. E5 NEPA pooling: last-token pooling transfers worse (left) and picks up the marker faster (right) than mean pooling.*

#### 5.5 NEPA hypotheses (preliminary)

| | Hypothesis | Result |
|---|---|---|
| **H1** | NEPA's E3 sensitivity is closer to I-JEPA than to DINOv2 | NEPA 0.385 ± 0.019, I-JEPA 0.211 ± 0.015, DINOv2 0.543 ± 0.043 → NEPA sits midway, slightly closer to DINOv2: **not supported** |
| **H2** | NEPA's hospital accuracy is lower than DINOv2's | 0.991 vs 0.991: **not supported** |
| **H3** | NEPA's frozen-probe TB AUROC may trail DINOv2's | 0.981 vs 0.966: **NEPA does not trail** |

![Figure 14](../figures/report/f12_hypotheses.png)

*Figure 14. H1–H3: NEPA against DINOv2 and I-JEPA, the encoders pretrained on natural images only. Error bars: SD over 3 seeds.*

---

### 6. Plan for Week 2 and the final report

| Item | What it tests | Status |
|---|---|---|
| E3 shortcut trap | How much each encoder relies on a planted marker | Run; save 10 example images per set |
| E4 INLP | Whether removing hospital directions helps at an unseen hospital | Run; analyse per-iteration curves |
| E5 lungs-only | Whether cues outside the lungs drive the hospital drop | Run; fix the threshold issue (report AUROC and recalibrated thresholds) |
| E5 10% labels | Robustness when labels are scarce | Run |
| E5 frozen vs partly fine-tuned | Whether fine-tuning removes or adds shortcuts | **To do** |
| E5 NEPA pooling | Mean vs last token | Run |
| Failure analysis | Errors by artifact type (needs kappa and labels), Grad-CAM / attention heatmaps, in-lung energy, calibration, hardest cases | **To do** |
| Stretch S1: NEPA-CXR | Fills NEPA's medical-image cell | **Go/no-go on Wed 16 Dec:** go only if E1 and E2 are complete for all 6 encoders (they are) and Kaggle GPU hours remain (about 25 h left) |
| Prototype | Gradio demo tested on unseen-hospital images | **To do** |

![Figure 15](../figures/report/f14_timeline.png)

*Figure 15. Planned work from the interim to the final report (28 Dec). Orange: stretch goal S1, decided on 16 Dec.*

---

### 7. Limitations so far

- There are only two LOHO folds, and Montgomery has 138 images, so its OOD AUROC is noisy.
- The probe thresholds come from the seen hospitals and do not transfer to the unseen ones. Sensitivity, specificity and ECE at the unseen hospital partly reflect prevalence shift.
- NEPA's features are dominated by one principal component (99% of the variance). The mean-pooled probe still works, but this may limit what a linear probe can read.
- RadJEPA's input normalisation is not stated by its authors; we assumed ImageNet statistics.
- Three seeds per number: we read differences smaller than one SD as "no clear difference".

![Figure 16](../figures/report/f13_reliability.png)

*Figure 16. Calibration at the unseen hospital: reliability diagrams of the E1 probes (one per encoder and fold). Points far from the diagonal mean the predicted probabilities do not transfer.*

---

### Interim checklist

- [x] Progress report
- [x] Dataset documentation: sources, licenses, counts, duplicates, confound check
- [x] Artifact annotations (AI-made, disclosed) + human κ on the shared 100 (A–B κ 0.94 text, 0.91 tubes, 0.43 border, 0.56 quality)
- [x] Frozen evaluation splits committed
- [x] Proposed architecture, 2×2 design + NEPA extension, loss
- [x] ResNet-50 baseline code and results
- [x] Preliminary E1 and E2 for ≥ 3 encoders (all 6)
- [x] Planned ablations E3–E5, H1–H3, stretch S1 with go/no-go rule
- [x] NEPA load test passed and recorded in `models.md`
