# Are TB chest X-ray models reading the disease or the hospital?
## Final project report: JEPA and NEPA shortcut stress test

**Team:** Asif Ali Ansaree (Student B, Models & Methods), Ali Ahmad (Student A, Data & Evaluation) · **Date:** Mon 28 Dec 2026 · **Repo tag:** `v1.0-final`  
**Code:** github.com/asifaliansaree/embedding-prediction-tb-shortcuts · **Research prototype. Not for clinical use.**

---

### Abstract

A tuberculosis (TB) classifier can score well by recognising the hospital instead of the disease. We tested whether encoders trained by *embedding prediction* (I-JEPA, RadJEPA, NEPA) depend less on such shortcuts than DINO-based encoders (DINOv2, RAD-DINO) and a supervised ResNet-50. We used linear probes on frozen features, two leave-one-hospital-out folds, a hospital detector, a planted-marker trap, and removal of hospital information (INLP).

All encoders reach at least 0.94 AUROC on seen hospitals but lose 0.18 to 0.43 on an unseen one, and all identify the hospital almost perfectly. The training objective alone does not decide robustness: I-JEPA relies little on the planted marker, but NEPA and RadJEPA rely on it heavily. RAD-DINO is the most robust encoder in both the transfer test and the marker trap. Continuing NEPA's pre-training on chest X-rays reduced marker reliance slightly and did not improve transfer to the unseen hospital. Fine-tuning the last blocks of RAD-DINO improved transfer (0.82 to 0.89) but made it about 15 times more sensitive to a new shortcut. Showing the encoder only the lungs was the simplest change that helped at Shenzhen.

---

### 1. Question and contributions

**Question.** Do embedding-prediction encoders depend less on hospital-specific shortcuts for TB detection, and does removing hospital information help at an unseen hospital?

- **JEPA** (I-JEPA, RadJEPA) predicts the embeddings of masked image blocks.
- **NEPA** predicts the next patch embedding from the previous ones, in order, like a language model predicts the next word.
- **DINO** (DINOv2, RAD-DINO) learns by self-distillation between views of one image.

**What we did:**
1. Compared six frozen encoders, plus our own NEPA-CXR, with the same data, splits and probe. To our knowledge this is the first evaluation of NEPA for TB detection.
2. Built a controlled shortcut trap that measures how much a model relies on a planted marker.
3. Tested four possible fixes: INLP, lungs-only input, medical pre-training and partial fine-tuning.
4. Checked our own result for a preprocessing artefact: DINOv2's default crop hides about 90% of the marker, so we repeated its experiments without the crop.

**Hypotheses, fixed before the experiments:**
- **H1:** NEPA's marker sensitivity is closer to I-JEPA's than to DINOv2's.
- **H2:** the hospital is harder to read from NEPA than from DINOv2.
- **H3:** NEPA's TB AUROC may trail DINOv2's.

---

### 2. Data

| Source | Origin and license | not TB | TB | Used | Duplicates removed |
|---|---|---|---|---|---|
| Montgomery | USA (NLM), free for research with attribution | 80 | 58 | 138 | 0 |
| Shenzhen | China (NLM), free for research with attribution | 326 | 336 | 662 | 0 |
| TBX11K | China, several hospitals, CC BY 4.0 | 7,428 | 800 | 8,228 | 172 |
| Kaggle TB database | Mixed sources, no open license | 3,488 | 690 | **excluded** | 22 |

- **De-duplication.** A perceptual hash gave 3,722 candidate pairs. We confirmed each by pixel correlation, because the hash alone matched many different X-rays. 197 pairs were real duplicates and 194 images were removed.
- **Why one source is excluded.** In the Kaggle TB database, TB and normal images come from different places, so a model could separate them by source alone.
- **Prevalence.** Shenzhen has about 50% TB; the training pool has about 10%. This is one reason the hospital is a useful shortcut.

![Figure 1](../figures/report/f2_data.png)

*Figure 1. Images per hospital and label (left, log scale) and TB prevalence (right).*

**Splits** are frozen (`splits/splits.csv`, sha256 `c933a9260e39…`):
- **In-distribution:** 70/15/15 by patient, stratified by source and label.
- **Leave-one-hospital-out:** one hospital (Montgomery or Shenzhen) is never seen in training. Each fold gives a *seen-hospital* and an *unseen-hospital* AUROC.

**Lung masks.** Montgomery's masks are manual; the others come from torchxrayvision's PSPNet. Predicted and manual masks agree on Montgomery at Dice 0.870 ± 0.024, and we checked 30 masks by eye.

**Artifact labels.** 1,000 images were labelled for text markers, tubes or wires, black borders, rotation and quality. An AI assistant made these labels. Both students then labelled 100 shared images independently, without seeing the AI labels:

| Label | Student A vs B (κ) | A vs AI (κ) | B vs AI (κ) | Use |
|---|---|---|---|---|
| Text marker | 0.94 | 0.94 | 1.00 | Reliable |
| Tubes / wires | 0.91 | 0.83 | 0.91 | Reliable |
| Black border | 0.43 | 0.45 | 0.48 | With caution |
| Quality (1–3) | 0.56 | 0.56 | 0.49 | With caution |
| Rotated | 0.26 | 0.24 | 0.27 | Not used (too rare) |

The AI labels outside the shared 100 were not checked by a person.

![Figure 2](../figures/report/f3_examples.png)

*Figure 2. Top: a normal and a TB image from each hospital. Bottom: artifact types and the marker used in the shortcut trap.*

---

### 3. Methods

![Figure 3](../figures/report/f1_pipeline.png)

*Figure 3. Pipeline. Each frozen encoder runs once; the experiments are linear probes on the saved features.*

| | DINO | JEPA | NEPA | Supervised |
|---|---|---|---|---|
| **Natural images** | DINOv2 (ViT-B) | I-JEPA (ViT-H) | NEPA (ViT-B) | ResNet-50 |
| **Chest X-rays** | RAD-DINO (ViT-B, 518 px) | RadJEPA (ViT-B) | NEPA-CXR (ours) | |

**Probe.** Mean of the patch tokens, standardisation, then L2-regularised logistic regression with class-balanced weights. The regularisation strength and the decision threshold are chosen on validation images only. Every result is a mean ± SD over 3 seeds. The seeds change the training subsample, so the SD does not include uncertainty from the choice of test images.

**Numerical precision.** Our first RadJEPA run used half precision, which visibly distorted some of its features. We repeated all its frozen-feature experiments in full precision and report those results. The transfer scores changed by less than 0.004 AUROC and the marker gap at p = 0.9 stayed at 0.473, so rounding does not explain RadJEPA's weak transfer.

| Experiment | What it measures |
|---|---|
| **E1** Transfer | TB AUROC at seen and unseen hospitals |
| **E2** Hospital detector | Can a probe name the hospital? Balanced accuracy, chance 0.333 |
| **E3** Shortcut trap | A 24 px white square is added to a fraction *p* of TB training images. **Gap** = AUROC when the marker is on TB images minus AUROC when it is on normal images |
| **E4** INLP | Repeatedly remove the directions that reveal the hospital (15 rounds), then repeat E1 and E3 |
| **E5** Ablations | Lungs-only input, 10% of labels, NEPA pooling, partial fine-tuning |

**NEPA-CXR.** We continued NEPA's own pre-training for 30 epochs on 5,853 unlabelled training X-rays, using the authors' code (one T4 GPU, 46 minutes). No Shenzhen, validation or test image was used. Some Montgomery images were in this set, so we evaluate NEPA-CXR **only on the held-out-Shenzhen fold**.

**Partial fine-tuning.** We unfroze the last 2 blocks of RAD-DINO and RadJEPA and trained them with a linear head for 3 epochs (3 seeds).

**Heatmaps.** The probe is linear on the mean of the patch tokens, so its score splits *exactly* into one contribution per patch. This needs no gradient approximation.

---

### 4. Results

#### 4.1 E1: every encoder drops at an unseen hospital

| Encoder | Seen (Montgomery fold) | **Unseen Montgomery** | Seen (Shenzhen fold) | **Unseen Shenzhen** |
|---|---|---|---|---|
| ResNet-50 | 0.952 ± 0.001 | 0.518 ± 0.007 | 0.956 ± 0.003 | 0.645 ± 0.027 |
| DINOv2 | 0.967 ± 0.001 | 0.641 ± 0.033 | 0.964 ± 0.000 | 0.642 ± 0.009 |
| DINOv2, no crop | 0.982 ± 0.001 | 0.630 ± 0.015 | 0.983 ± 0.001 | 0.579 ± 0.021 |
| I-JEPA | 0.981 ± 0.001 | 0.641 ± 0.021 | 0.980 ± 0.002 | 0.700 ± 0.017 |
| NEPA | 0.983 ± 0.001 | 0.590 ± 0.002 | 0.979 ± 0.001 | 0.656 ± 0.015 |
| NEPA-CXR | n/a | n/a | 0.981 ± 0.001 | 0.619 ± 0.023 |
| RAD-DINO | 0.998 ± 0.000 | **0.704 ± 0.002** | 0.998 ± 0.000 | **0.817 ± 0.020** |
| RadJEPA | 0.945 ± 0.007 | 0.515 ± 0.018 | 0.939 ± 0.001 | 0.595 ± 0.006 |

- A seen-hospital score says little about a new hospital. DINOv2 without the crop scores *higher* at seen hospitals and *lower* at Shenzhen (−0.063, 95% bootstrap CI −0.103 to −0.022). The image edges it regains seem to carry hospital cues.
- An end-to-end ResNet-50 has the same problem: 0.994 ± 0.003 seen, 0.649 ± 0.041 at Shenzhen.
- **The threshold does not transfer either.** At Shenzhen, I-JEPA finds 97% of TB cases but correctly clears only 11% of normal images.

![Figure 4](../figures/report/f6_e1.png)

*Figure 4. E1: AUROC at seen hospitals (blue) and the unseen hospital (orange). Dotted line: chance.*

#### 4.2 E2: every encoder knows the hospital

Balanced accuracy is 0.987 to 0.999 on all images, and 0.962 to 1.000 when training on normal images only, so TB prevalence does not explain it. Knowing the hospital does not by itself predict poor transfer: RAD-DINO is among the best hospital detectors *and* the best at transfer. What matters is whether the TB probe *uses* that information.

#### 4.3 E3: reliance on a planted shortcut

| Encoder | p = 0 | p = 0.5 | **p = 0.9** | p = 1.0 | Marker visible to encoder |
|---|---|---|---|---|---|
| RAD-DINO | −0.002 | 0.003 | **0.013** | 0.018 | 97% |
| I-JEPA | 0.020 | 0.081 | **0.211** | 0.513 | 99% |
| ResNet-50 | 0.008 | 0.162 | 0.301 | 0.449 | 99% |
| NEPA-CXR | −0.011 | 0.093 | 0.357 | 0.707 | 99% |
| NEPA | −0.012 | 0.121 | 0.385 | 0.799 | 99% |
| DINOv2, no crop | 0.003 | 0.133 | 0.399 | 0.827 | 94% |
| RadJEPA | −0.026 | 0.167 | 0.473 | 0.679 | 99% |
| DINOv2 | 0.001 | 0.197 | 0.543 | 0.923 | **10%** |

![Figure 5](../figures/report/f17_e3.png)

*Figure 5. E3: shortcut gap as more TB training images carry the marker. Higher means more reliance on the marker.*

- **RAD-DINO almost ignores the marker**, even when every TB training image has it. It also uses larger input (518 px), so we cannot say whether its training method, its data or its resolution is the reason.
- **The embedding-prediction encoders do not behave alike.** I-JEPA is robust; NEPA and RadJEPA are not.
- **DINOv2's crop matters.** Its standard preprocessing cuts off 90% of the marker, yet its gap is the largest. With the whole image visible, the gap falls to 0.399, close to NEPA's. Part of DINOv2's apparent weakness therefore came from preprocessing. We do not have an explanation for why a nearly hidden marker has a stronger effect.

#### 4.4 NEPA hypotheses

| | Result | With DINOv2 no crop | Verdict |
|---|---|---|---|
| **H1** marker gap at p = 0.9 | NEPA 0.385, I-JEPA 0.211, DINOv2 0.543 | DINOv2 0.399: NEPA is almost the same | **Not supported** |
| **H2** hospital accuracy, normals only | NEPA 0.991, DINOv2 0.991 | DINOv2 1.000: NEPA 0.009 lower, both near the ceiling | **Not supported** |
| **H3** seen-hospital AUROC | NEPA 0.981, DINOv2 0.966 | DINOv2 0.983: equal | **NEPA does not trail** |

NEPA is a capable TB feature extractor but not a more robust one than DINOv2. How its tokens are pooled matters: using only the last token lowers unseen-hospital AUROC (0.49 and 0.40, against 0.59 and 0.66 for the mean) and raises the gap to 0.72.

#### 4.5 NEPA-CXR: medical pre-training alone was not enough

| Shenzhen fold | NEPA | NEPA-CXR |
|---|---|---|
| Unseen AUROC, full image | 0.656 ± 0.015 | 0.619 ± 0.023 |
| Unseen AUROC, lungs only | 0.708 ± 0.007 | 0.732 ± 0.002 |
| Shortcut gap, p = 0.9 | 0.385 ± 0.019 | 0.357 ± 0.021 |
| Shortcut gap, p = 1.0 | 0.799 ± 0.014 | 0.707 ± 0.009 |

![Figure 6](../figures/report/f16_nepa_cxr.png)

*Figure 6. NEPA before and after continued pre-training on chest X-rays.*

Transfer with the full image became slightly worse (−0.038, 95% bootstrap CI −0.063 to −0.012), while marker reliance fell at p = 0.5 and p = 1.0 (at p = 0.9 the change is close to its SD). The loss barely moved (−0.9992 to −0.9994): chest X-ray patches are so alike that the prediction task was nearly solved from the start and gave little signal to learn from. This is one pre-training run on 5,853 images; the CI covers the test images but not a different training run.

#### 4.6 What helps at an unseen hospital?

**Lungs-only input** (everything outside the lung mask removed), unseen-hospital AUROC:

| Encoder | Shenzhen: full → lungs | Montgomery: full → lungs |
|---|---|---|
| ResNet-50 | 0.645 → 0.793 | 0.518 → 0.621 |
| DINOv2 | 0.642 → 0.804 | 0.641 → 0.669 |
| DINOv2, no crop | 0.579 → 0.780 | 0.630 → 0.570 |
| I-JEPA | 0.700 → 0.849 | 0.641 → 0.597 |
| NEPA | 0.656 → 0.708 | 0.590 → 0.731 |
| NEPA-CXR | 0.619 → 0.732 | n/a |
| RAD-DINO | 0.817 → **0.872** | 0.704 → **0.737** |
| RadJEPA | 0.595 → 0.604 | 0.515 → 0.674 |

It helps every encoder at Shenzhen (clearly for all but RadJEPA) and 5 of 7 at Montgomery, so cues outside the lungs cause part of the drop. The cost is up to 0.11 AUROC at seen hospitals. On Montgomery the threshold fails: most encoders detect only 10 to 20% of TB cases.

**INLP** did not solve the problem. After 15 rounds the hospital was still identified with 0.80 to 0.97 accuracy. Unseen-hospital AUROC changed by −0.07 to +0.11 with no consistent direction. At p = 0.9 the marker gap became *larger* for every encoder (RadJEPA's change is within its SD). Removing one known shortcut does not protect against a new one.

![Figure 7](../figures/report/f8_inlp.png)

*Figure 7. E4: hospital accuracy (left) and unseen-hospital AUROC (middle, right) as hospital directions are removed.*

**Partial fine-tuning is a trade-off:**

| | Unseen Shenzhen AUROC | Seen AUROC | Shortcut gap, p = 0.9 |
|---|---|---|---|
| RAD-DINO frozen | 0.817 ± 0.020 | 0.998 ± 0.000 | 0.013 ± 0.001 |
| RAD-DINO, last 2 blocks tuned | **0.886 ± 0.027** | 0.990 ± 0.001 | **0.205 ± 0.114** |
| RadJEPA frozen | 0.595 ± 0.006 | 0.939 ± 0.001 | 0.473 ± 0.036 |
| RadJEPA, last 2 blocks tuned | 0.551 ± 0.021 | 0.820 ± 0.010 | 0.842 ± 0.018 |

![Figure 8](../figures/report/f15_finetune.png)

*Figure 8. Frozen probe against fine-tuning of the last two blocks.*

- Tuned RAD-DINO gives our best unseen-hospital result, and all 3 tuned seeds (0.861 to 0.914) beat all 3 frozen seeds (0.801 to 0.839).
- The same training makes RAD-DINO learn the planted marker that its frozen features ignored. The size varies a lot between seeds (0.08 to 0.29).
- RadJEPA's tuned model is worse even at seen hospitals. Its best epoch was always the last one, so it was probably under-trained; we do not draw conclusions from it about fine-tuning RadJEPA.

**10% of labels** costs 0.02 to 0.07 AUROC at seen hospitals. Changes at unseen hospitals are mostly within seed variation.

---

### 5. Failure analysis

#### 5.1 Where is the evidence?

![Figure 9](../figures/heatmaps_examples.png)

*Figure 9. Exact patch contributions on clean test images. Red: towards TB; blue: against TB.*

![Figure 10](../figures/heatmaps_inlung.png)

*Figure 10. Share of the evidence inside the lungs. Black line: the share expected if evidence were spread evenly (the lungs' share of the image). 300 test images.*

Evidence is **not concentrated in the lungs** for any encoder. DINOv2 is slightly above the even-spread level (0.44 against 0.40), partly because its crop zooms in; the others are at it or below (RadJEPA 0.23 against 0.31). The heatmaps often highlight borders, corners and text. This agrees with the gain from lungs-only input. One limit: a patch token also contains information from other patches, so position in the map is only approximately position in the image.

On marked images, probes from the trap put 16 times more evidence on the marker than its area would predict for RadJEPA, about 10 times for NEPA and 9 for NEPA-CXR, but less than 1 for I-JEPA and RAD-DINO. This matches the E3 ranking for these encoders.

#### 5.2 Errors by artifact

![Figure 11](../figures/error_by_artifact.png)

*Figure 11. False positives among non-TB test images from seen hospitals, with and without each artifact.*

- Non-TB images **with a text marker** are far more often called TB (DINOv2 65% against 4%; RAD-DINO 31% against 0.2%).
- **This cannot be read as an effect of the text itself.** Of the 16 different non-TB images with a marker, 15 come from Montgomery or Shenzhen, where every labelled image has one. The marker and the hospital are inseparable here, and those hospitals have more TB. The result fits a hospital shortcut, and the planted-marker trap (E3), where we control the marker, is the proper test.
- **Black borders** show the same pattern and the same limit. Within TBX11K alone there are only 15 such images, and the effect appears for some encoders only.
- **Tubes, wires and low quality** show no clear increase in false positives.

**TBX11K subgroups:** "sick but not TB" images have a higher error than healthy ones for all encoders (for example RadJEPA 9.2% against 2.9%), though the difference is negligible for I-JEPA. Between 4% (RAD-DINO) and 18% (ResNet-50) of TBX11K TB cases are missed.

#### 5.3 Hardest cases

![Figure 12](../figures/hardest20_shenzhen.png)

*Figure 12. The 20 hardest images when Shenzhen is unseen, by mean log loss over all encoders.*

All 20 are **normal Shenzhen X-rays called TB**, with a mean predicted probability of 0.75 to 0.97, and each is wrong for at least 6 of the 8 encoder variants. They look unremarkable to us (we are not radiologists). Failing on the same images, in the same direction, points to a shared hospital cue. On the Montgomery fold the errors go both ways: 9 false positives and 11 missed TB cases.

#### 5.4 Calibration

![Figure 13](../figures/report/f13_reliability.png)

*Figure 13. Reliability at the unseen hospital for the six original encoders. Points far from the diagonal are badly calibrated.*

Probabilities do not transfer. Calibration error (ECE) at the unseen hospitals is 0.15 to 0.43 on full images. Lungs-only input lowers it at Shenzhen for every encoder (RAD-DINO 0.145 to 0.076).

---

### 6. Prototype

`app.py` is a Gradio demo that runs on a laptop. The user picks an encoder and uploads an X-ray. It shows:
- P(TB) with the range over 3 probes and the validation threshold;
- the exact heatmap;
- a **shortcut test** that adds a marker of any size, corner or brightness and shows how a normal probe and a trap-trained probe react.

Other tabs explore the results in this report: every experiment, any two encoders side by side, and a threshold slider that counts missed cases and false alarms at the unseen hospital.

Its probes never saw Shenzhen images, so a Shenzhen X-ray shows real unseen-hospital behaviour. The page carries a "Not for clinical use" banner. The displayed range covers only the 3 probes; as Section 5.4 shows, it is not a reliable measure of uncertainty at a new hospital.

---

### 7. Discussion

1. **The training objective is not enough.** Two JEPA models and one NEPA model gave three different answers. Data, size and resolution differ between the encoders too, so we compare *these encoders*, not training methods in general.
2. **Validation at seen hospitals is misleading.** The unseen-hospital score is the one that matters, and it was 0.18 to 0.43 lower.
3. **Good transfer and shortcut resistance are different properties.** Fine-tuning RAD-DINO improved one and damaged the other. Reporting only the first would have hidden the risk.
4. **Removing what is irrelevant from the input worked better than removing it from the features.** Lungs-only input beat INLP in most cases, at no training cost.
5. **Preprocessing can fake a finding.** Without checking what each encoder sees, we would have overstated the difference between DINOv2 and NEPA.

**Recommendation.** For a new hospital, start from RAD-DINO, mask everything outside the lungs, and check the threshold on local images. We did not test fine-tuning and lungs-only input together.

---

### 8. Limitations

- Only two unseen hospitals. Montgomery has 138 images, so its results are noisy.
- Three seeds per result. We treat differences smaller than one SD as unclear.
- The encoders differ in size (I-JEPA is ViT-H), resolution (RAD-DINO 518 px) and training data.
- One marker type, size and position was tested.
- Fine-tuning differs from the frozen probe in more than the unfrozen blocks: its head is trained by gradient descent for 3 epochs on unstandardised features.
- NEPA's features are dominated by one component (99% of the variance). RadJEPA's input normalisation is not documented; we assumed ImageNet values.
- Public datasets may overlap with the encoders' pre-training data (RAD-DINO and RadJEPA were trained on large chest X-ray collections). We did not check this.
- Most artifact labels were made by an AI and not checked by a person. Lung masks for Shenzhen and TBX11K are predicted.
- No radiologist reviewed the images.

---

### 9. Conclusion

Frozen encoders do learn TB, but every one of them also learns the hospital, and that costs 0.18 to 0.43 AUROC at a new one. Embedding prediction is not a general cure: I-JEPA resists the planted shortcut, while NEPA and RadJEPA do not. RAD-DINO was the most robust, and lungs-only input the simplest improvement at Shenzhen. A TB model should be judged on unseen hospitals *and* on a controlled shortcut test, because our best model on the first test lost much of its resistance on the second.

---

### 10. Reproducibility, ethics and AI use

- **Code and runs.** All computation ran on Kaggle; the README links every public notebook. Splits, results, figures and probes are in the repository. Tables come from `results/tables.md`; extra statistics from `src/final_stats.py`.
- **Ethics.** All datasets are public and de-identified. The prototype must not be used for diagnosis.
- **AI use.** Claude Code wrote most of the code and drafted this report; another AI assistant made the artifact labels. `AI_USAGE.md` lists each use and how it was checked. The authors are responsible for the content.

### References

1. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193, 2023.
2. Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.* CVPR 2023.
3. NEPA: code github.com/SihanXU/nepa; weights huggingface.co/SixAILab/nepa-base-patch14-224.
4. Pérez-García et al. *RAD-DINO: Exploring Scalable Medical Image Encoders Beyond Text Supervision.* arXiv:2401.10815, 2024.
5. RadJEPA: weights huggingface.co/AIDElab-IITBombay/RadJEPA.
6. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
7. Ravfogel et al. *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection.* ACL 2020.
8. Jaeger et al. *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases.* Quantitative Imaging in Medicine and Surgery, 2014.
9. Liu et al. *Rethinking Computer-Aided Tuberculosis Diagnosis* (TBX11K). CVPR 2020.
10. Rahman et al. *Reliable Tuberculosis Detection Using Chest X-Ray With Deep Learning, Segmentation and Visualization.* IEEE Access, 2020.
11. Zech et al. *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs.* PLOS Medicine, 2018.
12. Cohen et al. *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL 2022.
