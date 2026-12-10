# Encoders

Recorded from the Kaggle runs of `src/check_models.py` on 9 Dec 2026. Those runs were interactive (not saved
versions), so the file was rebuilt from the printed output; the values below are copied unchanged.
Licenses marked "(verify)" were filled from the model cards afterwards.

| model | id | family | pretrain | params_M | input_res | embed_dim | n_patch_tokens | pooling | extra_pools | attention | sec_per_image | status (random-noise test) | license |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50 | resnet50.a1_in1k | supervised | natural | 23.5 | 224x224 | 2048 |  | avgpool |  | n/a (CNN) | 0.07 | SANITY FAIL (noise input; OK on real CXRs, see below) | Apache-2.0 (verify) |
| dinov2 | facebook/dinov2-base | DINO | natural | 86.6 | 224x224 | 768 | 256 | mean of patch tokens | cls | bidirectional | 0.052 | OK | Apache-2.0 (verify) |
| ijepa | facebook/ijepa_vith14_1k | JEPA | natural | 630.8 | 224x224 | 1280 | 256 | mean of patch tokens |  | bidirectional | 0.03 | OK | CC BY-NC 4.0 (verify) |
| nepa | SixAILab/nepa-base-patch14-224 | NEPA | natural | 85.5 | 224x224 | 768 | 256 | mean of patch tokens | last | causal | 0.067 | OK | Apache-2.0 (HF card) |
| raddino | microsoft/rad-dino | DINO | medical | 86.6 | 518x518 | 768 | 1369 | mean of patch tokens | cls | bidirectional | 0.049 | OK | MSRLA (verify) |
| radjepa | AIDElab-IITBombay/RadJEPA | JEPA | medical | 85.7 | 224x224 | 768 | 256 | mean of patch tokens |  | bidirectional | 0.015 | SANITY FAIL (noise input; OK on real CXRs, see below) | Apache-2.0 (HF card) |
| nepa_cxr |  | NEPA | medical |  |  |  |  |  |  |  |  | not run (stretch S1) |  |

## Re-check on real chest X-rays (8 Shenzhen images, 9 Dec)
- The first test fed random noise. ResNet-50 and RadJEPA failed only the "dead dimension" rule on noise.
- On 8 real CXRs: ResNet-50 had 81 constant dimensions out of 2,048 and RadJEPA 17 out of 768, with no NaN and
  clear variation between images. These dimensions are dropped by standardisation in the probe; judged harmless.
- **NEPA load test: passed** on real CXRs: output 768-d, no NaN, no dead dimensions, rel. variation 0.074.
  Its top principal component explains 99% of the variance (raw cosine ~0.998 between images): a large shared
  offset, not collapse, since the probe standardises features. Recorded as a limitation.

Notes: sizes differ (ViT-B vs ViT-H for I-JEPA): a limitation. Main feature = mean of patch tokens for every ViT.
NEPA runs in its pretraining mode (causal attention), fp32. Every full extraction ran the same sanity check and passed.
