# Datasheet

## Sources

| source | origin | license | known issues |
|---|---|---|---|
| montgomery | USA (Montgomery County, MD) | Public, free for research; NLM asks for attribution and citation of Jaeger et al. 2014 | small (138); has manual lung masks |
| shenzhen | China (Shenzhen No.3 Hospital) | Public, free for research; NLM asks for attribution and citation of Jaeger et al. 2014 | ~50% TB, much higher than the training pool |
| tbx11k | China (multiple hospitals) | CC BY 4.0 (Nankai University) | has healthy / sick-not-TB / TB; sick counted as label 0 |
| kaggle_tb | mixed sources | "Data files © Original Authors" (Kaggle; no open license). Authors per the paper: Rahman, Khandakar, Chowdhury et al., IEEE Access 2020. Excluded from training | TB and Normal from different sources → confounded; excluded from training |

## Counts before de-duplication

| source | not TB | TB | total |
|---|---|---|---|
| kaggle_tb | 3500 | 700 | 4200 |
| montgomery | 80 | 58 | 138 |
| shenzhen | 326 | 336 | 662 |
| tbx11k | 7600 | 800 | 8400 |

## Counts after de-duplication

| source | not TB | TB | total |
|---|---|---|---|
| kaggle_tb | 3488 | 690 | 4178 |
| montgomery | 80 | 58 | 138 |
| shenzhen | 326 | 336 | 662 |
| tbx11k | 7428 | 800 | 8228 |

## De-duplication

pHash, Hamming distance ≤ 4 to find candidate pairs, each confirmed by pixel correlation (3,722 candidates → 197 confirmed). Removed 194 images in total.

| source | duplicates removed | in label-conflict groups |
|---|---|---|
| kaggle_tb | 22 | 0 |
| montgomery | 0 | 0 |
| shenzhen | 0 | 0 |
| tbx11k | 172 | 0 |

## TBX11K subclasses (counts before de-duplication)

| subclass | n |
|---|---|
| health | 3800 |
| sick | 3800 |
| tb | 800 |

## split_indist

| source | exclude | test | train | val |
|---|---|---|---|---|
| kaggle_tb | 4178 | 0 | 0 | 0 |
| montgomery | 0 | 21 | 96 | 21 |
| shenzhen | 0 | 100 | 462 | 100 |
| tbx11k | 0 | 1235 | 5757 | 1236 |

## split_loho_montgomery

| source | exclude | test_id | test_ood | train | val |
|---|---|---|---|---|---|
| kaggle_tb | 4178 | 0 | 0 | 0 | 0 |
| montgomery | 0 | 0 | 138 | 0 | 0 |
| shenzhen | 0 | 100 | 0 | 462 | 100 |
| tbx11k | 0 | 1235 | 0 | 5757 | 1236 |

## split_loho_shenzhen

| source | exclude | test_id | test_ood | train | val |
|---|---|---|---|---|---|
| kaggle_tb | 4178 | 0 | 0 | 0 | 0 |
| montgomery | 0 | 21 | 0 | 96 | 21 |
| shenzhen | 0 | 0 | 662 | 0 | 0 |
| tbx11k | 0 | 1235 | 0 | 5757 | 1236 |
