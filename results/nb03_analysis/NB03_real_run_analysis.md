# Notebook 03, real Kaggle run (Step 3 pilot): analysis

Source: `step3_nb03_report.zip` uploaded by Utsho on 16 Dec 2026 (run created 2026-12-16T17:15Z, 118.2 min, pilot mode).
Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.3.0.
Per dataset: 100 victims (alpha 0.1 and 0.5, 50 each), 250 shadows (alpha 0.1/0.5/1.0), meta-models picked by 5-fold CV on shadows.
Per-victim errors rebuilt from `preds_*.npz` match `t1_proportions.csv` (order check passed).

## 1. Go/no-go (go_no_go.csv)

| dataset | verdict | t1_go | t2_go | t1_rel_reduction | t1_wilcoxon_p | t2_best | t2_best_auc | t2_best_ci_lo |
|---|---|---|---|---|---|---|---|---|
| cic | GO | True | True | 0.4242 | 1.4e-12 | Recon >=20 alpha0.1 | 0.9565 | 0.8867 |
| edge | GO | True | True | 0.3907 | 7.7e-12 | MITM >=20 alpha0.5 | 0.9404 | 0.8617 |
| unsw | GO | True | True | 0.4492 | 7.9e-13 | Shellcode >=20 alpha0.1 | 0.9048 | 0.8077 |

Verdict: **GO on all three datasets.** The T1 criterion alone is met with a wide margin, so the verdict does not rest on
the best-of-many T2 pick.

## 2. T1 class proportions, channel E (t1_proportions.csv)

| dataset | group | err | err_base | rel_reduction | wilcoxon_p | diff_ci_lo | diff_ci_hi |
|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.1138 | 0.1469 | 0.2254 | 4.1e-09 | -0.043 | -0.024 |
| cic | alpha0.5 | 0.0515 | 0.0894 | 0.4242 | 1.4e-12 | -0.0448 | -0.0311 |
| edge | alpha0.1 | 0.0493 | 0.0836 | 0.4101 | 3.6e-15 | -0.0378 | -0.0306 |
| edge | alpha0.5 | 0.0321 | 0.0527 | 0.3907 | 7.7e-12 | -0.0237 | -0.0173 |
| unsw | alpha0.1 | 0.0726 | 0.1137 | 0.3618 | 3.9e-10 | -0.0512 | -0.0316 |
| unsw | alpha0.5 | 0.0436 | 0.0792 | 0.4492 | 7.9e-13 | -0.0422 | -0.029 |

Relative error reduction vs the prior mean, all channels:

| dataset | group | n | E | Eref | Ms | E+Ms | M |
|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.148 | 0.225 | 0.285 | 0.228 | 0.267 | 0.93 |
| cic | alpha0.5 | 0.153 | 0.424 | 0.467 | 0.169 | 0.428 | 0.974 |
| edge | alpha0.1 | 0.011 | 0.41 | 0.382 | 0.261 | 0.497 | 0.988 |
| edge | alpha0.5 | -0.001 | 0.391 | 0.35 | 0.189 | 0.504 | 0.991 |
| unsw | alpha0.1 | 0.097 | 0.362 | 0.253 | 0.553 | 0.542 | 0.951 |
| unsw | alpha0.5 | 0.106 | 0.449 | 0.291 | 0.447 | 0.582 | 0.926 |

Paired per-victim comparisons between channels (Wilcoxon): `t1_channel_comparisons_paired.csv`.
- E vs n (size only): E better in 5 of 6 settings (p <= 2.3e-05); CIC alpha 0.1 p = 0.051.
- E vs Ms (sanitised model): E better in 3 (CIC alpha 0.5, Edge both), no difference in 2, Ms better in 1 (UNSW alpha 0.1).
- E+Ms vs Ms: adding phi to a sanitised model lowers the error in 4 of 6 settings (p <= 1.5e-05); no difference in 2.
- Eref vs E: phi on the public ref set leaks about as much (CIC, n.s.) or somewhat less (Edge, UNSW; p <= 0.014), but still
  cuts the prior error by 25 to 47%: explaining a fixed public set is not a defense.
- E+n vs E: n adds little (at most 3.7% lower error; p >= 0.024, none below 0.01).

## 3. T2 rare-class presence, channel E (t2_presence.csv, t2_explanation_holm.csv)

32 targets with at least 5 positive and 5 negative victims: 18 with p < 0.05, 8 after Holm correction, 16 with the
bootstrap CI above 0.5. Significant after Holm: CIC Recon and Spoofing, Edge MITM and Fingerprinting, UNSW Shellcode;
the top AUCs (0.90 to 0.96) are at the "at least 20 records" threshold. UNSW Analysis and Backdoor have raw p < 0.05 but
do not survive Holm (probably because they overlap with other UNSW attack classes). Not detectable from E: the rarest classes (CIC BruteForce 39
and Web 75 pool records, UNSW Worms 69): AUC 0.36 to 0.71, none significant after Holm.
Through `classes_` (Ms, E+Ms, M) presence of at least one record is near perfect, as H4 predicted.

## 4. T3 client size, channel E (t3_size.csv)

| dataset | group | median_ape_n | spearman | rel_reduction | wilcoxon_p | prior_median_ape_n |
|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.526 | 0.868 | 0.458 | 1.4e-05 | 0.805 |
| cic | alpha0.5 | 0.314 | 0.862 | 0.46 | 1.1e-07 | 0.556 |
| edge | alpha0.1 | 0.245 | 0.719 | 0.244 | 1.2e-04 | 0.376 |
| edge | alpha0.5 | 0.179 | 0.353 | 0.094 | 1.4e-01 | 0.209 |
| unsw | alpha0.1 | 0.385 | 0.693 | 0.335 | 2.3e-03 | 0.672 |
| unsw | alpha0.5 | 0.358 | 0.722 | 0.152 | 1.9e-01 | 0.414 |

Size leaks from E at alpha 0.1 on all three datasets and at alpha 0.5 on CIC; at alpha 0.5 on Edge and UNSW the gain over
the median is not significant.

## 5. Runtime (timing.csv)

| dataset | role | clients | n_median | sec_median | sec_total | hours_per_1000 |
|---|---|---|---|---|---|---|
| cic | victim | 100 | 11912 | 5.406 | 523.771 | 1.502 |
| cic | shadow | 250 | 12906 | 5.325 | 1269.012 | 1.479 |
| edge | victim | 100 | 11608 | 5.948 | 578.035 | 1.652 |
| edge | shadow | 250 | 11744 | 5.923 | 1445.812 | 1.645 |
| unsw | victim | 100 | 11244 | 6.576 | 690.688 | 1.827 |
| unsw | shadow | 250 | 11004 | 7.081 | 1878.308 | 1.967 |

1.5 to 2.0 h per 1,000 clients per dataset on Kaggle CPU (training, two TreeSHAP passes, probe).
