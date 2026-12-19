# Notebook 04, real Kaggle run (Step 4 main attack): analysis

Source: `step4_nb04_report.zip` uploaded by Utsho on 17 Dec 2026 (run created 2026-12-17T12:50:23Z, 500.2 min, main mode).
Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.3.0.
Complete: 350 victims per dataset (alpha 0.1, 0.5, 1.0: 100 each; alpha 100: 50), seeds 42/1/2/3/4, partitions 2 to 5 (no
overlap with the pilot). 1,000 shadows per dataset, 250 per alpha (CIC: 2 shadow clients were skipped by the client code, so a 21st block
was trained; the attack used the first 1,000). Per-victim T1 errors rebuilt from `preds_*.npz` match
`t1_proportions.csv` (max difference 1e-16).
Groups: non-IID = alpha 0.1, 0.5, 1.0 (9 settings over 3 datasets); alpha 100 = near-IID negative control.

## 1. Headline

- **T1 class mix from E alone:** lower error than the prior mean in all 9 non-IID settings, by 27.8 to 53.1%
  (Wilcoxon p <= 7.2e-13, 100 victims each). Every one of the 45 seed-by-alpha cells shows a reduction (range 23.6 to 56.9%).
- **Pre-registered primary T2 (>=20 records of a rare class), channel E:** 20 of 21 targets significant after Holm
  (p < 0.05; 16 below 0.01), AUC 0.60 to 0.96. The one miss: UNSW Backdoor alpha 1.0 (5 negative victims, AUC 0.60).
- **T3 size from E:** better than the median in 8 of 9 non-IID settings (miss: Edge alpha 0.5, p = 0.17).
- **Size alone (n) leaks almost nothing**: T1 0.6 to 12.1% reduction, 0 of 21 primary T2 targets.
- **Public reference set (Eref) is not a defense:** it still cuts the T1 prior error by 19.2 to 58.6% and gives 19 of 21
  primary T2 targets.
- **E vs sanitised model (Ms):** E leaks more in 5 of 9 non-IID T1 settings (CIC alpha 0.5/1.0, all Edge), Ms more in 3
  (all UNSW); adding E to Ms lowers the error in 6 of 9.
- **Full model (M) is near exact** (T1 89.6 to 99.4% reduction in non-IID settings; size exact), as H4 predicted.

## 2. T1 class proportions

Draft Table 1a: channel E vs prior mean (err = mean absolute error per class share; diff CI = bootstrap 95% CI of the
per-victim error difference).

| dataset | group | err | err_base | rel_reduction | wilcoxon_p | diff_ci_lo | diff_ci_hi | n_victims |
|---|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.1029 | 0.1426 | 0.278 | 7.2e-13 | -0.0473 | -0.0321 | 100 |
| cic | alpha0.5 | 0.0477 | 0.0888 | 0.463 | 2.2e-15 | -0.0469 | -0.0352 | 100 |
| cic | alpha1.0 | 0.0319 | 0.0682 | 0.531 | 2.1e-17 | -0.0405 | -0.0320 | 100 |
| cic | alpha100.0 | 0.0133 | 0.0287 | 0.535 | 4e-07 | -0.0194 | -0.0112 | 50 |
| cic | noniid | 0.0608 | 0.0998 | 0.391 | 1.1e-41 | -0.0424 | -0.0354 | 300 |
| edge | alpha0.1 | 0.0478 | 0.0860 | 0.445 | 3.9e-18 | -0.0409 | -0.0355 | 100 |
| edge | alpha0.5 | 0.0302 | 0.0551 | 0.452 | 3.9e-18 | -0.0267 | -0.0232 | 100 |
| edge | alpha1.0 | 0.0258 | 0.0426 | 0.394 | 4.8e-18 | -0.0184 | -0.0152 | 100 |
| edge | alpha100.0 | 0.0115 | 0.0052 | -1.223 | 1.8e-15 | 0.0056 | 0.0070 | 50 |
| edge | noniid | 0.0346 | 0.0613 | 0.435 | 6.5e-51 | -0.0283 | -0.0252 | 300 |
| unsw | alpha0.1 | 0.0835 | 0.1218 | 0.314 | 1.4e-17 | -0.0426 | -0.0337 | 100 |
| unsw | alpha0.5 | 0.0449 | 0.0752 | 0.403 | 2.4e-17 | -0.0343 | -0.0264 | 100 |
| unsw | alpha1.0 | 0.0355 | 0.0580 | 0.388 | 6.9e-17 | -0.0260 | -0.0191 | 100 |
| unsw | alpha100.0 | 0.0070 | 0.0209 | 0.665 | 9.8e-14 | -0.0155 | -0.0121 | 50 |
| unsw | noniid | 0.0546 | 0.0850 | 0.357 | 2.4e-48 | -0.0327 | -0.0280 | 300 |

Draft Table 1b: relative error reduction vs the prior mean, all channels.

| dataset | group | n | E | Eref | E+n | Ms | E+Ms | M |
|---|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.121 | 0.278 | 0.350 | 0.335 | 0.334 | 0.391 | 0.958 |
| cic | alpha0.5 | 0.079 | 0.463 | 0.479 | 0.473 | 0.242 | 0.487 | 0.974 |
| cic | alpha1.0 | 0.046 | 0.531 | 0.586 | 0.532 | 0.217 | 0.545 | 0.981 |
| cic | alpha100.0 | 0.451 | 0.535 | 0.646 | 0.553 | 0.700 | 0.592 | 0.963 |
| cic | noniid | 0.092 | 0.391 | 0.442 | 0.421 | 0.280 | 0.454 | 0.968 |
| edge | alpha0.1 | 0.010 | 0.445 | 0.418 | 0.446 | 0.380 | 0.594 | 0.987 |
| edge | alpha0.5 | 0.006 | 0.452 | 0.375 | 0.450 | 0.194 | 0.536 | 0.991 |
| edge | alpha1.0 | 0.011 | 0.394 | 0.322 | 0.394 | 0.135 | 0.474 | 0.994 |
| edge | alpha100.0 | 0.068 | -1.223 | -1.086 | -1.236 | -0.264 | -0.770 | 0.990 |
| edge | noniid | 0.009 | 0.435 | 0.383 | 0.435 | 0.267 | 0.549 | 0.990 |
| unsw | alpha0.1 | 0.085 | 0.314 | 0.192 | 0.343 | 0.505 | 0.601 | 0.947 |
| unsw | alpha0.5 | 0.082 | 0.403 | 0.249 | 0.414 | 0.551 | 0.570 | 0.921 |
| unsw | alpha1.0 | 0.088 | 0.388 | 0.226 | 0.400 | 0.546 | 0.523 | 0.896 |
| unsw | alpha100.0 | 0.441 | 0.665 | 0.475 | 0.700 | 0.722 | 0.153 | 0.638 |
| unsw | noniid | 0.085 | 0.357 | 0.217 | 0.377 | 0.528 | 0.574 | 0.928 |

Alpha 100 victims hold almost the pool mix, so the prior error is tiny and relative reductions are unstable. Absolute
errors for alpha 100:

| dataset | prior | n | E | Eref | Ms | E+Ms | M |
|---|---|---|---|---|---|---|---|
| cic | 0.0287 | 0.0158 | 0.0133 | 0.0101 | 0.0086 | 0.0117 | 0.0010 |
| edge | 0.0052 | 0.0048 | 0.0115 | 0.0108 | 0.0065 | 0.0091 | 0.0000 |
| unsw | 0.0209 | 0.0117 | 0.0070 | 0.0110 | 0.0058 | 0.0177 | 0.0075 |

On Edge IID victims the learned channels (E, Eref, Ms, E+Ms) are worse than the prior mean (E 0.0115 vs 0.0052): the
meta-model, trained mostly on non-IID shadows, likely over-predicts skew (not tested). CIC and UNSW IID victims still gain.

Paired per-victim comparisons between channels, 9 non-IID settings, verdict at p < 0.01 (`t1_channel_comparisons_paired.csv`):

- E vs n: E lower error in 9 of 9.
- E vs Ms: E lower in 5 (CIC alpha 0.5/1.0, Edge all three), Ms lower in 3 (UNSW all three), no difference in 1 (CIC alpha 0.1).
- E+Ms vs Ms: adding E to the sanitised model lowers the error in 6 of 9; no difference in 3 (CIC alpha 0.1, UNSW alpha 0.5/1.0).
- E+Ms vs E: lower in 7 of 9; no difference in 2 (CIC alpha 0.5/1.0).
- Eref vs E: on CIC Eref leaks as much (alpha 0.1/0.5, n.s.) or more (alpha 1.0); on Edge and UNSW somewhat less (4.7 to 26.5% higher error, 6 of 9).
- E+n vs E: no difference in 7 of 9; n adds at most 7.9% (CIC alpha 0.1) and 4.2% (UNSW alpha 0.1).

## 3. T2 rare-class presence

Primary targets (pre-registered before this run): ">= 20 records" of each rare class with >= 100 client-pool records,
alpha 0.1/0.5/1.0, 21 tests per channel, Holm per dataset and channel (`p_holm_primary`, computed in the notebook).

Summary by channel:

| channel | tests | holm_lt_05 | holm_lt_01 | ci_lo_gt_05 | median_auc |
|---|---|---|---|---|---|
| n | 21 | 0 | 0 | 1 | 0.485 |
| E | 21 | 20 | 16 | 19 | 0.837 |
| Eref | 21 | 19 | 18 | 18 | 0.813 |
| E+n | 21 | 20 | 16 | 19 | 0.833 |
| Ms | 21 | 19 | 18 | 19 | 0.950 |
| E+Ms | 21 | 21 | 20 | 21 | 0.959 |
| M | 21 | 21 | 21 | 21 | 0.981 |

Draft Table 2: channel E, primary targets.

| dataset | cls_name | pool_count | group | auc | auc_ci_lo | auc_ci_hi | auc_p | p_holm_primary | n_pos | n_neg |
|---|---|---|---|---|---|---|---|---|---|---|
| cic | Recon | 1059 | alpha0.1 | 0.964 | 0.921 | 0.993 | 1.4e-15 | 8.7e-15 | 42 | 58 |
| cic | Recon | 1059 | alpha0.5 | 0.936 | 0.874 | 0.983 | 8.3e-09 | 4.2e-08 | 83 | 17 |
| cic | Recon | 1059 | alpha1.0 | 0.924 | 0.788 | 1.000 | 1.5e-05 | 4.4e-05 | 91 | 9 |
| cic | Spoofing | 1454 | alpha0.1 | 0.825 | 0.736 | 0.903 | 1.2e-08 | 4.7e-08 | 46 | 54 |
| cic | Spoofing | 1454 | alpha0.5 | 0.657 | 0.535 | 0.774 | 0.01 | 0.021 | 76 | 24 |
| cic | Spoofing | 1454 | alpha1.0 | 0.862 | 0.696 | 0.990 | 0.041 | 0.041 | 98 | 2 |
| edge | Fingerprinting | 340 | alpha0.1 | 0.868 | 0.789 | 0.931 | 4.5e-10 | 1.8e-09 | 37 | 63 |
| edge | Fingerprinting | 340 | alpha0.5 | 0.653 | 0.542 | 0.760 | 0.0047 | 0.0095 | 58 | 42 |
| edge | Fingerprinting | 340 | alpha1.0 | 0.622 | 0.488 | 0.742 | 0.043 | 0.043 | 79 | 21 |
| edge | MITM | 143 | alpha0.1 | 0.899 | 0.807 | 0.973 | 7.3e-11 | 3.6e-10 | 32 | 68 |
| edge | MITM | 143 | alpha0.5 | 0.880 | 0.804 | 0.945 | 2.9e-11 | 1.8e-10 | 49 | 51 |
| edge | MITM | 143 | alpha1.0 | 0.857 | 0.774 | 0.931 | 5.8e-10 | 1.8e-09 | 57 | 43 |
| unsw | Analysis | 811 | alpha0.1 | 0.733 | 0.630 | 0.836 | 4.2e-05 | 0.00021 | 40 | 60 |
| unsw | Analysis | 811 | alpha0.5 | 0.653 | 0.513 | 0.785 | 0.011 | 0.022 | 75 | 25 |
| unsw | Analysis | 811 | alpha1.0 | 0.752 | 0.622 | 0.872 | 0.0024 | 0.0073 | 88 | 12 |
| unsw | Backdoor | 751 | alpha0.1 | 0.792 | 0.685 | 0.878 | 7e-07 | 4.9e-06 | 36 | 64 |
| unsw | Backdoor | 751 | alpha0.5 | 0.702 | 0.592 | 0.800 | 0.00073 | 0.0029 | 70 | 30 |
| unsw | Backdoor | 751 | alpha1.0 | 0.598 | 0.240 | 0.883 | 0.23 | 0.23 | 95 | 5 |
| unsw | Shellcode | 581 | alpha0.1 | 0.848 | 0.754 | 0.927 | 1.9e-09 | 1.7e-08 | 41 | 59 |
| unsw | Shellcode | 581 | alpha0.5 | 0.837 | 0.724 | 0.928 | 2.6e-06 | 1.6e-05 | 81 | 19 |
| unsw | Shellcode | 581 | alpha1.0 | 0.910 | 0.840 | 0.967 | 4.6e-09 | 3.7e-08 | 79 | 21 |

Caveats: CIC Spoofing alpha 1.0 has only 2 negative victims and CIC Recon alpha 1.0 has 9, so their AUCs are
imprecise (wide CIs). At alpha 1.0 most clients hold >= 20 records of these classes.

AUC by channel (primary targets):

| dataset | cls_name | group | n | E | Eref | Ms | E+Ms | M |
|---|---|---|---|---|---|---|---|---|
| cic | Recon | alpha0.1 | 0.510 | 0.964 | 0.957 | 0.976 | 0.989 | 0.993 |
| cic | Recon | alpha0.5 | 0.594 | 0.936 | 0.930 | 0.962 | 0.972 | 0.923 |
| cic | Recon | alpha1.0 | 0.292 | 0.924 | 0.937 | 0.963 | 0.988 | 0.972 |
| cic | Spoofing | alpha0.1 | 0.485 | 0.825 | 0.713 | 0.934 | 0.962 | 0.984 |
| cic | Spoofing | alpha0.5 | 0.501 | 0.657 | 0.636 | 0.982 | 0.982 | 0.988 |
| cic | Spoofing | alpha1.0 | 0.816 | 0.862 | 0.551 | 0.939 | 0.954 | 0.980 |
| edge | Fingerprinting | alpha0.1 | 0.441 | 0.868 | 0.889 | 0.932 | 0.945 | 0.989 |
| edge | Fingerprinting | alpha0.5 | 0.564 | 0.653 | 0.713 | 0.883 | 0.922 | 0.978 |
| edge | Fingerprinting | alpha1.0 | 0.494 | 0.622 | 0.687 | 0.864 | 0.919 | 0.981 |
| edge | MITM | alpha0.1 | 0.471 | 0.899 | 0.919 | 0.845 | 0.938 | 1.000 |
| edge | MITM | alpha0.5 | 0.576 | 0.880 | 0.917 | 0.599 | 0.893 | 1.000 |
| edge | MITM | alpha1.0 | 0.456 | 0.857 | 0.871 | 0.544 | 0.856 | 1.000 |
| unsw | Analysis | alpha0.1 | 0.440 | 0.733 | 0.758 | 0.938 | 0.980 | 0.989 |
| unsw | Analysis | alpha0.5 | 0.582 | 0.653 | 0.694 | 0.977 | 0.970 | 0.929 |
| unsw | Analysis | alpha1.0 | 0.593 | 0.752 | 0.813 | 0.975 | 0.959 | 0.949 |
| unsw | Backdoor | alpha0.1 | 0.421 | 0.792 | 0.786 | 0.978 | 0.991 | 0.983 |
| unsw | Backdoor | alpha0.5 | 0.394 | 0.702 | 0.686 | 0.955 | 0.953 | 0.957 |
| unsw | Backdoor | alpha1.0 | 0.402 | 0.598 | 0.577 | 0.966 | 0.926 | 0.956 |
| unsw | Shellcode | alpha0.1 | 0.443 | 0.848 | 0.872 | 0.933 | 0.975 | 0.986 |
| unsw | Shellcode | alpha0.5 | 0.435 | 0.837 | 0.839 | 0.979 | 0.995 | 0.971 |
| unsw | Shellcode | alpha1.0 | 0.517 | 0.910 | 0.922 | 0.950 | 0.954 | 0.907 |

MITM is the clearest case where the explanation leaks more than the sanitised model (E 0.86 to 0.90 vs Ms 0.54 to 0.85).
For the other classes Ms is higher, because `classes_` and the probe outputs carry presence directly.

Secondary targets, channel E (`t2_secondary_E_holm.csv`): 26 testable (>= 5 positive and 5 negative victims),
11 significant after Holm over this set. Rarest classes (CIC BruteForce 39, Web 75, UNSW
Worms 69 pool records): ">= 20" never significant; ">= 1" significant for Web and Worms at alpha 0.1 (AUC 0.69) and
BruteForce at alpha 1.0 (AUC 0.92, only 7 negatives). So presence of the rarest classes is weakly detectable at best.

## 4. T3 client size

Draft Table 3: channel E (median APE = median absolute % error of n; rel_reduction is on |log n| error vs the shadow median).

| dataset | group | median_ape_n | spearman | rel_reduction | wilcoxon_p | prior_median_ape_n |
|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.516 | 0.803 | 0.407 | 7.3e-05 | 0.692 |
| cic | alpha0.5 | 0.286 | 0.854 | 0.506 | 1.2e-10 | 0.506 |
| cic | alpha1.0 | 0.215 | 0.842 | 0.463 | 2.9e-10 | 0.414 |
| cic | alpha100.0 | 0.054 | 0.091 | -0.191 | 0.39 | 0.050 |
| cic | noniid | 0.309 | 0.794 | 0.447 | 1.2e-19 | 0.525 |
| edge | alpha0.1 | 0.183 | 0.743 | 0.269 | 2.6e-05 | 0.269 |
| edge | alpha0.5 | 0.149 | 0.531 | 0.089 | 0.17 | 0.162 |
| edge | alpha1.0 | 0.141 | 0.610 | 0.235 | 4.3e-05 | 0.168 |
| edge | alpha100.0 | 0.016 | 0.047 | -0.168 | 0.95 | 0.018 |
| edge | noniid | 0.153 | 0.628 | 0.213 | 2.2e-08 | 0.203 |
| unsw | alpha0.1 | 0.429 | 0.802 | 0.362 | 6.1e-06 | 0.655 |
| unsw | alpha0.5 | 0.200 | 0.806 | 0.425 | 2.7e-09 | 0.412 |
| unsw | alpha1.0 | 0.206 | 0.793 | 0.396 | 1.5e-07 | 0.326 |
| unsw | alpha100.0 | 0.050 | 0.284 | -0.203 | 0.22 | 0.042 |
| unsw | noniid | 0.281 | 0.788 | 0.386 | 3.9e-18 | 0.463 |

Median APE of n by channel:

| dataset | group | prior | E | Eref | Ms | E+Ms | M |
|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.692 | 0.516 | 0.529 | 0.540 | 0.479 | 0.000 |
| cic | alpha0.5 | 0.506 | 0.286 | 0.340 | 0.317 | 0.256 | 0.000 |
| cic | alpha1.0 | 0.414 | 0.215 | 0.254 | 0.365 | 0.237 | 0.000 |
| cic | alpha100.0 | 0.050 | 0.054 | 0.067 | 0.070 | 0.064 | 0.000 |
| cic | noniid | 0.525 | 0.309 | 0.345 | 0.391 | 0.306 | 0.000 |
| edge | alpha0.1 | 0.269 | 0.183 | 0.213 | 0.237 | 0.190 | 0.000 |
| edge | alpha0.5 | 0.162 | 0.149 | 0.141 | 0.158 | 0.145 | 0.000 |
| edge | alpha1.0 | 0.168 | 0.141 | 0.144 | 0.141 | 0.133 | 0.000 |
| edge | alpha100.0 | 0.018 | 0.016 | 0.018 | 0.019 | 0.018 | 0.000 |
| edge | noniid | 0.203 | 0.153 | 0.155 | 0.173 | 0.156 | 0.000 |
| unsw | alpha0.1 | 0.655 | 0.429 | 0.481 | 0.352 | 0.327 | 0.000 |
| unsw | alpha0.5 | 0.412 | 0.200 | 0.249 | 0.156 | 0.148 | 0.000 |
| unsw | alpha1.0 | 0.326 | 0.206 | 0.221 | 0.137 | 0.126 | 0.000 |
| unsw | alpha100.0 | 0.042 | 0.050 | 0.071 | 0.046 | 0.042 | 0.000 |
| unsw | noniid | 0.463 | 0.281 | 0.292 | 0.181 | 0.179 | 0.000 |

Size leaks from E in 8 of 9 non-IID settings (pilot: 4 of 6). Ms leaks size more than E on UNSW (tree count tracks n there,
as seen in notebook 02). Alpha 100 clients all have about the same size, so there is nothing to infer.

## 5. Ablations

Known alpha (attacker trains only on the 250 shadows of the victims' alpha) vs unknown alpha, channel E, T1 error
(`ablation_known_alpha.csv`; mean errors, no paired test because ablation predictions are not saved):

| dataset | group | err_known250 | err_unknown250 | rel_reduction_unknown250 | err_unknown1000 | rel_gain_known_vs_unknown250 |
|---|---|---|---|---|---|---|
| cic | alpha0.1 | 0.1047 | 0.1145 | 0.197 | 0.1029 | 0.0857 |
| cic | alpha0.5 | 0.0490 | 0.0528 | 0.405 | 0.0477 | 0.0736 |
| cic | alpha1.0 | 0.0340 | 0.0372 | 0.454 | 0.0319 | 0.0857 |
| cic | alpha100.0 | 0.0049 | 0.0156 | 0.441 | 0.0133 | 0.6860 |
| edge | alpha0.1 | 0.0501 | 0.0506 | 0.412 | 0.0478 | 0.0097 |
| edge | alpha0.5 | 0.0299 | 0.0328 | 0.404 | 0.0302 | 0.0874 |
| edge | alpha1.0 | 0.0260 | 0.0272 | 0.362 | 0.0258 | 0.0429 |
| edge | alpha100.0 | 0.0045 | 0.0114 | -1.129 | 0.0115 | 0.6078 |
| unsw | alpha0.1 | 0.0789 | 0.0825 | 0.323 | 0.0835 | 0.0436 |
| unsw | alpha0.5 | 0.0429 | 0.0507 | 0.328 | 0.0449 | 0.1544 |
| unsw | alpha1.0 | 0.0354 | 0.0437 | 0.252 | 0.0355 | 0.1890 |
| unsw | alpha100.0 | 0.0053 | 0.0277 | -0.241 | 0.0070 | 0.8081 |

At equal budget (250 shadows) knowing alpha lowers the non-IID error in 9 of 9 settings by 1.0 to 18.9%, and roughly
matches the unknown-alpha attacker with 1,000 shadows. For IID victims knowing alpha matters most (the attacker then
predicts the pool mix).

Attacker budget, T1 relative error reduction for non-IID victims:

| dataset | channel | 125 | 250 | 500 | 1000 |
|---|---|---|---|---|---|
| cic | E | 0.287 | 0.317 | 0.350 | 0.391 |
| cic | E+Ms | 0.310 | 0.343 | 0.389 | 0.454 |
| edge | E | 0.315 | 0.398 | 0.423 | 0.435 |
| edge | E+Ms | 0.405 | 0.492 | 0.532 | 0.549 |
| unsw | E | 0.249 | 0.308 | 0.331 | 0.357 |
| unsw | E+Ms | 0.444 | 0.541 | 0.563 | 0.574 |

Primary T2 targets, channel E, by budget (mean AUC; count with raw p < 0.05):

| dataset | n_shadows | mean_auc | raw_p_lt_05 | targets |
|---|---|---|---|---|
| cic | 125 | 0.791 | 4 | 6 |
| cic | 250 | 0.834 | 5 | 6 |
| cic | 500 | 0.847 | 5 | 6 |
| cic | 1000 | 0.862 | 6 | 6 |
| edge | 125 | 0.707 | 4 | 6 |
| edge | 250 | 0.732 | 4 | 6 |
| edge | 500 | 0.764 | 4 | 6 |
| edge | 1000 | 0.797 | 6 | 6 |
| unsw | 125 | 0.677 | 4 | 9 |
| unsw | 250 | 0.698 | 8 | 9 |
| unsw | 500 | 0.750 | 8 | 9 |
| unsw | 1000 | 0.758 | 8 | 9 |

Leakage rises with the number of shadows and has not flattened at 1,000, so the reported numbers are a lower bound for a
better-resourced attacker. Even 125 shadows give 24.9 to 31.5% T1 reduction from E.

Per-seed spread (5 seeds x 20 victims, `t1_E_per_seed.csv`), channel E T1 relative reduction:

| dataset | group | n_per_seed | E_min | E_max | E_sd | EMs_min | EMs_max |
|---|---|---|---|---|---|---|---|
| cic | alpha0.1 | 20 | 0.236 | 0.372 | 0.055 | 0.344 | 0.484 |
| cic | alpha0.5 | 20 | 0.435 | 0.490 | 0.024 | 0.471 | 0.517 |
| cic | alpha1.0 | 20 | 0.484 | 0.569 | 0.036 | 0.507 | 0.593 |
| edge | alpha0.1 | 20 | 0.396 | 0.487 | 0.037 | 0.574 | 0.608 |
| edge | alpha0.5 | 20 | 0.430 | 0.468 | 0.014 | 0.513 | 0.571 |
| edge | alpha1.0 | 20 | 0.359 | 0.422 | 0.027 | 0.462 | 0.488 |
| unsw | alpha0.1 | 20 | 0.295 | 0.337 | 0.016 | 0.559 | 0.658 |
| unsw | alpha0.5 | 20 | 0.363 | 0.496 | 0.055 | 0.522 | 0.636 |
| unsw | alpha1.0 | 20 | 0.327 | 0.427 | 0.039 | 0.490 | 0.545 |

## 6. Pilot vs main (replication on fresh victims)

| dataset | group | pilot_rel | pilot_n | main_rel | main_n |
|---|---|---|---|---|---|
| cic | alpha0.1 | 0.225 | 50 | 0.278 | 100 |
| cic | alpha0.5 | 0.424 | 50 | 0.463 | 100 |
| edge | alpha0.1 | 0.410 | 50 | 0.445 | 100 |
| edge | alpha0.5 | 0.391 | 50 | 0.452 | 100 |
| unsw | alpha0.1 | 0.362 | 50 | 0.314 | 100 |
| unsw | alpha0.5 | 0.449 | 50 | 0.403 | 100 |

Channel E effects replicate on new victims (differences of 3.5 to 6.1 percentage points, both directions; the main run also
has 4 times the shadows and alpha 100 shadows).

## 7. Runtime

| dataset | role | clients | n_median | sec_median | sec_total | hours_per_1000 |
|---|---|---|---|---|---|---|
| cic | victim | 350 | 14796 | 5.698 | 1901 | 1.583 |
| cic | shadow | 1000 | 15214 | 6.047 | 5808 | 1.680 |
| edge | victim | 350 | 11966 | 6.393 | 2217 | 1.776 |
| edge | shadow | 1000 | 12099 | 6.530 | 6481 | 1.814 |
| unsw | victim | 350 | 12187 | 7.963 | 2790 | 2.212 |
| unsw | shadow | 1000 | 12605 | 8.264 | 8323 | 2.295 |

Total 500.2 min (8.3 h) on Kaggle CPU; 1.6 to 2.3 h per 1,000 clients per dataset.

## 8. Figures (draft, from this run)

![Class-mix leakage by channel](figures/fig_t1_class_mix_by_channel.png)

Figure A. Class-mix (T1) error reduction against the prior-mean guess, for each channel and non-IID level. 100 victims per point;
error bars are 95% bootstrap intervals over victims. The explanation alone (E, bold) cuts the error by 27.8 to 53.1%; size alone
(n) by 0.6 to 12.1%; the full model (M) by 89.6 to 99.4%. Alpha 100 victims are left out (relative reduction unstable, section 2).

![Presence AUC heatmap](figures/fig_t2_primary_auc_heatmap.png)

Figure B. AUC for the 21 pre-registered primary presence targets (victim holds at least 20 records of the rare class), by channel.
100 victims per row. Colour centred on chance (0.5). Dagger: channel E not significant after Holm correction (UNSW Backdoor, alpha 1.0).

![Leakage vs attacker budget](figures/fig_attacker_budget.png)

Figure C. Leakage against the number of shadow clients. (a) Class-mix error reduction for the 300 non-IID victims per dataset,
E alone (filled, solid) and E with the sanitised model (open, dashed). (b) Mean AUC of channel E over the primary presence targets.
Leakage still rises between 500 and 1,000 shadows, so the reported values are a lower bound for a stronger attacker.
