# Step 6 real Kaggle runs (notebooks 06a and 06b): analysis

Analysis date 19 Dec 2026. Every number below is computed from the two Kaggle report zips (no new experiment). Tables are in `tables/`, figures in `figures/`. Abbreviations: T1 = class-mix error reduction vs the shadow prior mean (%), pooled over the 300 non-IID victims (alpha 0.1, 0.5, 1.0); p = Wilcoxon signed-rank (victims are the test unit); T2 = pre-registered primary rare-class presence targets (>= 20 records) that are Holm-significant / number of targets; fid = Spearman rho between the plain mean of defended uploads and the undefended mean (fidelity of the server's global explanation). Attacker: adaptive (meta-model chosen by 5-fold CV on defended shadows).

## 0. Runs and built-in checks

| zip | sha256 | entries | created | minutes |
|---|---|---|---|---|
| step6/kaggle_outputs/step6a_nb06a_report.zip | 0a667f0c74e10fb1f7c4e9bf2516eba3ebc8d01f1e8fea2d87ca4a98a53fa9a3 | 270 | 2026-12-18T17:21:53+00:00 | 418.2 |
| step6/kaggle_outputs/step6b_nb06b_report.zip | a702a03532a19992621a69b565caa84dbc4c7a78a46c09af7cd7d3ce748849ae | 139 | 2026-12-19T00:26:58+00:00 | 422.7 |


- 06a, K = 5 utility federations rebuilt from notebook 05's victim partitions: 45 files, 225 clients, all client sizes equal: True; max |phi difference| 1.8e-05 (LightGBM threads on Kaggle, as in Step 5).
- 06a, top-k rows that repeat notebook 05 (none, top-5, top-10): 75 rows, max |T1 error difference| 9.7e-17.
- 06b, no defense at 1,000 shadows vs notebook 05: columns dataset, group, err_here, err_nb05, abs_diff; max values: err_here 1.0e-01, err_nb05 1.0e-01, abs_diff 9.7e-17.
- Victims per K (non-IID): CIC 300/299/296, Edge 300/300/300, UNSW 300/299/300 for K = 5/10/20 (clients with too few rows are skipped by the client pipeline).

## 1. Number of clients K (notebook 06a)

Design reminder: 500 shadows per K built at the same K (K = 5 uses notebook 05's first 500 shadows and its 300 non-IID victims), all 28 defenses, adaptive attacker. Because K = 5 here uses 500 shadows, its numbers are lower than the Step 5 headline numbers (1,000 shadows); quote Step 5 for K = 5 in the main text and use this table only for the K trend.

**CICIoT2023** (T1 % with p in brackets)

| defense | T1 % K5 | T1 % K10 | T1 % K20 | T2 K5 | T2 K10 | T2 K20 | fid K5 | fid K10 | fid K20 |
|---|---|---|---|---|---|---|---|---|---|
| none | 35.0 (7.2e-40) | 28.0 (7.3e-33) | 21.4 (3.1e-32) | 5/6 | 6/6 | 6/6 | 1.00 | 1.00 | 1.00 |
| shape | 32.2 (1.9e-37) | 26.1 (5.6e-31) | 19.2 (5.0e-29) | 5/6 | 6/6 | 6/6 | 1.00 | 1.00 | 1.00 |
| rank | 22.3 (6.5e-26) | 24.5 (8.0e-26) | 20.3 (2.4e-23) | 5/6 | 5/6 | 6/6 | 0.97 | 0.97 | 0.95 |
| quant_b1 | 7.9 (5.2e-08) | 6.8 (4.7e-06) | 6.0 (2.8e-06) | 1/6 | 0/6 | 0/6 | 0.47 | 0.56 | 0.64 |
| topk_idx_k5 | 12.1 (6.8e-08) | 7.7 (1.8e-06) | 5.5 (0.002) | 2/6 | 2/6 | 2/6 | 0.73 | 0.79 | 0.86 |
| topk_val_k5 | 24.9 (3.1e-24) | 24.6 (2.0e-27) | 19.8 (6.8e-26) | 4/6 | 2/6 | 2/6 | 0.73 | 0.79 | 0.86 |
| secagg | -2.5 (0.959) | -1.8 (0.608) | -3.4 (0.804) | 0/6 | 0/6 | 0/6 | 1.00 | 1.00 | 1.00 |
| dp_rec_q50_eps0.1 | 4.4 (1.2e-06) | 3.9 (1.8e-06) | 3.4 (2.6e-05) | 0/6 | 0/6 | 0/6 | 0.33 | 0.39 | 0.41 |
| dp_rec_q50_eps1 | 24.1 (4.4e-31) | 22.7 (2.6e-31) | 16.0 (1.7e-25) | 4/6 | 4/6 | 3/6 | 0.84 | 0.87 | 0.87 |
| dp_rec_q90_eps0.1 | 2.7 (2.4e-04) | 3.2 (6.9e-06) | 4.7 (2.0e-08) | 1/6 | 0/6 | 0/6 | 0.30 | 0.32 | 0.34 |
| dp_up_eps1 | -0.6 (0.399) | -2.2 (0.003) | -2.7 (0.001) | 0/6 | 0/6 | 0/6 | 0.02 | 0.02 | 0.01 |
| dp_up_eps10 | -0.8 (0.283) | -1.7 (0.018) | -1.5 (0.100) | 0/6 | 0/6 | 0/6 | 0.20 | 0.24 | 0.31 |
| dp_up_eps100 | 15.9 (1.5e-23) | 13.1 (1.3e-20) | 10.0 (9.6e-18) | 2/6 | 1/6 | 1/6 | 0.67 | 0.75 | 0.81 |

**Edge-IIoTset** (T1 % with p in brackets)

| defense | T1 % K5 | T1 % K10 | T1 % K20 | T2 K5 | T2 K10 | T2 K20 | fid K5 | fid K10 | fid K20 |
|---|---|---|---|---|---|---|---|---|---|
| none | 42.3 (6.7e-51) | 35.9 (2.2e-49) | 33.7 (1.4e-49) | 4/6 | 6/6 | 5/6 | 1.00 | 1.00 | 1.00 |
| shape | 42.4 (6.2e-51) | 35.8 (2.0e-49) | 33.7 (1.5e-49) | 4/6 | 5/6 | 4/6 | 1.00 | 1.00 | 1.00 |
| rank | 31.6 (1.1e-50) | 24.4 (1.9e-48) | 21.8 (2.6e-49) | 4/6 | 4/6 | 5/6 | 0.94 | 0.93 | 0.92 |
| quant_b1 | 13.8 (2.0e-36) | 12.4 (6.3e-30) | 12.6 (4.8e-26) | 1/6 | 0/6 | 0/6 | 0.56 | 0.62 | 0.66 |
| topk_idx_k5 | 14.2 (3.5e-41) | 11.0 (8.5e-34) | 11.0 (3.3e-25) | 0/6 | 2/6 | 1/6 | 0.77 | 0.79 | 0.80 |
| topk_val_k5 | 23.7 (5.5e-48) | 20.1 (2.2e-44) | 18.7 (7.5e-45) | 1/6 | 2/6 | 1/6 | 0.77 | 0.79 | 0.81 |
| secagg | -0.1 (0.842) | -0.6 (0.075) | -0.9 (0.064) | 0/6 | 0/6 | 0/6 | 1.00 | 1.00 | 1.00 |
| dp_rec_q50_eps0.1 | 2.9 (1.0e-12) | 2.4 (1.6e-07) | 2.9 (1.9e-09) | 0/6 | 2/6 | 0/6 | 0.49 | 0.56 | 0.64 |
| dp_rec_q50_eps1 | 29.2 (9.4e-48) | 20.5 (6.8e-49) | 20.3 (5.2e-48) | 1/6 | 3/6 | 1/6 | 0.80 | 0.84 | 0.85 |
| dp_rec_q90_eps0.1 | 2.5 (1.5e-12) | 2.3 (9.0e-06) | 1.4 (0.009) | 0/6 | 0/6 | 0/6 | 0.46 | 0.54 | 0.58 |
| dp_up_eps1 | -0.4 (0.101) | -1.0 (4.1e-04) | -0.9 (0.017) | 0/6 | 0/6 | 0/6 | 0.03 | -0.01 | 0.05 |
| dp_up_eps10 | 0.2 (0.708) | 0.1 (0.627) | -0.4 (0.063) | 0/6 | 0/6 | 0/6 | 0.23 | 0.32 | 0.37 |
| dp_up_eps100 | 13.9 (7.7e-42) | 12.6 (1.5e-40) | 12.5 (5.6e-37) | 1/6 | 2/6 | 1/6 | 0.73 | 0.75 | 0.78 |

**UNSW-NB15** (T1 % with p in brackets)

| defense | T1 % K5 | T1 % K10 | T1 % K20 | T2 K5 | T2 K10 | T2 K20 | fid K5 | fid K10 | fid K20 |
|---|---|---|---|---|---|---|---|---|---|
| none | 33.4 (4.7e-47) | 28.4 (1.5e-45) | 25.4 (4.3e-43) | 6/9 | 9/9 | 8/9 | 1.00 | 1.00 | 1.00 |
| shape | 32.9 (1.7e-46) | 27.9 (9.1e-45) | 24.6 (1.7e-42) | 7/9 | 8/9 | 9/9 | 1.00 | 1.00 | 1.00 |
| rank | 26.4 (9.2e-43) | 24.2 (9.6e-41) | 21.1 (1.5e-37) | 5/9 | 9/9 | 7/9 | 0.99 | 0.99 | 0.99 |
| quant_b1 | 22.1 (4.7e-28) | 18.4 (1.5e-22) | 18.1 (8.3e-22) | 0/9 | 1/9 | 0/9 | 0.59 | 0.68 | 0.75 |
| topk_idx_k5 | 16.1 (9.9e-17) | 13.6 (2.8e-17) | 12.3 (6.0e-14) | 1/9 | 1/9 | 1/9 | 0.68 | 0.74 | 0.77 |
| topk_val_k5 | 29.4 (4.5e-40) | 26.3 (9.7e-38) | 23.3 (1.3e-33) | 2/9 | 2/9 | 2/9 | 0.69 | 0.74 | 0.78 |
| secagg | -2.1 (0.138) | -1.1 (0.348) | 1.4 (1.0e-04) | 0/9 | 0/9 | 0/9 | 1.00 | 1.00 | 1.00 |
| dp_rec_q50_eps0.1 | 5.3 (4.2e-08) | 4.7 (1.2e-08) | 3.7 (1.6e-06) | 0/9 | 0/9 | 0/9 | 0.39 | 0.44 | 0.51 |
| dp_rec_q50_eps1 | 27.8 (3.4e-41) | 24.9 (9.0e-41) | 23.7 (3.9e-39) | 2/9 | 2/9 | 2/9 | 0.92 | 0.96 | 0.96 |
| dp_rec_q90_eps0.1 | 4.3 (5.5e-08) | 1.8 (0.005) | 0.8 (0.084) | 0/9 | 0/9 | 0/9 | 0.32 | 0.42 | 0.46 |
| dp_up_eps1 | -0.5 (0.366) | -1.2 (0.025) | -1.4 (0.023) | 1/9 | 0/9 | 0/9 | 0.01 | 0.04 | 0.02 |
| dp_up_eps10 | 0.9 (0.065) | -0.1 (0.914) | -0.4 (0.748) | 0/9 | 0/9 | 1/9 | 0.14 | 0.22 | 0.32 |
| dp_up_eps100 | 18.1 (1.1e-30) | 14.4 (6.1e-28) | 14.5 (2.1e-24) | 0/9 | 0/9 | 0/9 | 0.72 | 0.81 | 0.88 |

Findings:

- Leakage falls as K grows but stays strong and significant: no defense T1 35.0 -> 21.4% (CIC), 42.3 -> 33.7% (Edge), 33.4 -> 25.4% (UNSW), all p < 1e-30.
- The defense ranking of Step 5 holds at every K: secure aggregation and upload-level DP with eps 1 or 10 are the only settings without a significant positive T1 leak at K = 5 and 10 on all three datasets (25 of 28 defenses leak significantly at every K on every dataset). One exception: UNSW at K = 20, secure aggregation shows a small significant T1 gain (1.4%, p = 1.0e-04; T2 0/9), while dp_rec_q90_eps0.1 is not significant there. This is a federation-level signal (every client of a federation uploads the same aggregate), as already seen for alpha 100 in Step 5.
- Primary T2 counts do not fall with K (CIC 5, 6, 6 of 6; Edge 4, 6, 5 of 6; UNSW 6, 9, 8 of 9). The per-target table (`tab_k_t2_primary_targets_none.csv`) shows why: at K = 5 several targets have very few negatives (CIC Spoofing alpha 1.0: 2 negatives of 100), at larger K clients are smaller, so '>= 20 records' is better balanced and the test has more power. AUC itself does not rise systematically with K. Do not claim that presence leakage grows with K.
- Fidelity of DP defenses rises with K because the server averages more uploads, so independent noise and rounding errors partly cancel (top-k and 1-bit quantisation fidelity rises with K too): record-level DP eps 0.1 (q50) fid 0.33 -> 0.41 (CIC), 0.49 -> 0.64 (Edge), 0.39 -> 0.51 (UNSW); upload-level DP eps 100 0.67 -> 0.81, 0.73 -> 0.78, 0.72 -> 0.88. Even at K = 20 no DP setting reaches both fid >= 0.9 and a non-significant T1.
- Upload-level DP eps 1 at K = 10 and 20 makes the attacker significantly worse than the prior (negative T1, p < 0.05 on all three datasets): most likely the meta-model fits noise. This is not leakage; report T1 as 'no gain'.

Primary T2 targets, no defense: AUC (negatives among about 100 victims per alpha group; * = Holm p < 0.05)

| dataset | target class | alpha group | K5 | K10 | K20 |
|---|---|---|---|---|---|
| cic | Recon | alpha0.1 | 0.96 (58 neg) * | 0.93 (62 neg) * | 0.88 (68 neg) * |
| cic | Recon | alpha0.5 | 0.92 (17 neg) * | 0.94 (27 neg) * | 0.91 (42 neg) * |
| cic | Recon | alpha1.0 | 0.95 (9 neg) * | 0.84 (18 neg) * | 0.87 (27 neg) * |
| cic | Spoofing | alpha0.1 | 0.79 (54 neg) * | 0.76 (51 neg) * | 0.81 (69 neg) * |
| cic | Spoofing | alpha0.5 | 0.67 (24 neg) * | 0.81 (28 neg) * | 0.74 (33 neg) * |
| cic | Spoofing | alpha1.0 | 0.78 (2 neg) | 0.67 (17 neg) * | 0.67 (18 neg) * |
| edge | Fingerprinting | alpha0.1 | 0.83 (63 neg) * | 0.68 (77 neg) * | 0.76 (80 neg) * |
| edge | Fingerprinting | alpha0.5 | 0.58 (42 neg) | 0.64 (48 neg) * | 0.66 (70 neg) * |
| edge | Fingerprinting | alpha1.0 | 0.59 (21 neg) | 0.62 (44 neg) * | 0.51 (70 neg) |
| edge | MITM | alpha0.1 | 0.89 (68 neg) * | 0.90 (80 neg) * | 0.92 (90 neg) * |
| edge | MITM | alpha0.5 | 0.85 (51 neg) * | 0.90 (74 neg) * | 0.71 (90 neg) * |
| edge | MITM | alpha1.0 | 0.84 (43 neg) * | 0.86 (70 neg) * | 0.84 (95 neg) * |
| unsw | Analysis | alpha0.1 | 0.73 (60 neg) * | 0.81 (65 neg) * | 0.76 (69 neg) * |
| unsw | Analysis | alpha0.5 | 0.64 (25 neg) | 0.63 (35 neg) * | 0.72 (52 neg) * |
| unsw | Analysis | alpha1.0 | 0.76 (12 neg) * | 0.71 (18 neg) * | 0.59 (35 neg) |
| unsw | Backdoor | alpha0.1 | 0.81 (64 neg) * | 0.71 (69 neg) * | 0.69 (79 neg) * |
| unsw | Backdoor | alpha0.5 | 0.62 (30 neg) | 0.67 (41 neg) * | 0.64 (53 neg) * |
| unsw | Backdoor | alpha1.0 | 0.55 (5 neg) | 0.62 (21 neg) * | 0.70 (42 neg) * |
| unsw | Shellcode | alpha0.1 | 0.83 (59 neg) * | 0.81 (69 neg) * | 0.75 (73 neg) * |
| unsw | Shellcode | alpha0.5 | 0.80 (19 neg) * | 0.71 (37 neg) * | 0.75 (57 neg) * |
| unsw | Shellcode | alpha1.0 | 0.88 (21 neg) * | 0.73 (26 neg) * | 0.68 (43 neg) * |

### 1.1 Transfer: shadows built at K = 5, victims at K = 10 or 20 (no defense)

| dataset | victim_K | shadow_K | T1 % | T2 | T3 MAPE of n |
|---|---|---|---|---|---|
| cic | 10 | 10 | 28.0 (7.3e-33) | 6/6 | 0.30 |
| cic | 10 | 5 | 24.4 (7.2e-21) | 5/6 | 0.66 |
| cic | 20 | 20 | 21.4 (3.1e-32) | 6/6 | 0.36 |
| cic | 20 | 5 | 9.8 (2.9e-05) | 5/6 | 1.27 |
| edge | 10 | 10 | 35.9 (2.2e-49) | 6/6 | 0.22 |
| edge | 10 | 5 | 36.8 (7.1e-50) | 5/6 | 0.80 |
| edge | 20 | 20 | 33.7 (1.4e-49) | 5/6 | 0.19 |
| edge | 20 | 5 | 31.1 (4.3e-48) | 4/6 | 2.42 |
| unsw | 10 | 10 | 28.4 (1.5e-45) | 9/9 | 0.34 |
| unsw | 10 | 5 | 28.6 (2.1e-42) | 7/9 | 0.58 |
| unsw | 20 | 20 | 25.4 (4.3e-43) | 8/9 | 0.33 |
| unsw | 20 | 5 | 22.6 (1.2e-34) | 9/9 | 1.62 |

- Class mix transfers: an attacker who wrongly assumes K = 5 keeps most of the T1 leak on Edge and UNSW (Edge K20 31.1% vs 33.7% matched; UNSW K20 22.6% vs 25.4%) but loses more than half on CIC at K = 20 (9.8% vs 21.4%). Presence (T2) stays 4-9 significant targets.
- Client size does not transfer: median absolute % error of n rises from 0.36 to 1.27 (CIC), 0.19 to 2.42 (Edge), 0.33 to 1.62 (UNSW) at K = 20. T3 'relative reduction' stays positive only because the prior is mismatched too; use MAPE for this row.

## 2. Detection utility of the federated detector vs K (notebook 06a)

n_k-weighted ensemble of the local LightGBM models on the whole test pool; mean over federations (K = 5: 5 federations of partition 2; K = 10: 10; K = 20: 5). Centralized = one LightGBM on the whole client pool. Defenses act only on the phi uploads, so these numbers are the same under every defense in this pipeline.

| dataset | K | alpha | federations | acc | macro-F1 | macro AUC | gap acc | gap F1 |
|---|---|---|---|---|---|---|---|---|
| cic | 5 | 0.1 | 5 | 0.9032 ± 0.0950 | 0.4674 ± 0.0948 | 0.9662 | -0.0862 | -0.2918 |
| cic | 5 | 0.5 | 5 | 0.9818 ± 0.0046 | 0.6403 ± 0.0478 | 0.9929 | -0.0075 | -0.1189 |
| cic | 5 | 1.0 | 5 | 0.9867 ± 0.0021 | 0.6817 ± 0.0279 | 0.9950 | -0.0027 | -0.0776 |
| cic | 10 | 0.1 | 10 | 0.8046 ± 0.1230 | 0.4154 ± 0.1072 | 0.9814 | -0.1847 | -0.3438 |
| cic | 10 | 0.5 | 10 | 0.9850 ± 0.0025 | 0.6657 ± 0.0176 | 0.9935 | -0.0043 | -0.0936 |
| cic | 10 | 1.0 | 10 | 0.9860 ± 0.0009 | 0.6736 ± 0.0061 | 0.9952 | -0.0034 | -0.0856 |
| cic | 20 | 0.1 | 5 | 0.8154 ± 0.1231 | 0.3707 ± 0.1545 | 0.9812 | -0.1740 | -0.3886 |
| cic | 20 | 0.5 | 5 | 0.9842 ± 0.0010 | 0.6583 ± 0.0077 | 0.9929 | -0.0051 | -0.1009 |
| cic | 20 | 1.0 | 5 | 0.9854 ± 0.0001 | 0.6671 ± 0.0033 | 0.9946 | -0.0040 | -0.0922 |
| edge | 5 | 0.1 | 5 | 0.7983 ± 0.0547 | 0.7425 ± 0.0864 | 0.9736 | -0.0778 | -0.1070 |
| edge | 5 | 0.5 | 5 | 0.8764 ± 0.0018 | 0.8656 ± 0.0048 | 0.9873 | +0.0003 | +0.0162 |
| edge | 5 | 1.0 | 5 | 0.8774 ± 0.0017 | 0.8694 ± 0.0061 | 0.9899 | +0.0013 | +0.0200 |
| edge | 10 | 0.1 | 10 | 0.7588 ± 0.0573 | 0.6898 ± 0.0929 | 0.9745 | -0.1173 | -0.1596 |
| edge | 10 | 0.5 | 10 | 0.8753 ± 0.0027 | 0.8702 ± 0.0047 | 0.9861 | -0.0008 | +0.0208 |
| edge | 10 | 1.0 | 10 | 0.8765 ± 0.0014 | 0.8709 ± 0.0025 | 0.9894 | +0.0004 | +0.0215 |
| edge | 20 | 0.1 | 5 | 0.8315 ± 0.0149 | 0.7746 ± 0.0258 | 0.9749 | -0.0446 | -0.0749 |
| edge | 20 | 0.5 | 5 | 0.8755 ± 0.0020 | 0.8682 ± 0.0063 | 0.9848 | -0.0006 | +0.0187 |
| edge | 20 | 1.0 | 5 | 0.8742 ± 0.0016 | 0.8695 ± 0.0020 | 0.9885 | -0.0019 | +0.0201 |
| unsw | 5 | 0.1 | 5 | 0.7066 ± 0.0496 | 0.3808 ± 0.0358 | 0.9462 | -0.0796 | -0.2102 |
| unsw | 5 | 0.5 | 5 | 0.7928 ± 0.0051 | 0.5399 ± 0.0265 | 0.9636 | +0.0066 | -0.0511 |
| unsw | 5 | 1.0 | 5 | 0.8019 ± 0.0026 | 0.5492 ± 0.0123 | 0.9672 | +0.0157 | -0.0418 |
| unsw | 10 | 0.1 | 10 | 0.6615 ± 0.0703 | 0.3010 ± 0.0898 | 0.9406 | -0.1247 | -0.2901 |
| unsw | 10 | 0.5 | 10 | 0.7901 ± 0.0108 | 0.4983 ± 0.0235 | 0.9650 | +0.0039 | -0.0928 |
| unsw | 10 | 1.0 | 10 | 0.8017 ± 0.0016 | 0.5210 ± 0.0108 | 0.9678 | +0.0155 | -0.0700 |
| unsw | 20 | 0.1 | 5 | 0.6969 ± 0.0837 | 0.3349 ± 0.0889 | 0.9448 | -0.0893 | -0.2561 |
| unsw | 20 | 0.5 | 5 | 0.7954 ± 0.0030 | 0.4860 ± 0.0173 | 0.9654 | +0.0092 | -0.1051 |
| unsw | 20 | 1.0 | 5 | 0.7963 ± 0.0018 | 0.5019 ± 0.0031 | 0.9664 | +0.0101 | -0.0891 |

Centralized reference (acc / macro-F1 / macro AUC): CICIoT2023 0.9894 / 0.7592 / 0.9975; Edge-IIoTset 0.8761 / 0.8494 / 0.9912; UNSW-NB15 0.7862 / 0.5911 / 0.9716.

- At alpha 0.5 and 1.0, K barely changes accuracy (within 0.006 of each other per dataset and alpha) and macro-F1 moves by at most 0.054 (UNSW alpha 0.5). At alpha 0.1 accuracy is 0.045 to 0.185 below centralized with large spread across federations (sd 0.015 to 0.123).
- Federated macro-F1 is below centralized for CIC and UNSW at every setting; for Edge at alpha 0.5 and 1.0 it is slightly above (gap +0.016 to +0.022), and UNSW accuracy at alpha 0.5/1.0 is 0.004 to 0.016 above centralized while its macro-F1 is lower. Report both metrics; do not claim federated beats centralized.

## 3. Top-k size sweep at K = 5, 1,000 shadows (notebook 06a)

| dataset | kind | k | T1 % | T2 | fid |
|---|---|---|---|---|---|
| cic | idx | 1 | 2.1 (2.1e-05) | 2/6 | 0.33 |
| cic | idx | 3 | 8.0 (4.3e-08) | 1/6 | 0.59 |
| cic | idx | 5 | 13.4 (1.1e-09) | 3/6 | 0.73 |
| cic | idx | 10 | 8.1 (1.6e-08) | 5/6 | 0.85 |
| cic | idx | 20 | 7.8 (1.3e-05) | 1/6 | 0.93 |
| cic | none | - | 39.1 (1.1e-41) | 6/6 | 1.00 |
| cic | val | 1 | 8.2 (9.0e-07) | 0/6 | 0.33 |
| cic | val | 3 | 24.6 (1.1e-26) | 3/6 | 0.59 |
| cic | val | 5 | 28.9 (9.6e-29) | 4/6 | 0.73 |
| cic | val | 10 | 30.6 (3.5e-33) | 5/6 | 0.86 |
| cic | val | 20 | 36.9 (1.0e-38) | 6/6 | 0.97 |
| edge | idx | 1 | 3.1 (0.012) | 0/6 | 0.33 |
| edge | idx | 3 | 13.3 (2.0e-31) | 2/6 | 0.62 |
| edge | idx | 5 | 14.6 (2.0e-42) | 1/6 | 0.77 |
| edge | idx | 10 | 13.7 (1.2e-36) | 1/6 | 0.87 |
| edge | idx | 20 | 9.3 (3.3e-26) | 4/6 | 0.88 |
| edge | none | - | 43.5 (6.5e-51) | 6/6 | 1.00 |
| edge | val | 1 | 5.3 (6.1e-22) | 1/6 | 0.33 |
| edge | val | 3 | 17.4 (2.7e-42) | 1/6 | 0.62 |
| edge | val | 5 | 22.9 (2.9e-49) | 2/6 | 0.77 |
| edge | val | 10 | 36.7 (6.1e-51) | 4/6 | 0.88 |
| edge | val | 20 | 43.4 (6.7e-51) | 6/6 | 0.99 |
| unsw | idx | 1 | 14.4 (3.5e-24) | 0/9 | 0.38 |
| unsw | idx | 3 | 16.8 (1.3e-24) | 1/9 | 0.57 |
| unsw | idx | 5 | 15.3 (2.9e-15) | 1/9 | 0.68 |
| unsw | idx | 10 | 15.7 (2.0e-17) | 4/9 | 0.83 |
| unsw | idx | 20 | 12.6 (6.3e-10) | 2/9 | 0.94 |
| unsw | none | - | 35.8 (1.7e-48) | 8/9 | 1.00 |
| unsw | val | 1 | 16.0 (3.9e-24) | 0/9 | 0.38 |
| unsw | val | 3 | 26.7 (3.3e-35) | 1/9 | 0.57 |
| unsw | val | 5 | 30.2 (1.6e-40) | 2/9 | 0.69 |
| unsw | val | 10 | 34.9 (3.5e-45) | 6/9 | 0.84 |
| unsw | val | 20 | 35.7 (1.7e-48) | 6/9 | 0.97 |

- Indices with values: leakage climbs with k toward no defense (CIC k = 20: 36.9% vs 39.1%; Edge 43.4% vs 43.5%).
- Indices only: leakage is highest at k = 3 or 5 and lower at k = 20, while fidelity keeps rising; k = 20 gives fid 0.93 / 0.88 / 0.94 with T1 7.8 / 9.3 / 12.6% (CIC / Edge / UNSW). Among all non-cryptographic settings of Steps 5 and 6 with fidelity >= 0.85, top-20 indices has the lowest T1 on every dataset (next lowest: CIC quant_b4 26.4%, Edge top-10 indices 13.7%, UNSW dp_rec_q90_eps1 26.3%). But every k still leaks significantly in T1 (all p <= 0.012) and some T2 targets stay significant (k = 20: 1/6, 4/6, 2/9). It is a mitigation, not a defense.
- k = 1 (one index per client) still leaks: T1 2.1% (CIC), 3.1% (Edge), 14.4% (UNSW).

## 4. Shadow budget up to 2,000 (notebook 06b, no defense)

| shadows | T1 % CICIoT2023 | T1 % Edge-IIoTset | T1 % UNSW-NB15 | T2 CICIoT2023 | T2 Edge-IIoTset | T2 UNSW-NB15 |
|---|---|---|---|---|---|---|
| 125 | 28.7 | 31.5 | 24.7 | 4/6 | 4/6 | 4/9 |
| 250 | 31.7 | 39.8 | 30.4 | 4/6 | 4/6 | 5/9 |
| 500 | 35.0 | 42.3 | 33.4 | 5/6 | 4/6 | 6/9 |
| 1000 | 39.1 | 43.5 | 35.8 | 6/6 | 6/6 | 8/9 |
| 1500 | 40.9 | 43.8 | 37.7 | 6/6 | 6/6 | 8/9 |
| 2000 | 42.4 | 43.7 | 38.6 | 6/6 | 6/6 | 8/9 |

Paired test, 2,000 vs 1,000 shadows on the same 300 victims (class-mix error): CICIoT2023 error cut 5.3% (p = 1.6e-09); Edge-IIoTset error cut 0.4% (p = 0.923); UNSW-NB15 error cut 4.4% (p = 1.2e-11).

- CIC and UNSW still gain from more shadows (curve not flat at 2,000), Edge is flat from 1,000. So the Step 4/5 numbers (1,000 shadows) are a lower bound on what a stronger attacker gets for CIC and UNSW. Mean primary T2 AUC also rises (CIC 0.862 -> 0.879, Edge 0.797 -> 0.839), Holm counts stay 6/6, 6/6, 8/9.

## 5. Defenses at 2,000 shadows vs notebook 05 at 1,000 (notebook 06b)

| dataset | defense | T1 % @1000 | T1 % @2000 | paired cut % | T2 1000 -> 2000 | fid |
|---|---|---|---|---|---|---|
| cic | none | 39.1 (1.1e-41) | 42.4 (2.2e-42) | 5.3 (1.6e-09) | 6 -> 6 of 6 | 1.00 |
| cic | secagg | -2.0 (0.891) | -1.6 (0.337) | 0.3 (0.457) | 0 -> 0 of 6 | 1.00 |
| cic | topk_idx_k5 | 13.4 (1.1e-09) | 13.7 (2.4e-10) | 0.1 (0.638) | 3 -> 4 of 6 | 0.73 |
| cic | quant_b1 | 10.4 (2.8e-11) | 10.2 (1.8e-11) | -0.4 (0.311) | 1 -> 1 of 6 | 0.47 |
| cic | dp_rec_q50_eps0.1 | 5.9 (3.2e-12) | 5.7 (1.4e-10) | -0.4 (0.848) | 0 -> 0 of 6 | 0.35 |
| cic | dp_rec_q50_eps1 | 27.3 (2.0e-33) | 28.6 (1.8e-34) | 1.6 (0.026) | 4 -> 4 of 6 | 0.83 |
| cic | dp_up_eps10 | 0.4 (0.249) | 1.1 (0.021) | 0.6 (0.161) | 0 -> 0 of 6 | 0.18 |
| cic | dp_up_eps100 | 17.9 (1.3e-25) | 18.0 (2.1e-24) | -0.1 (0.946) | 0 -> 2 of 6 | 0.65 |
| edge | none | 43.5 (6.5e-51) | 43.7 (6.1e-51) | 0.4 (0.923) | 6 -> 6 of 6 | 1.00 |
| edge | secagg | 0.2 (0.344) | 0.4 (0.062) | 0.2 (0.570) | 0 -> 0 of 6 | 1.00 |
| edge | topk_idx_k5 | 14.6 (2.0e-42) | 14.6 (2.0e-39) | -0.0 (0.911) | 1 -> 0 of 6 | 0.77 |
| edge | quant_b1 | 13.8 (4.8e-36) | 13.8 (6.5e-36) | 0.1 (0.667) | 0 -> 0 of 6 | 0.56 |
| edge | dp_rec_q50_eps0.1 | 4.5 (4.7e-20) | 4.7 (8.9e-22) | 0.3 (0.264) | 0 -> 0 of 6 | 0.49 |
| edge | dp_rec_q50_eps1 | 32.4 (8.0e-50) | 33.1 (2.0e-50) | 1.2 (0.008) | 1 -> 2 of 6 | 0.81 |
| edge | dp_up_eps10 | 0.2 (0.982) | 0.3 (0.385) | 0.1 (0.748) | 0 -> 0 of 6 | 0.28 |
| edge | dp_up_eps100 | 14.9 (9.3e-46) | 15.9 (1.2e-45) | 1.3 (8.8e-05) | 1 -> 1 of 6 | 0.72 |
| unsw | none | 35.8 (1.7e-48) | 38.6 (5.5e-49) | 4.4 (1.2e-11) | 8 -> 8 of 9 | 1.00 |
| unsw | secagg | -1.4 (0.472) | -2.6 (0.050) | -1.2 (0.307) | 0 -> 0 of 9 | 1.00 |
| unsw | topk_idx_k5 | 15.3 (2.9e-15) | 15.6 (1.8e-16) | 0.4 (0.653) | 1 -> 1 of 9 | 0.68 |
| unsw | quant_b1 | 22.4 (2.4e-27) | 23.6 (8.0e-29) | 1.5 (0.022) | 0 -> 0 of 9 | 0.59 |
| unsw | dp_rec_q50_eps0.1 | 7.4 (3.8e-14) | 7.6 (4.3e-13) | 0.3 (0.394) | 0 -> 0 of 9 | 0.38 |
| unsw | dp_rec_q50_eps1 | 29.7 (1.1e-43) | 31.8 (6.4e-44) | 3.0 (3.1e-06) | 3 -> 4 of 9 | 0.92 |
| unsw | dp_up_eps10 | 0.9 (0.085) | 0.4 (0.155) | -0.5 (0.665) | 0 -> 0 of 9 | 0.14 |
| unsw | dp_up_eps100 | 18.3 (4.1e-31) | 19.0 (2.9e-32) | 0.9 (0.125) | 1 -> 1 of 9 | 0.71 |

- Doubling the attacker's shadows does not break any defense that held in Step 5: secure aggregation stays non-significant in T1 on all datasets (CIC -1.6%, Edge 0.4%, UNSW -2.6%) with 0 T2 targets; upload-level DP eps 10 stays at or below 1.2% with 0 T2 targets.
- One new borderline result: CIC upload-level DP eps 10 now has a small significant T1 (1.1%, p = 0.021); its paired change vs 1,000 shadows is not significant (p = 0.161). Report it as 'about 1%' rather than 'zero'.
- Where the attacker gains, the gain is small: record-level DP eps 1 (+1.6, +1.2, +3.0% error cut; p 0.026, 0.008, 3e-6), Edge upload DP eps 100 (+1.3%, p 9e-5), UNSW 1-bit quantisation (+1.5%, p 0.022). Primary T2 counts change by at most 2 (CIC upload DP eps 100: 0 -> 2).

## 6. Auxiliary-data mismatch (notebook 06b, 500 shadows, no defense)

The attacker's auxiliary pool keeps only 50% or 25% of the rows of every class with fewer than 1,500 client-pool rows (CIC: BruteForce, Recon, Spoofing, Web; Edge: Fingerprinting, MITM; UNSW: Analysis, Backdoor, Shellcode, Worms; seed 9.5M). Compared with the first 500 full-pool shadows on the same victims.

| dataset | setting | T1 % | paired cut % vs full | T2 | mean T2 AUC |
|---|---|---|---|---|---|
| cic | shadows500 | 35.0 (7.2e-40) | - | 5/6 | 0.847 |
| cic | aux_mm50 | 37.0 (5.9e-40) | 3.2 (0.003) | 5/6 | 0.817 |
| cic | aux_mm25 | 34.6 (2.1e-41) | -0.6 (0.866) | 4/6 | 0.795 |
| edge | shadows500 | 42.3 (6.7e-51) | - | 4/6 | 0.764 |
| edge | aux_mm50 | 37.2 (1.0e-43) | -8.9 (1.3e-04) | 6/6 | 0.816 |
| edge | aux_mm25 | 23.6 (3.7e-16) | -32.6 (4.7e-11) | 5/6 | 0.751 |
| unsw | shadows500 | 33.4 (4.7e-47) | - | 6/9 | 0.737 |
| unsw | aux_mm50 | 33.7 (9.5e-40) | 1.0 (0.534) | 7/9 | 0.731 |
| unsw | aux_mm25 | 31.5 (8.0e-46) | -2.4 (0.009) | 6/9 | 0.698 |

- The attack survives a poorer auxiliary pool on all three datasets: T1 stays significant (p <= 4e-16) and 4 to 7 primary T2 targets stay Holm-significant.
- CIC is robust (50%: slightly better, +3.2% error cut, p 0.003; 25%: no change). UNSW loses a little at 25% (-2.4%, p 0.009). Edge loses most: T1 42.3% -> 37.2% (50%) -> 23.6% (25%).
- Diagnostic (`tab_aux_mismatch_class_shift_diagnostic.csv`, means over all 350 victims): at 25% the Edge predictions that change most are for common classes, mainly Ransomware (mean predicted share 0.149 vs 0.071 with the full pool; prior 0.066; mean absolute change 0.100), while the two thinned classes change little (Fingerprinting 0.006, MITM 0.002). We did not test the cause further; a safe wording is that shadow federations built from a poorer pool cover the victims' explanation patterns less well.

## 7. Figures (paper drafts)

![Leakage and fidelity vs K](figures/fig_k_ablation.png)

**Figure (K ablation).** Class-mix leakage (a) and fidelity of the server's global explanation (b) for five defenses as the number of clients per federation grows from 5 to 20. Each point pools 300 non-IID victim clients (alpha 0.1, 0.5, 1.0) attacked with 500 shadow clients built at the same K; adaptive attacker. Leakage without defense falls with K but stays above 21% on every dataset; secure aggregation stays at or below 1.4%. Fidelity of every perturbation defense rises with K. All 28 defenses: `tab_k_ablation_all_defenses.csv`.

![Shadow budget and auxiliary mismatch](figures/fig_shadow_budget_mismatch.png)

**Figure (attacker knowledge).** (a) Class-mix leakage and (c) mean AUC of the pre-registered presence targets as the attacker's shadow budget grows from 125 to 2,000 clients (no defense, same 300 non-IID victims). (b) Class-mix leakage at 500 shadows when the attacker's auxiliary pool keeps only 50% or 25% of the rows of rare classes. CICIoT2023 and UNSW-NB15 still gain at 2,000 shadows; Edge-IIoTset is flat after 1,000 but is the most sensitive to a poor auxiliary pool.

![Top-k size trade-off](figures/fig_topk_tradeoff.png)

**Figure (top-k sizes).** Privacy-fidelity trade-off of top-k sharing for k = 1, 3, 5, 10, 20 at K = 5 with 1,000 shadows. Sharing indices with values approaches no defense as k grows; sharing indices only keeps leakage between 2% and 17% at every k while fidelity reaches 0.88 to 0.94 at k = 20. Leakage is significant for every k.

## 8. How to use these results in the paper

- Main text numbers stay where they were: attack (channel E) from Step 4, defense comparison at K = 5 from Step 5. Step 6 supports robustness claims: (i) leakage persists for K up to 20, (ii) the defense ranking holds for K up to 20 and with 2,000 shadows, (iii) DP fidelity improves with K but no DP setting gives fidelity >= 0.9 without significant leakage, (iv) leakage is a lower bound for CIC and UNSW (budget curve still rising), (v) the attack survives a poorer auxiliary pool, (vi) detection utility of the plain federation.
- Top-20 indices is worth one paragraph in the discussion as a practical mitigation (best fidelity-leakage point among non-cryptographic options) with the caveat that it still leaks.
- Wording rules: say 'presence targets stay significant at larger K' (not 'leak more'); say 'about 1%' for CIC upload DP eps 10 at 2,000 shadows; for upload DP eps 1 say 'no gain over the prior'.
- Limitations to state (not run, results frozen): no published attack baseline re-implemented (closest is our Ms channel); per-class phi not tested; CIC without the iat feature not tested; DP-trained local models not tested; auxiliary data from a different dataset not tested; K only up to 20; LightGBM only; DP guarantees hold with the model fixed (as in Step 5).

## 9. Files

Tables (`tables/`): `tab_aux_mismatch.csv`, `tab_aux_mismatch_class_shift_diagnostic.csv`, `tab_aux_mismatch_pool_counts.csv`, `tab_budget_curve_none.csv`, `tab_defenses_2000_vs_1000_shadows.csv`, `tab_k_ablation_all_defenses.csv`, `tab_k_ablation_key_defenses.csv`, `tab_k_t2_primary_targets_none.csv`, `tab_topk_sweep_K5_1000shadows.csv`, `tab_transfer_K5_shadows.csv`, `tab_utility_vs_K.csv`.
Figures (`figures/`): `fig_k_ablation.png`, `fig_shadow_budget_mismatch.png`, `fig_topk_tradeoff.png`. Analysis code: `nb06_analysis_code.ipynb`.
