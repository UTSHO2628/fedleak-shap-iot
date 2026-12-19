# Notebook 05 real Kaggle run: defenses (Step 5)

Source: `step5_nb05_report.zip` (Utsho's Kaggle run, created 17 Dec 2026 22:13 UTC, 306.1 min, run mode main, core
0.4.0; Python 3.13.18, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1). Every number below comes from that zip; the
tables in this folder were computed from it. Analysis date 18 Dec 2026.

## 1. Run integrity

- Complete: 350 victims per dataset (100 each at alpha 0.1, 0.5, 1.0 and 50 at alpha 100), 1,000 shadows used per
  dataset (CIC has 1,048 on disk; the notebook uses the first 1,000, as in Step 4). All 28 defenses ran with the adaptive
  attacker on all three datasets, and the 16 DP settings also with the non-adaptive attacker. Fidelity: 70 federations
  per dataset (60 non-IID).
- Same clients as Step 4: the notebook compared 271 files (4,098 clients) with the attached notebook 04 output: every
  n_k equal, max |phi difference| 2.6e-04. Against the notebook 04 zip analysed on 17 Dec, 21 of
  4,098 clients differ (18 by more than 1e-6; 17 of them UNSW), largest difference 7.8e-05 of the client's phi
  total. Cause: LightGBM's multithreaded training on Kaggle is not bit-reproducible for a few clients. Effect is tiny
  (section 2).
- Clip bounds from 25 calibration clients per dataset (7,500 records, auxiliary pool, never victims):
  C_rec q50 CIC 1.569, Edge 1.737, UNSW 2.347;
  q90 3.169, 2.199, 3.212;
  C_up 1.825, 1.735, 2.439.
- Time: clients 3.3 to 4.7 s median; defense stage 12.5 (CIC), 12.4 (Edge), 17.6 (UNSW) min. Total 306.1 min, well
  under the 10 h cut-off.

## 2. The undefended row reproduces Step 4 channel E

- T1 (relative MAE reduction vs prior): CIC and Edge identical to Step 4 in all groups; UNSW within 0.6 points in the
  non-IID groups (1.4 points at alpha 100). Primary T2: 20/21 Holm-significant in both runs, same miss (UNSW Backdoor
  alpha 1.0); largest AUC difference 0.061 (same target). Files: `none_vs_step4_E_T1.csv`,
  `none_vs_step4_E_T2_primary.csv`.
- For the paper: quote Step 4 for channel E; use Step 5 for comparisons between defenses (same run, same victims).

## 3. Main table: adaptive attacker (attacker knows the defense and trains on defended shadows)

T1 sig = non-IID settings (3 datasets x alpha 0.1/0.5/1.0, 100 victims each) where the class-mix error is below the
prior mean with paired Wilcoxon p < 0.05 (no correction: this makes it harder, not easier, to call a defense
effective). T1 reduction = range over those 9 settings. T2 Holm = the 21 pre-registered ">= 20 records" targets with
Holm p < 0.05 (per dataset, defense and attacker). T3 sig = settings where log n_k error is below the prior median
(p < 0.05). Fidelity = mean over the 60 non-IID federations per dataset (180 in total) of Spearman rho between the
server's global explanation from the defended uploads and the undefended one (`clean`) or the centralized reference
(`central`). File: `def_table_adaptive.csv`.

| Defense | T1 sig (of 9) | T1 reduction % | T2 Holm (of 21) | T2 AUC | T3 sig (of 9) | Fidelity rho clean | rho central | Jaccard@10 central |
|---|---|---|---|---|---|---|---|---|
| none (Step 4 channel E) | 9 | 27.8 to 53.1 | 20 | 0.54 to 0.96 | 8 | 1.00 | 0.95 | 0.78 |
| scale withheld | 9 | 26.2 to 48.5 | 19 | 0.61 to 0.96 | 9 | 1.00 | 0.95 | 0.78 |
| rank only | 9 | 22.7 to 34.1 | 16 | 0.53 to 0.95 | 7 | 0.97 | 0.93 | 0.77 |
| top-5 indices | 9 | 8.6 to 18.4 | 5 | 0.43 to 0.88 | 4 | 0.73 | 0.71 | 0.66 |
| top-10 indices | 9 | 5.4 to 22.0 | 10 | 0.23 to 0.86 | 2 | 0.85 | 0.83 | 0.75 |
| top-5 values | 9 | 19.8 to 36.2 | 8 | 0.48 to 0.82 | 8 | 0.73 | 0.71 | 0.68 |
| top-10 values | 9 | 23.0 to 40.7 | 15 | 0.58 to 0.87 | 8 | 0.86 | 0.83 | 0.78 |
| 8-bit | 9 | 27.2 to 49.5 | 19 | 0.58 to 0.94 | 9 | 0.99 | 0.95 | 0.77 |
| 4-bit | 9 | 24.2 to 39.7 | 15 | 0.54 to 0.94 | 6 | 0.94 | 0.90 | 0.76 |
| 2-bit | 9 | 15.0 to 30.9 | 8 | 0.53 to 0.78 | 5 | 0.81 | 0.78 | 0.72 |
| 1-bit | 9 | 6.0 to 24.3 | 1 | 0.42 to 0.71 | 3 | 0.54 | 0.53 | 0.40 |
| secure aggregation | 1 | -5.3 to 3.0 | 0 | 0.42 to 0.63 | 0 | 1.00 | 0.95 | 0.78 |
| record DP, C q50, clip only | 9 | 31.8 to 59.4 | 19 | 0.59 to 0.97 | 8 | 1.00 | 0.95 | 0.77 |
| record DP, C q50, eps 0.1 | 9 | 3.8 to 8.2 | 0 | 0.33 to 0.62 | 1 | 0.41 | 0.40 | 0.39 |
| record DP, C q50, eps 0.3 | 9 | 9.5 to 19.3 | 2 | 0.23 to 0.71 | 5 | 0.68 | 0.66 | 0.63 |
| record DP, C q50, eps 1 | 9 | 20.0 to 36.4 | 8 | 0.48 to 0.90 | 8 | 0.85 | 0.82 | 0.76 |
| record DP, C q50, eps 3 | 9 | 23.4 to 42.7 | 13 | 0.51 to 0.92 | 8 | 0.93 | 0.89 | 0.76 |
| record DP, C q50, eps 10 | 9 | 28.6 to 57.8 | 18 | 0.58 to 0.95 | 8 | 0.96 | 0.92 | 0.77 |
| record DP, C q90, clip only | 9 | 30.8 to 56.8 | 20 | 0.57 to 0.96 | 9 | 1.00 | 0.95 | 0.78 |
| record DP, C q90, eps 0.1 | 6 | 0.5 to 6.3 | 0 | 0.38 to 0.63 | 2 | 0.35 | 0.35 | 0.35 |
| record DP, C q90, eps 0.3 | 9 | 6.0 to 16.4 | 2 | 0.37 to 0.73 | 5 | 0.61 | 0.60 | 0.57 |
| record DP, C q90, eps 1 | 9 | 18.6 to 30.4 | 8 | 0.42 to 0.83 | 8 | 0.83 | 0.80 | 0.74 |
| record DP, C q90, eps 3 | 9 | 22.3 to 42.3 | 13 | 0.47 to 0.92 | 8 | 0.92 | 0.88 | 0.77 |
| record DP, C q90, eps 10 | 9 | 27.1 to 51.0 | 16 | 0.60 to 0.94 | 8 | 0.96 | 0.92 | 0.78 |
| upload DP, eps 1 | 0 | -2.1 to 0.5 | 0 | 0.14 to 0.60 | 0 | 0.03 | 0.03 | 0.15 |
| upload DP, eps 10 | 1 | -1.1 to 2.5 | 0 | 0.42 to 0.61 | 0 | 0.20 | 0.20 | 0.24 |
| upload DP, eps 100 | 9 | 10.7 to 21.5 | 2 | 0.43 to 0.89 | 7 | 0.69 | 0.67 | 0.66 |
| upload DP, eps 1000 | 9 | 25.0 to 41.4 | 14 | 0.51 to 0.91 | 8 | 0.94 | 0.90 | 0.79 |

## 4. Findings

1. **Changing the format does not protect.** Withholding the scale, rank-only and 8-bit or 4-bit quantisation keep
   T1 leakage in 9/9 settings (22.7 to 49.5%) and 15 to 19 of 21 T2 targets, at fidelity 0.94 to 1.00.
2. **Coarse releases reduce but do not remove leakage, and cost fidelity.** Top-5 indices: T1 9/9 (8.6 to 18.4%),
   T2 5/21, fidelity 0.73. 1-bit: T1 9/9 (6.0 to 24.3%), T2 1/21, fidelity 0.54.
3. **Record-level DP is the wrong unit for this threat.** Even at eps 0.1 (C at q50) the class mix still leaks in 9/9
   settings (3.8 to 8.2%), while fidelity falls to 0.41. It does remove the rare-class signal at eps 0.1 to 0.3 (T2 0 to
   2/21). Clipping alone (no noise) increased leakage over no defense in all 9 settings (q50: +0.2 to +6.3 points).
   Reason: record-level DP hides any one record, but the class mix is a property of the whole client data set.
4. **Upload-level (client-level) DP stops the attack only where the explanation becomes useless.** eps 1: T1 0/9,
   T2 0/21, T3 0/9, fidelity 0.03. eps 10: T1 1/9 (at most 2.5%), T2 0/21, fidelity 0.20. eps 100: T1 9/9 (10.7 to
   21.5%) at fidelity 0.69. eps 1000: close to no defense.
5. **Secure aggregation is the only tested defense that removes per-client leakage with no loss of fidelity.** T1 1/9
   (CIC alpha 1.0: 3.0% reduction, p = 0.025; the other 8 range from -5.3 to +0.5% and are not significant), T2 0/21
   (AUC 0.42 to 0.63), T3 0/9, fidelity 1.00 (the plain mean is unchanged by construction).
6. **No defense other than secure aggregation reaches fidelity >= 0.8 together with no significant T1 leakage** (Figure
   1). Format changes and DP trace roughly one shared curve of leakage against fidelity on all three datasets.

## 5. Adaptive vs non-adaptive attacker on DP releases

The non-adaptive attacker applies the clean-trained (Step 4 style) meta-models to the noisy release. File:
`def_table_nonadaptive_dp.csv`.

| DP setting | T1 sig adaptive / non-adaptive | T1 reduction % non-adaptive | T2 Holm adaptive / non-adaptive | T3 sig adaptive / non-adaptive |
|---|---|---|---|---|
| record DP, C q50, clip only | 9 / 9 | 28.8 to 56.7 | 19 / 18 | 8 / 7 |
| record DP, C q50, eps 0.1 | 9 / 1 | -103.7 to 6.1 | 0 / 0 | 1 / 0 |
| record DP, C q50, eps 0.3 | 9 / 4 | -98.6 to 18.0 | 2 / 7 | 5 / 0 |
| record DP, C q50, eps 1 | 9 / 6 | -85.0 to 32.3 | 8 / 11 | 8 / 3 |
| record DP, C q50, eps 3 | 9 / 7 | -51.6 to 42.1 | 13 / 14 | 8 / 6 |
| record DP, C q50, eps 10 | 9 / 8 | -2.2 to 56.1 | 18 / 17 | 8 / 7 |
| record DP, C q90, clip only | 9 / 9 | 28.5 to 54.2 | 20 / 20 | 9 / 8 |
| record DP, C q90, eps 0.1 | 6 / 1 | -100.0 to 2.9 | 0 / 0 | 2 / 0 |
| record DP, C q90, eps 0.3 | 9 / 3 | -96.3 to 13.9 | 2 / 3 | 5 / 0 |
| record DP, C q90, eps 1 | 9 / 6 | -79.6 to 30.6 | 8 / 10 | 8 / 2 |
| record DP, C q90, eps 3 | 9 / 7 | -56.1 to 36.3 | 13 / 13 | 8 / 7 |
| record DP, C q90, eps 10 | 9 / 8 | -19.8 to 49.6 | 16 / 15 | 8 / 8 |
| upload DP, eps 1 | 0 / 0 | -105.8 to -4.2 | 0 / 1 | 0 / 0 |
| upload DP, eps 10 | 1 / 0 | -103.7 to -2.5 | 0 / 0 | 0 / 0 |
| upload DP, eps 100 | 9 / 4 | -95.2 to 17.1 | 2 / 6 | 7 / 0 |
| upload DP, eps 1000 | 9 / 7 | -56.0 to 42.7 | 14 / 12 | 8 / 6 |

- For T1 the adaptive attacker is much stronger: the non-adaptive one sees noise as a shifted input and is often far
  worse than the prior (down to -105.8%). Record DP eps 0.1: 9/9 vs 1/9; upload DP eps 100: 9/9 vs 4/9.
- For T2 the non-adaptive attacker is sometimes stronger (AUC is rank-based, so the shift matters less): record DP
  q50 eps 0.3: 7/21 vs 2/21; eps 1: 11 vs 8; upload DP eps 100: 6 vs 2. At upload DP eps 1, one non-adaptive target
  (Edge MITM alpha 1.0, AUC 0.66) is Holm-significant.
- Paper point: a defense must be evaluated against both attackers; a non-adaptive evaluation alone would overstate DP
  protection for the class mix.

## 6. Near-IID control (alpha 100)

Use absolute errors. Edge: every setting is worse than the prior (no defense 0.0115 vs prior 0.0052), as in Step 4.
CIC and UNSW: secure aggregation still beats the prior (error 0.0186 vs 0.0287 CIC, 0.0135 vs 0.0209 UNSW; p < 0.001),
because the federation mean shows that the whole federation is near-IID. That is a federation-level property, not a
per-client one: secure aggregation does not hide what the federation as a whole looks like.

## 7. What to write in the paper (suggestion)

- Recommended defense: secure aggregation of the explanation vectors, so the server never sees a single client's phi_k.
  FedSHAP-IDS's n_k-weighted mean can run inside it (securely sum n_k phi_k and n_k). Cost: no per-client explanation
  for auditing; federation-level properties stay visible.
- Formal DP needs the client as the privacy unit and eps <= 10 to stop the attack, which destroys the explanation
  (fidelity <= 0.20). Record-level DP does not protect the class mix at any tested eps.
- Caveats to state: DP holds with the trained model fixed (only the explanation step is privatised); fidelity uses the
  plain mean; K = 5; one attacker family (ridge, logistic, extra trees).

## 8. Figures (in `figures/`, 7.2 in wide, PNG)

![Privacy vs fidelity of the 28 defenses](figures/fig_defense_tradeoff.png)

Figure 1. Class-mix leakage against explanation fidelity for all 28 defense settings, adaptive attacker. y: relative
reduction of the class-mix MAE vs the shadow prior mean over the 300 non-IID victims of each dataset; x: Spearman rho
between the federation's global explanation from the defended uploads and the undefended one, mean over 60 non-IID
federations. DP lines run from the smallest eps (left) to the largest; record-level lines end at clipping without
noise. Only secure aggregation sits at fidelity 1 with no leakage. Data: `fig_defense_tradeoff_data.csv`.

![DP leakage, adaptive vs non-adaptive attacker](figures/fig_dp_adaptive_vs_nonadaptive.png)

Figure 2. Leakage under DP against the privacy budget, adaptive (solid) vs non-adaptive (dashed) attacker. a: non-IID
settings (of 9) with significant class-mix leakage (paired Wilcoxon p < 0.05). b: pre-registered rare-class targets (of
21) with Holm p < 0.05. Record-level DP with C at the 50th percentile of per-record norms; the C at q90 curves are
similar (table in section 5). Data: `fig_dp_adaptive_vs_nonadaptive_data.csv`.

## 9. Files in this folder

`def_table_adaptive.csv`, `def_table_nonadaptive_dp.csv`, `none_vs_step4_E_T1.csv`, `none_vs_step4_E_T2_primary.csv`,
`fig_defense_tradeoff_data.csv`, `fig_dp_adaptive_vs_nonadaptive_data.csv`, `figures/`. The raw report zip is
`../step5_nb05_report.zip`.
