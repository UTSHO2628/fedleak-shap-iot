# Notebook 02, real Kaggle run (audit mode): analysis

Source: `step2_nb02_report.zip` uploaded by Utsho on 16 Dec 2026 (run created 2026-12-16T07:04Z, 15.5 min, run mode audit:
alpha 0.5, K 5, seeds 42/1/2/3/4, 2 partitions per seed, 150 victim clients over 3 datasets).
Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.2.1.
Victim rows come from the client pool only (largest index + 1 equals the client pool size of notebook 01 for all 30 partitions).

## 1. H4 summary (from h4_summary.csv)

| dataset | clients | n_train_exact_rate | n_abs_err_max | n_mape | Yk_model_equals_data_rate | pure_prop_mae | ls_prop_mae | pure_count_mape_ge20 | ls_count_mape_ge20 | pure_count_mae_lt20 | ls_count_mae_lt20 | pure_absent_called_present | unweighted_max_abs_count_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cic | 50 | 1.0 | 0.5 | 0.0 | 0.94 | 0.0023 | 0.0118 | 0.1098 | 0.4011 | 21.3208 | 6.4741 | 0.0 | 0.0209 |
| edge | 50 | 1.0 | 0.5 | 0.0 | 0.96 | 0.0003 | 0.0045 | 0.0176 | 0.1846 | 8.1054 | 6.9173 | 0.0 | 0.01 |
| unsw | 50 | 1.0 | 0.5 | 0.0 | 0.98 | 0.0058 | 0.0176 | 0.1784 | 0.5974 | 23.6694 | 15.9913 | 0.0 | 0.0083 |

- n_train is read exactly from the model for 150 of 150 clients; n_k within 0.5 record after inverting the 80/20 split.
- Y_k from `classes_` equals the client's class set for 47/50 (CIC), 48/50 (Edge), 49/50 (UNSW).
  All 6 mismatches are clients holding a class with a single record that went to the local validation split.
- Unweighted training (15 clients): largest class-count error 0.0209 records, so exact.
- The LS estimator is worse than the pure-leaf estimator in every class-size bin of 20 rows or more; use the pure-leaf one.

## 2. Class-count read-out by class size (pure-leaf estimator, training-split counts)

Mean absolute percentage error:

| bin | cic | edge | unsw |
|---|---|---|---|
| 1-19 | 8.8019 | 3.0706 | 8.0758 |
| 20-99 | 0.5016 | 0.0772 | 0.4222 |
| 100-999 | 0.0177 | 0.0028 | 0.1486 |
| >=1000 | 0.0056 | 0.0021 | 0.0404 |

Median absolute percentage error:

| bin | cic | edge | unsw |
|---|---|---|---|
| 1-19 | 2.0 | 0.0 | 0.9867 |
| 20-99 | 0.0178 | 0.0021 | 0.0505 |
| 100-999 | 0.0056 | 0.0014 | 0.038 |
| >=1000 | 0.0034 | 0.0012 | 0.033 |

Classes with 1 to 19 training rows cannot fill a leaf (min_child_samples 20) and are overestimated
(mean estimate vs truth: CIC 28.6 vs 6.4;
Edge 16.0 vs 8.2;
UNSW 27.7 vs 7.7).
Full table: `h4_count_error_by_class_size.csv`.

## 3. Sanitisation check (from sanitisation_check.csv)

| dataset | max_abs_pred_diff | bytes_before | bytes_after | pickle_bytes | phi_bytes | n_train_true | n_train_hat_original | n_train_hat_sanitised | shap_on_sanitised_finite_share | pickle_over_phi |
|---|---|---|---|---|---|---|---|---|---|---|
| cic | 0.0 | 2146367 | 1297394 | 2149735 | 176 | 1751 | 1751 | 0 | 0.3835227272727273 | 12214.0 |
| edge | 0.0 | 3066684 | 1878794 | 3070152 | 148 | 11416 | 11416 | 0 | 0.5855855855855856 | 20744.0 |
| unsw | 0.0 | 4263743 | 2604292 | 4267652 | 168 | 18992 | 18992 | 0 | 0.1523809523809524 | 25403.0 |

- Predictions identical after sanitising (max difference 0.0); the n_train read-out drops from exact to 0.
- TreeSHAP on the sanitised model gives finite values for only part of the entries, so phi must be computed before sanitising.
- Still visible after sanitising: `classes_` and num_class (Y_k, so T2 presence), leaf values, and the number of trees,
  which follows client size:

| dataset | spearman_ntrain_ntrees | p |
|---|---|---|
| cic | 0.566 | 1.8e-05 |
| edge | 0.275 | 0.053 |
| unsw | 0.826 | 1.6e-13 |

## 4. Utility and explanation faithfulness (partitions.csv, oracle_*.npz)

| dataset | fl_acc | oracle_acc | fl_f1 | oracle_f1 | scs_own_spearman | scs_ref_spearman |
|---|---|---|---|---|---|---|
| cic | 0.9844 | 0.9895 | 0.6732 | 0.7897 | 0.9725 | 0.9721 |
| edge | 0.8751 | 0.8778 | 0.8656 | 0.8514 | 0.9834 | 0.9836 |
| unsw | 0.784 | 0.7853 | 0.5141 | 0.5928 | 0.9202 | 0.9232 |

These use the Paper 2 data protocol (dedup, pooled UNSW); do not compare them with Paper 1 tables.

## 5. Runtime (timing_summary.csv)

| dataset | clients | n_median | t_train_median | t_shap_own_median | t_shap_ref_median | t_total_median | sec_per_1000_rows | model_kb_median | hours_250_shadows | hours_1000_shadows | hours_2000_shadows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cic | 50 | 13213 | 1.564 | 1.163 | 1.147 | 3.916 | 0.056 | 2176.708 | 0.272 | 1.088 | 2.176 |
| edge | 50 | 11669 | 1.654 | 1.338 | 1.333 | 4.259 | 0.089 | 3142.25 | 0.296 | 1.183 | 2.366 |
| unsw | 50 | 11244 | 2.11 | 1.724 | 1.726 | 5.554 | 0.215 | 2636.139 | 0.386 | 1.543 | 3.085 |

Sum over the 3 datasets: 250 shadows 0.95 h, 1000 shadows 3.81 h, 2000 shadows 7.63 h.

## 6. T2 (rare-class presence) feasibility, K = 5 (presence_feasibility.csv, classes with pool count below 1500)

| dataset | cls | pool_count | p_hold_ge1_alpha0.1 | p_hold_ge1_alpha0.5 | p_hold_ge20_alpha0.5 | p_hold_ge20_alpha1.0 |
|---|---|---|---|---|---|---|
| cic | BruteForce | 39 | 0.518 | 0.845 | 0.111 | 0.055 |
| cic | Web | 75 | 0.542 | 0.881 | 0.295 | 0.296 |
| cic | Recon | 1059 | 0.633 | 0.971 | 0.793 | 0.94 |
| cic | Spoofing | 1454 | 0.663 | 0.979 | 0.823 | 0.945 |
| edge | MITM | 143 | 0.566 | 0.902 | 0.454 | 0.56 |
| edge | Fingerprinting | 340 | 0.618 | 0.948 | 0.648 | 0.801 |
| unsw | Worms | 69 | 0.553 | 0.887 | 0.271 | 0.263 |
| unsw | Shellcode | 581 | 0.624 | 0.963 | 0.702 | 0.859 |
| unsw | Backdoor | 751 | 0.634 | 0.969 | 0.776 | 0.9 |
| unsw | Analysis | 811 | 0.634 | 0.959 | 0.754 | 0.899 |

At alpha 0.5 nearly every client holds at least one record of each rare class (0.85 to 0.97), so presence at one record
gives few negatives. Balanced T2 settings: presence of at least one record at alpha 0.1 (0.52 to 0.66), or holding at least
20 records at alpha 0.5. All K values: `t2_presence_feasibility_rare_classes.csv`.
