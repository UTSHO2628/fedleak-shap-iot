# Paper 2, Step 5: defenses (notebook 05)

> Design note of this step, written before its Kaggle run; status lines were added after the run. Paths refer to the
> working layout used during the project (`stepN/...`): in this repository the notebooks are in `notebooks/`, the shared
> code in `src/`, the builders in `build/`, the tests in `tests/`, the report zips in `kaggle_outputs/` and the analyses in
> `results/`. The Bangla Kaggle guides mentioned here were personal run instructions and are not included.

Status 18 Dec 2026: real Kaggle run done (306.1 min, complete). Report zip and analysis (draft paper tables, 2 figures)
in `kaggle_outputs/` (`nb05_analysis/NB05_real_run_analysis.md`). Headline: only secure aggregation removes per-client
leakage at full fidelity; upload-level DP needs eps <= 10 (fidelity <= 0.20); record-level DP leaves class-mix leakage
in 9/9 settings even at eps 0.1. Bangla Kaggle steps: `Kaggle_guide_nb05_bn.md`.

## 1. Files

| File | What it is |
|---|---|
| `05_defenses.ipynb` | the notebook Utsho runs on Kaggle (built; do not edit by hand) |
| `build/nb05_cells.py`, `build/build_nb05.py` | notebook source and builder; embeds `../step2/src/fedleak_core.py` (0.4.0) |
| `tests/test_core_partG.py` | unit checks of the new core part G (run from `step5/`: `python tests/test_core_partG.py ../step2/src`) |
| `tests/synthetic_test_log_step5.md` | synthetic test runs (no number there may appear in the paper) |
| `tests/make_tiled_nb05.py` | builds the full-size input for the attack-time test (synthetic only) |

Core 0.4.0 = 0.3.0 + part G. Parts A to F are unchanged (diff checked), so notebooks 01 to 04 behave as before.

## 2. Design (fixed before the run)

**Setting.** Explanation-only sharing (S2): the server sees only each client's released explanation. The attacker is
**adaptive**: it knows the defense and its parameters, runs its 1,000 shadow clients through the same defense (fresh
noise) and picks its meta-models by 5-fold CV on those defended shadows. For the DP settings the **non-adaptive**
attacker (meta-models trained on clean shadows, applied to the noisy release) is reported too.

**Clients.** The same 350 victims and 1,000 shadows per dataset as notebook 04 (same partitions, seeds and client
code). They are trained again because record-level DP needs each record's SHAP vector, which notebook 04 did not keep.
If notebook 04's output is added as input, the notebook compares every client with notebook 04 (same n_k, max |phi
difference|), so the undefended row of Step 5 reproduces Step 4.

**Defenses (28 settings, all applied to the uploaded phi_k)**

| Name | What the server receives |
|---|---|
| `none` | phi_k (Step 4 channel E) |
| `shape` | phi_k / sum(phi_k): the scale is withheld |
| `rank` | the rank of each feature (1 = most important) |
| `topk_idx_k5`, `topk_idx_k10` | only which features are in the top k |
| `topk_val_k5`, `topk_val_k10` | the top-k values, other features 0 |
| `quant_b8`, `quant_b4`, `quant_b2`, `quant_b1` | phi / max(phi) rounded to 2^b - 1 levels |
| `secagg` | secure aggregation: every client of a federation looks like the federation mean |
| `dp_rec_<q>_eps<e>` | record-level DP of the averaging step (below), q = q50 or q90, e = inf (clip only), 0.1, 0.3, 1, 3, 10 |
| `dp_up_eps<e>` | upload-level DP (below), e = 1, 10, 100, 1000 |

- **Record-level DP (`dp_rec`).** Client k's explanation is the mean over its m_k = min(300, n_k) explained records of
  v_r = mean over present classes of |SHAP(x_r)|. Each v_r is scaled to L1 norm at most C, then averaged. Replacing
  one record changes this mean by at most 2C/m_k in L1, so Laplace noise of scale 2C/(m_k eps) per feature gives
  eps-DP for the records of that client **with the trained model held fixed**. The model itself is not made private;
  the paper must say so. C is a public bound: the 50th or 90th percentile of per-record norms over calibration clients
  drawn from the auxiliary pool (seeds 9,000,000+, 5 partitions), never from the victims.
- **Upload-level DP (`dp_up`).** The whole phi_k is scaled to L1 norm at most C_up (median phi_k norm of the
  calibration clients) and Laplace noise of scale 2 C_up / eps is added: eps-DP for replacing the client's whole data
  set, again with the model fixed.
- Noise is drawn per (dataset, defense, role) from a fixed seed, so a rerun gives the same numbers.
- The attacker gets the defended vector's shape and scale and, for the DP settings, also the raw signed values.
- Meta-model predictions are single-threaded (`predict_det`), so a rerun gives bit-identical tables (tested). The
  `none` row uses the same clients and features as Step 4 channel E, but Step 4 predicted in parallel, so tied T2
  cases can differ slightly: quote Step 4 for channel E and Step 5 for the comparison between defenses.

**Targets and statistics.** As in Step 4: T1 class mix (MAE and Jensen-Shannon divergence vs the prior mean), T2
presence of the pre-registered primary rare classes (at least 20 records; CIC Recon, Spoofing; Edge Fingerprinting,
MITM; UNSW Analysis, Backdoor, Shellcode), at-least-1-record targets as secondary, T3 log n_k. Victims are the test
unit: paired Wilcoxon, bootstrap CI, AUC with Mann-Whitney p, Holm over the 21 primary tests per dataset, defense and
attacker (`p_holm_primary`). New: TPR at 1% FPR for T2 (with fewer than 100 negatives this means no false positive).

**Fidelity (utility of the explanation).** For each victim federation (5 clients), the server's global explanation is
the plain mean of the defended uploads (n_k is withheld in S2; Borda score for `rank`). It is compared with the
undefended global explanation (`clean_*`) and with a centralized reference (`cen_*`: one class-balanced model on the
whole client pool, mean |SHAP| over 2,000 sampled rows): Spearman, Kendall, Jaccard@5, Jaccard@10, top-1 match.
Detection accuracy is unchanged by every defense, because the detector is never modified.

## 3. Cost

Client training costs the same as Step 4 (its real run: 458.6 min of client time for 4,050 clients); calibration adds
75 clients, the centralized references a few minutes, and the defense stage took 5.6 min per dataset at full size in
the synthetic timing test (4 cores). Expected Kaggle total: about 8.5 h. The notebook stops starting new client batches
after 10 h and still runs the defense stage for every complete dataset and writes the report. A stopped run continues
in a new notebook that has the earlier output as an extra input (tested: finished files are copied and skipped).

## 4. Outputs (`step5_nb05_report.zip`)

`def_t1_proportions.csv`, `def_t2_presence.csv` (with `primary`, `p_holm_primary`, `tpr_at_1fpr`), `def_t3_size.csv`
(all with columns `defense` and `attacker`), `def_cv_model_selection.csv`, `def_fidelity_per_federation.csv`,
`def_summary_noniid.csv` (one row per dataset, defense and attacker over the non-IID victims), `check_vs_nb04.csv`,
`timing.csv`, `calib_*.json`, `nb05_report.md`, `versions.json`, victim and shadow arrays (`*_victim_*.npz`,
`*_shadow_b*.npz`, with `phi_clip`), centralized references (`central_*.npz`) and per-victim predictions
(`preds_def_<dataset>.npz`).

## 5. Left for Step 6 and later

K = 10 and 20, auxiliary-data mismatch (attacker's pool from another dataset or a shifted mix), 2,000 shadows (the
Step 4 budget curve was still rising at 1,000), the class-aware variant (per-class phi), the CIC no-iat check, and
DP-trained models (DP on the model itself, not only on the explanation step).
