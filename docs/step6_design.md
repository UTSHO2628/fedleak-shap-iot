# Paper 2, Step 6: ablations (notebooks 06a and 06b)

> Design note of this step, written before its Kaggle run; status lines were added after the run. Paths refer to the
> working layout used during the project (`stepN/...`): in this repository the notebooks are in `notebooks/`, the shared
> code in `src/`, the builders in `build/`, the tests in `tests/`, the report zips in `kaggle_outputs/` and the analyses in
> `results/`. The Bangla Kaggle guides mentioned here were personal run instructions and are not included.

Status 19 Dec 2026: both real Kaggle runs complete (06a 418.2 min, 06b 422.7 min); zips in `kaggle_outputs/`,
analysis in `kaggle_outputs/nb06_analysis/` (`NB06_real_run_analysis.md`, 11 tables, 3 figures, analysis code). Built-in
checks passed (06b at 1,000 shadows equals notebook 05; 06a K = 5 clients equal notebook 05's). **Results are frozen**:
see `RESULTS_FREEZE.md` (checksums of every Kaggle zip and the source of each paper claim).

Earlier status 18 Dec 2026: both notebooks written and tested on synthetic data (unit, smoke, full-size timing, resume; see
`tests/synthetic_test_log_step6.md`). Bangla Kaggle steps: `Kaggle_guide_nb06a_bn.md`, `Kaggle_guide_nb06b_bn.md`.

## 1. Files

| File | What it is |
|---|---|
| `06a_ablation_clients.ipynb` | notebook 06a: number of clients K, detector utility, top-k sizes (built; do not edit by hand) |
| `06b_ablation_attacker.ipynb` | notebook 06b: shadow budget up to 2,000, auxiliary-data mismatch (built; do not edit by hand) |
| `build/nb06a_cells.py`, `build/nb06b_cells.py`, `build/build_nb06a.py`, `build/build_nb06b.py` | notebook sources and builders; embed `../step2/src/fedleak_core.py` (0.5.0) |
| `tests/test_core_partH.py` | unit checks of the new core part H (run from `step6/`: `python tests/test_core_partH.py ../step2/src`) |
| `tests/test_core_partG.py` | Step 5 checks, now accepting core 0.4.0 or 0.5.0 (part G is unchanged) |
| `tests/make_tiled_nb06.py` | builds full-size inputs for the attack-time tests (synthetic only) |
| `tests/synthetic_test_log_step6.md` | synthetic test runs (no number there may appear in the paper) |

Core 0.5.0 = 0.4.0 + part H. Parts A to G are unchanged (diff checked; all earlier unit checks pass), so notebooks
01 to 05 behave as before. Part H adds: `client_upload_eval` and `run_split_eval` (the same client as notebook 05, plus
the local model's class probabilities on test rows and the federation's ensemble utility), `downsample_classes`,
`holm`, `victim_pid`, `first_clients` (nested shadow subsets in partition order) and `defense_suite` (notebook 05's
defense loop as one function; the unit test shows it reproduces notebook 05's loop exactly).

## 2. Design (fixed before the runs)

Both notebooks need notebook 01's and notebook 05's outputs as inputs. They do not depend on each other. Everything not
listed here is as in notebook 05 (targets T1, T2, T3; primary T2 = at least 20 records of the pre-registered rare
classes at alpha 0.1, 0.5, 1.0; Holm over the primary tests per dataset, setting, defense and attacker; victims are
the test unit; single-threaded meta-model predictions).

### 06a: number of clients K (brief: K in {5, 10, 20}; utility: accuracy, macro-F1)

- **Victims**: client pool, non-IID only (alpha 0.1, 0.5, 1.0), seeds 42, 1, 2, 3, 4, partition seed s + 1,000,003 r
  with r from 2 (as notebooks 04 and 05). K = 10: r = 2, 3; K = 20: r = 2. 300 planned victim clients per K and
  dataset (single-class or empty clients are skipped, as before).
- **Shadows**: auxiliary pool, 500 per K, alpha cycling 0.1, 0.5, 1.0, 100 (alpha unknown), K known; partition j seeds
  8,100,000 + j (K = 10) and 8,200,000 + j (K = 20); notebook 05 used 8,000,000 + j for K = 5.
- **K = 5 reference**: notebook 05's first 500 shadows and its 300 non-IID victims, read from notebook 05's output, so
  all three K use 500 shadows, the same attack and the same clip bounds.
- **Defenses**: all 28 settings of notebook 05, adaptive attacker, noise seeded per (dataset, K, defense, role).
  Fidelity per victim federation: the plain mean of its K defended uploads vs the undefended mean and vs notebook 05's
  centralized reference.
- **Transfer**: K = 5 shadows attacking K = 10 and K = 20 victims, no defense (an attacker who assumes the wrong K).
- **Top-k sizes** (brief: top-k size): k = 1, 3, 5, 10, 20 for top-k indices and top-k values, plus no defense, at K = 5
  with notebook 05's 1,000 shadows and 350 victims and notebook 05's noise key. The k = 5, k = 10 and no-defense rows
  must equal notebook 05's (`topk_check_vs_nb05.csv`).
- **Detection utility**: for every victim federation, the n_k-weighted mean of its local models' class probabilities
  (the FedSHAP-IDS ensemble) on the test pool (all rows: CIC 39,999, Edge 30,439, UNSW 32,548): accuracy, macro-F1,
  weighted F1, macro AUC. K = 5 from 15 extra federations per dataset (partition 2; the same clients as notebook 05's
  partition-2 victims, checked in `check_vs_nb05.csv`). Reference: one class-balanced model on the whole client pool
  (same 80/20 early-stopping split). Explanation defenses never touch the detector, so utility depends on K and alpha
  only.

### 06b: attacker knowledge (brief: shadow count up to 2000; auxiliary-data mismatch)

- **Shadow budget**: 1,000 extra shadows per dataset continue notebook 05's rule (partition j after notebook 05's last,
  seed 8,000,000 + j, alpha 0.1, 0.5, 1.0, 100 in turn), so the 2,000 are what notebook 05 would have drawn with a
  larger budget. Nested subsets of 125, 250, 500, 1,000, 1,500, 2,000 (first clients in partition order); no defense;
  notebook 05's 350 victims.
- **Defenses at 2,000 shadows**: none, secagg, topk_idx_k5, quant_b1, dp_rec_q50_eps0.1, dp_rec_q50_eps1, dp_up_eps10,
  dp_up_eps100 (adaptive). Noise uses notebook 05's key, so victims get exactly notebook 05's noisy uploads. Paired
  Wilcoxon (same victims) of the T1 error at 2,000 vs 1,000 shadows, with notebook 05's per-victim predictions for the
  defenses; primary T2 side by side with notebook 05 (`abl_att_t2_primary_vs_nb05.csv`).
- **Built-in check**: no defense at 1,000 shadows uses notebook 05's clients, seeds and code, so its T1 errors and
  predictions must equal notebook 05's (`check_vs_nb05.csv`).
- **Auxiliary-data mismatch**: in the auxiliary pool every class with fewer than 1,500 client-pool rows (all rare
  classes, the rarest included: CIC BruteForce, Recon, Spoofing, Web; Edge Fingerprinting, MITM; UNSW Analysis,
  Backdoor, Shellcode, Worms) keeps 50% or 25% of its rows (seed 9,500,000); 500 shadows from each shifted pool
  (partition j seed 8,000,000 + j, the same seeds as notebook 05's first partitions). Compared with the first 500
  shadows from the full pool on the same 350 victims (paired T1 test; T2 AUC side by side).

## 3. Cost (Kaggle CPU, from notebook 05's real per-client times: CIC 3.2 s, Edge 3.4 s, UNSW 4.6 s)

| Notebook | New clients | Expected time |
|---|---|---|
| 06a | about 1,675 per dataset (K = 5 utility 75, K = 10 and 20 victims 600, shadows 1,000): at most about 5 h; test-pool predictions about 20 min; attacks about 1.5 to 2 h | about 7 h |
| 06b | 2,000 per dataset (1,000 extra shadows, 2 x 500 from shifted pools): about 6.2 h; attacks about 30 min | about 7 h |

Attack times are the synthetic full-size timing tests (06a 14.0 min, 06b 2.9 min per dataset) times 2.2, the ratio
between notebook 05's real and synthetic defense stages. 06a stops starting new client batches after 9 h, 06b after
10 h; both still run the attacks for what is complete and write the report. A stopped run continues in a new notebook
with the earlier output as an extra input (tested: tables identical to an uninterrupted run).

## 4. Outputs

`step6a_nb06a_report.zip`: `abl_k_t1_proportions.csv`, `abl_k_t2_presence.csv`, `abl_k_t3_size.csv` (column `setting`:
K5, K10, K20, K10_shadowsK5, K20_shadowsK5, K5_topk), `abl_k_cv_model_selection.csv`, `abl_k_fidelity_per_federation.csv`,
`abl_k_summary_noniid.csv`, `abl_k_utility_per_federation.csv`, `abl_k_utility_summary.csv`, `check_vs_nb05.csv`,
`topk_check_vs_nb05.csv`, `refs.json` (centralized utility), `timing.csv`, `nb06a_report.md`, client arrays and
per-victim predictions (`preds_abl_k_<dataset>.npz`).

`step6b_nb06b_report.zip`: `abl_att_t1_proportions.csv`, `abl_att_t2_presence.csv`, `abl_att_t3_size.csv` (column
`setting`: shadows125 to shadows2000, aux_mm50, aux_mm25), `abl_att_cv_model_selection.csv`,
`abl_att_fidelity_per_federation.csv`, `abl_att_summary_noniid.csv`, `abl_att_paired_t1.csv`,
`abl_att_t2_primary_vs_nb05.csv`, `check_vs_nb05.csv`, `mm_pool_counts.csv`, `timing.csv`, `nb06b_report.md`, shadow
arrays and per-victim predictions (`preds_abl_att_<dataset>.npz`).

## 5. Open items (not run; for the paper's limitations or a reviewer reply)

- **Baseline from the literature.** A published property-inference attack adapted to this setting would strengthen the
  comparison. The closest is the model channel Ms (probe outputs) already reported in Step 4; a Ramakrishna-style
  attack (not read in full) would need its paper read first.
- Not in Step 6: per-class phi (class-aware variant), the CIC no-iat check, DP-trained models (DP on the model, not only
  on the explanation step), an auxiliary pool from another dataset. The brief freezes results after Step 6, so these go
  to limitations unless Utsho decides otherwise.
