# Synthetic test logs

Each notebook was run end to end on synthetic inputs with the real file layout before its real Kaggle run.
These logs record those tests. All values in them are synthetic; none appears in the paper.

---

# Step 2 (notebooks 01, 02)

## Synthetic end-to-end test, 15 Dec 2026 (SYNTHETIC DATA: no number here may appear in the paper)

Environment: Python 3.13, numpy 2.0.2, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, lightgbm 4.6.0, shap 0.51.0,
4 CPU cores. Inputs from `make_synthetic_inputs.py` (same file names, folders and columns as the Kaggle datasets;
CICIoT2023 file 408,000 rows incl. 8,000 duplicates and +inf values; UNSW-NB15 82,332 + 175,341 rows with a
"Backdoor " label variant; Edge-IIoTset 63,120 rows, 63 columns, "0"/"0.0" artifact and one deliberately leaking column).

### Notebook 01 (25 s): passed
- cic: 408,000 read, 8,000 duplicates removed, 405 inf values set to NaN, 200,000 kept, F = 45, C = 8.
- unsw: 257,673 read, 10 classes after whitespace stripping, 200,000 kept, F = 42.
- edge: 63,120 read, 15 author columns + 2 labels dropped, 1 constant column dropped, the planted leaking column
  `tcp.connection.synack` flagged (1-column accuracy 1.0) and dropped, artifact columns not flagged after
  canonicalisation (`mqtt.protoname` 0.878 vs majority baseline 0.842), F = 44, C = 15.
- Pools disjoint and complete (assert), class shares preserved in every pool.

### Notebook 02, audit mode (924 s, 150 clients): passed; re-run on the same output (resume path, 89 s): passed, no duplicate rows
- Presence feasibility, oracle, 30 partitions, server-view inventory, sanitisation, H4 summary, timing, report zip (6 MB).
- H4 (synthetic): n_train read exactly for 150/150 clients; n_k within 0.5; Y_k from the model equals the data's
  class set for 90 to 94% of clients; class counts for classes with >= 20 training rows: mean error 3.1% (cic-like),
  2.9% (unsw-like), 46% (edge-like, poorly separable); unweighted variant exact (max error < 0.03 records).
- Sanitised model: predictions identical (max diff 0.0), n_train read-out 0, TreeSHAP output mostly NaN.

### Unit checks (`test_core.py`): ALL CHECKS PASSED
- placeholder canonicalisation, exact stratified splits, 2-class client trains (binary objective), H4 balanced and
  unweighted, sanitisation.

### Second run, version 2 (core 0.2.1), 15 Dec 2026
- Change: text columns detected as "neither numeric nor bool" (pandas 3 uses dtype `str`), canonicalisation done
  once per distinct value.
- Current versions (Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.10.0, lightgbm 4.7.0,
  shap 0.54.1): `test_core.py` ALL CHECKS PASSED; notebook 01 passed (26 s); notebook 02 audit passed (974 s).
- Paper 1 Kaggle versions: notebook 01 passed again (41 s).
- Notebook 01 parquet pools identical across the two version sets and identical to the first run; notebook 02
  partition accuracy, SCS and the whole H4 summary identical across the two version sets.

---

# Step 3 (notebook 03)

## Notebook 03 synthetic tests, 16 Dec 2026 (SYNTHETIC DATA: no number here may appear in the paper)

Environment matched to the real Kaggle image of 16 Dec: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3,
scikit-learn 1.6.1, lightgbm 4.6.0, shap 0.54.1, pyarrow 23.0.1; 4 CPU cores. Inputs: the synthetic notebook 01 pools
from the Step 2 tests (`make_synthetic_inputs.py`).

### Unit checks (`test_core.py`, core 0.3.0): ALL CHECKS PASSED
- All Step 2 checks, plus Part F: a planted phi-to-class-mix signal is found (channel E cuts the T1 error by more
  than half), a pure-noise channel stays near the prior, the closed-form M channel recovers the truth, bootstrap CI and
  rank AUC agree with direct computation, and the go/no-go rule returns GO on the planted signal.

### Smoke run (RUN_MODE "smoke", 3 datasets, 20 victims and 30 shadows each): passed in 17 min
- Every section ran on all three datasets; report zip written.

### Pilot-size run (RUN_MODE "pilot", CIC-like data only): found one bug, fixed, passed
- First attempt stopped on a victim with 46 records (alpha 0.1): every iteration-0 tree had a single leaf, and
  `h4_estimates` indexed an empty array. Fix (core 0.3.0): single-leaf trees give no count information and are skipped;
  the H4 read-out is also wrapped so that a parsing failure can never stop a long run. Clients that worked before are
  unaffected.
- Resumed run on the same output: the 8 finished victim partitions were skipped, the rest completed.
  100 victims, 250 shadows; about 4.5 s per victim and 4.1 s per shadow client; attacks 105 s; total 23 min.
- Sanity of the attack code on synthetic data: channel E lowers the T1 error below the prior mean, the closed-form
  M channel is close to exact, and presence via `classes_` (Ms, M) is near perfect, as expected from H4.

### Resume test (smoke output re-run with the final build): passed in 2.5 min
- No client was trained again (both client sections printed nothing); attacks re-ran and gave the same T1 errors as
  the first smoke run, so the attack stage is deterministic. The go/no-go table now names the best T2 class.
- A first attempt of this test exposed a column-name clash in `go_no_go` (a column called `ge` vs the pandas method);
  fixed before the final build. Unit checks re-run on the final core: ALL CHECKS PASSED.

---

# Step 4 (notebook 04)

## Notebook 04 synthetic tests, 16 Dec 2026 (SYNTHETIC DATA: no number here may appear in the paper)

Environment matched to the real Kaggle image of 16 Dec: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3,
scikit-learn 1.6.1, lightgbm 4.6.0, shap 0.54.1, pyarrow 23.0.1; 4 CPU cores. Inputs: the synthetic notebook 01 pools
from the Step 2 tests (`make_synthetic_inputs.py`). Core module 0.3.0, unchanged since the Step 3 tests (unit checks
passed there). Runs were made one at a time (no parallel CPU load).

### Smoke run (RUN_MODE "smoke", 3 datasets, 20 victims over all four alphas and 40 shadows each): passed in 19 min
- Every section ran on all three datasets: victims, shadows, main attack (all channels), known-alpha ablation,
  attacker-budget curve, report and zip (0.8 MB).
- CSV outputs carry `dataset`, `setting` (main / known_alpha / budget) and `n_shadows`; `t2_presence.csv` carries
  `cls_name`, `pool_count`, `primary` and `p_holm_primary` (Holm on setting main only).
- Primary T2 list printed in cell 3 follows the rule (rare classes with at least 100 client-pool records).

### Resume test 1 (smoke output added as an extra input; one UNSW victim partition and the last UNSW shadow block removed): passed in 5.7 min
- 22 client files copied; only the two removed pieces were trained again. The retrained files are bit-identical to
  the first run, and all 216 T1 rows match the first run exactly.

### Fix after resume test 1, then resume test 2: passed in 5.5 min
- The shadow loop now fills any missing block, not only the blocks after the last file (before the fix a missing middle
  block would have been skipped and a later block overwritten).
- Test 2 removed a middle block (CIC b001) and the last Edge block (b003): both were rebuilt with the right partition
  numbers, bit-identical to the first run; all 216 T1 rows and all 926 T2 rows match the first run exactly.

### Attack-time test at main size (RUN_MODE "main", CIC-like data only): passed, attacks 5.8 min
- Input: 350 victims and 1,000 shadows with the main run's file names and alpha labels, made by tiling the
  pilot-size synthetic clients with 1% jitter (`make_tiled_main.py`). No client was trained, so only the attack stage
  ran: main attack, known alpha (4 alphas) and budget curve (125, 250, 500) in 5.8 min on 4 cores.
- Estimate for the Kaggle run: about 20 min of attacks for three datasets, well inside the 1 h between the 11 h client
  cut-off and Kaggle's 12 h limit.
- Because tiled clients repeat, results per alpha are almost the same in this test; this test is for time only.

### Other changes during testing
- `datetime.utcnow()` replaced by a timezone-aware call (it prints a DeprecationWarning on Python 3.13).
- Final build differs from the tested build only in the intro markdown cell (resume wording); all code cells identical.

### Notes for reading the real results
- alpha 100 victims (near IID) have a prior-mean error close to zero, so relative T1 reduction for that group is unstable
  and can be strongly negative (seen in the smoke run); use absolute errors for this negative-control group.

---

# Step 5 (notebook 05)

## Notebook 05 synthetic tests, 17 Dec 2026 (SYNTHETIC DATA: no number here may appear in the paper)

Environment matched to the real Kaggle image: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn
1.6.1, lightgbm 4.6.0, shap 0.54.1; 4 CPU cores. Inputs: the synthetic notebook 01 pools from the Step 2 tests and the
synthetic notebook 04 smoke output. Runs were made one at a time (no parallel CPU load).

### Unit checks of core 0.4.0 part G (`test_core_partG.py`): passed
- `client_upload_dp` gives the same phi_k as `client_upload` (identical arrays).
- Clipped mean: L1 change from replacing one record is at most 2C/m in 200 random trials (the DP sensitivity).
- All 28 defenses: output shapes, rank and top-k form, quantisation levels, secure aggregation (one vector per
  federation), Laplace noise scale within 5% of 2C/(m eps) and 2C_up/eps, same noise for the same seed.
- `tpr_at_fpr` on hand-made cases; `attack_matrix` runs adaptive and non-adaptive.
- `test_core.py` (parts A to F) still passes on 0.4.0. Parts A to F are unchanged (diff against 0.3.0: only the
  version line).

### Smoke run (RUN_MODE "smoke", 3 datasets, 20 victims over the four alphas and 40 shadows each): passed in 21.8 min
- Every section ran on all three datasets: calibration, victims, shadows, the check against notebook 04, centralized
  reference, 28 defenses with the adaptive attacker and the 16 DP settings with the non-adaptive attacker, fidelity,
  report and zip (0.6 MB).
- Check against notebook 04's smoke output: 24 files, 180 clients, all n_k equal, max |phi difference| 0.0.
- Bug found: `R2.ge` is a pandas method, not the column `ge`, so no T2 row was flagged primary and the summary's T2
  columns were empty. Fixed (`R2["ge"]`); the resume run below shows primary rows and Holm values.

### Resume test (smoke output partly added as an earlier run: calibration files, CIC victims and 2 of 4 CIC shadow blocks, Edge victims, CIC centralized reference): passed in 17.7 min
- 14 files copied (report CSVs and prediction files of the earlier run were correctly not copied); only the missing
  clients were trained.
- Retrained clients equal the first run in every array used by the attacks (phi_own, phi_clip, counts, n). One
  LightGBM field, `best_iter`, differed by 1 for one of 180 clients (multithreaded validation metric); it is not used
  by any notebook 05 attack, and phi_k was identical.
- T1, T3 and fidelity tables matched the first run (differences at most 1e-13). T2 had small differences in 20 of
  2,420 rows (AUC up to 0.08, TPR at 1% FPR up to 0.1, p values): near-tied meta-model scores swapped order.

### Fix: reproducible attack predictions, then a determinism test: passed
- Cause: scikit-learn forests add their trees' outputs in thread order, so near-tied scores can differ in the last bit
  between runs, and ties then break differently. Part G now predicts with one thread (`predict_det`,
  `fit_select_det`); fits stay parallel (each tree's seed is fixed before the fit). Parts A to F unchanged.
- Test: the attack stage run twice on the same UNSW clients (3.4 min each): all six output tables identical and all 310
  prediction arrays bit-identical.
- Note for the paper: the `none` row repeats Step 4 channel E with the same clients, features and seeds, but Step 4
  used parallel prediction, so T2 numbers can differ from Step 4 in tied cases. Quote Step 4 for channel E and Step 5
  only for the defense comparison.

### Attack-time test at main size (RUN_MODE "main", CIC-like data only)
Passed: attack stage 5.6 min.
- Input: 350 victims and 1,000 shadows with the main run's file names and alpha labels, made by tiling the smoke-size
  synthetic clients with 1% jitter (`make_tiled_nb05.py`), plus the smoke calibration and centralized files. 92 files
  copied, no client trained, so only the defense stage ran: 28 defenses with the adaptive attacker (5-fold CV), the 16
  DP settings with the non-adaptive attacker, and fidelity for 70 federations, in 5.6 min on 4 cores. Zip 2.2 MB for
  one dataset.
- Estimate for the Kaggle run: client training as in Step 4's real run (458.6 min of client time for 4,050 clients;
  the per-record clipping adds almost nothing), calibration 75 clients (about 8 min), centralized references (a few
  minutes), defense stage about 20 to 40 min for three datasets. Total about 8.5 h. Clients stop at 10 h, so even a
  slow day leaves time for the attacks before Kaggle's 12 h limit.
- Tiled clients repeat, so these results are for time only.

### Notes for reading the real results
- alpha 100 victims (near IID): use absolute errors, as in Step 4.
- `secagg` makes every client of a federation look the same, so per-client inference can use only the federation's
  mean; fidelity against the undefended aggregate is exactly 1 by construction.
- The smoke data are too small for T2 statistics (most groups have fewer than 3 positives or negatives).

---

# Step 6 (notebooks 06a, 06b)

## Notebooks 06a and 06b synthetic tests, 18 Dec 2026 (SYNTHETIC DATA: no number here may appear in the paper)

Environment matched to the real Kaggle image: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn
1.6.1, lightgbm 4.6.0, shap 0.54.1; 4 CPU cores. Inputs: the synthetic notebook 01 pools from the Step 2 tests and the
synthetic notebook 05 smoke output (or, for the timing tests, the full-size tiled notebook 05 output from the Step 5
tests). Runs were made one at a time (no parallel CPU load), except one 1-minute prediction-time check.

### Unit checks of core 0.5.0 part H (`test_core_partH.py`): passed
- `client_upload_eval` gives the same upload as `client_upload_dp` (phi_own, phi_clip, counts, n, best_iter: identical)
  and class probabilities that sum to 1 (zero for classes the client lacks).
- `run_split_eval` uses the same clients and skip rule as `run_split_dp`; its utility equals `evaluate()` of the
  n_k-weighted mean of the local models' probabilities, computed by hand.
- `downsample_classes`: every listed class keeps exactly round(frac x count) rows, other classes keep all, same seed
  gives the same rows.
- `holm` equals notebook 05's inline Holm on 300 random p-value sets and leaves NaN as NaN.
- `victim_pid` equals notebook 05's formula; `first_clients` gives nested subsets in partition order.
- `defense_suite` reproduces notebook 05's defense loop exactly (6 defenses, adaptive and non-adaptive attacker,
  fidelity; every table and prediction identical).
- `test_core.py` (parts A to F) and `test_core_partG.py` (part G) still pass on 0.5.0. Parts A to G are unchanged
  (diff against 0.4.0: two new header lines, the version line, and part H added after part G).

### 06a smoke run (RUN_MODE "smoke", 3 datasets, seed 42 only, 40 shadows per K): passed in 44.3 min
- Every section ran on all three datasets: K = 5 utility federations, K = 10 and 20 victims and shadows, centralized
  utility reference, 28 defenses at K = 5, 10, 20, transfer (K = 5 shadows on K = 10 and 20 victims), top-k sizes,
  Holm, utility tables, report and zip (1.9 MB).
- K = 5 utility federations vs notebook 05's victims: 9 files, 45 clients, all n_k equal, max |phi difference| 0.0.
- Top-k rows that notebook 05 also ran (none, k = 5, k = 10): 75 rows, max |T1 error difference| 1e-16.
- Small fixes after reading the report: clip bounds printed rounded; settings listed K5, K10, K20, transfer, top-k.

### 06b smoke run (RUN_MODE "smoke", 3 datasets, 80 shadows, budgets 20, 40, 80, 40 shadows per shifted pool): passed in 21.8 min
- Every section ran: extra shadows continuing notebook 05's partitions, shifted pools (the listed classes kept 50% and
  25% of their rows, as planned), budget curve, 8 defenses at the largest budget, shifted-pool attacks, paired tests,
  report and zip.
- Built-in check: no defense at notebook 05's budget gave notebook 05's T1 errors (max difference 1e-16) and
  bit-identical predictions (difference 0.0) on all three datasets.
- Fix: the side-by-side primary T2 table was empty because notebook 05's smoke output predates its `R2["ge"]` fix
  (no row flagged primary). 06b now rebuilds notebook 05's primary set and Holm values from its raw AUC p values
  (checked: same AUC and Holm values as notebook 05's own at the same budget). The resume run below shows 32 rows.

### Attack-time tests at main size (RUN_MODE "main", CIC-like data only, no client trained)
- 06a: input tiled from the 06a smoke clients (`make_tiled_nb06.py 06a`): 300 K = 10 and 300 K = 20 victims, 500 and
  513 shadows, 75 K = 5 utility clients; notebook 05's full-size tiled output (350 victims, 1,000 shadows). 84 files
  copied, no client trained. Attack stage 14.0 min: K = 5, 10, 20 at 3.8, 4.0, 4.2 min (28 defenses each, 500 shadows,
  300 victims), transfer 0.1 min each, top-k 1.7 min (11 settings, 1,000 shadows, 350 victims). The 25 top-k rows that
  repeat notebook 05 matched it (max difference 1e-16). Zip 3.4 MB for one dataset.
- 06b: input tiled from notebook 05's full-size tiled shadows (`make_tiled_nb06.py 06b`): 1,000 extra and 2 x 500
  shifted-pool shadows. 40 files copied, no client trained. Attack stage 2.9 min (budgets 125 to 2,000, 8 defenses at
  2,000, two shifted pools). Built-in check against notebook 05 at 1,000 shadows: max difference 7e-17, predictions
  identical.
- Tiled clients repeat a few base clients, so tree models fit faster than on real data. Notebook 05's real defense
  stage took 2.2 times its synthetic timing test; with that factor, real attack stages are about 30 to 45 min per
  dataset for 06a and under 15 min per dataset for 06b.
- Prediction time for the utility: a 500-tree LightGBM model on 40,000 rows takes about 0.5 s, so test-pool
  predictions add about 20 min to 06a.

### Estimate for the Kaggle runs (notebook 05's real per-client times: CIC 3.2 s, Edge 3.4 s, UNSW 4.6 s)
- 06a: about 5,000 new clients (K = 10 and 20 clients hold fewer rows, so they are not slower than K = 5): at most about
  5 h, plus about 20 min of predictions and 1.5 to 2 h of attacks; about 7 h in all. Client budget lowered to 9 h so
  the attacks still fit before Kaggle's 12 h limit.
- 06b: 6,000 new clients, about 6.2 h, plus about 30 min of attacks; about 7 h in all. Client budget 10 h.

### Resume tests (CIC only, smoke size; an earlier output with part of the clients added as input): passed
- 06a: 8 files copied (K = 5 utility, K = 10 victims and shadows, one K = 20 victim file); only the missing 2 victim
  federations and the K = 20 shadows were trained. T1, T2, T3, fidelity and utility tables identical to the
  uninterrupted smoke run (max difference 0.0). Retrained clients have identical phi, phi_clip, counts and n; LightGBM's
  `best_iter` differed in 3 files (multithreaded validation metric, not used by any attack, as in Step 5).
- 06b: 6 files copied (report CSVs of the earlier run correctly not copied); only the missing extra and 25% pool
  shadows were trained. T1, T2, T3, fidelity, paired-test, built-in-check and pool-count tables identical to the
  uninterrupted run (max difference 0.0); `best_iter` differed in one file.

### Notes for reading the real results
- The smoke and tiled data are too small or too repetitive for any statistic; only the code path and times count.
- Macro AUC of the utility is NaN in the smoke run because the 2,000-row test sample misses a class; the main run uses
  the whole test pool (all classes present).
- In 06a the K = 5 rows use 500 shadows and noise key (dataset, "K5"), so they differ from notebook 05's (1,000
  shadows); compare K within 06a and quote notebook 05 for the main defense table.
