# Paper 2, Step 2: pipeline (notebooks 01 and 02)

> Design note of this step, written before its Kaggle run; status lines were added after the run. Paths refer to the
> working layout used during the project (`stepN/...`): in this repository the notebooks are in `notebooks/`, the shared
> code in `src/`, the builders in `build/`, the tests in `tests/`, the report zips in `kaggle_outputs/` and the analyses in
> `results/`. The Bangla Kaggle guides mentioned here were personal run instructions and are not included.

Prepared 15 Dec 2026 (second version, core 0.2.1). **Status: both notebooks run end-to-end on synthetic inputs that
copy the real file layout, under the Paper 1 Kaggle versions (LightGBM 4.6.0, SHAP 0.51.0, scikit-learn 1.6.1,
NumPy 2.0.2, pandas 2.2.3) and under current versions (LightGBM 4.7.0, SHAP 0.54.1, scikit-learn 1.10.0, NumPy 2.5.3,
pandas 3.0.5); notebook 01 output is identical under both. They have not yet run on
the real data, so this file contains no real results.** Every number below that comes from a test run is synthetic
and must not be used in the paper.

## 1. Files

| File | Purpose |
|---|---|
| `01_data_prep.ipynb` | CICIoT2023, UNSW-NB15, Edge-IIoTset: cleaning, de-duplication, stratified pools, parquet |
| `02_clients_phi.ipynb` | victim clients (FedSHAP-IDS protocol), phi_k, server-view inventory, H4 read-out, sanitisation check, runtime |
| `src/fedleak_core.py` | shared code; embedded verbatim in both notebooks by `build/build.py` (edit here, then rebuild) |
| `build/` | cell sources and the build script |
| `tests/` | `make_synthetic_inputs.py` (fake Kaggle inputs), `run_nb.py` (executes a notebook), `test_core.py` (unit checks), `synthetic_test_log.md` |
| `repo_template/` | README, requirements.txt, .gitignore for the new Paper 2 GitHub repo |

## 2. What Utsho runs on Kaggle

1. Add Edge-IIoTset as a Kaggle input: `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`
   (the notebook uses `ML-EdgeIIoT-dataset.csv` in "Selected dataset for ML and DL").
2. New notebook from `01_data_prep.ipynb`. Inputs: the CICIoT2023 10% file used in FedSHAP-IDS
   (`0.1percent_8classes.csv`), `mrwellsdavid/unsw-nb15`, and Edge-IIoTset. CPU, internet off is fine.
   Save Version > Run All. Download `step2_nb01_report.zip` and upload it to the chat.
3. New notebook from `02_clients_phi.ipynb`. Input: the output of notebook 01 (Add Input > Notebooks).
   Keep `RUN_MODE = "audit"`. Save Version > Run All. Download `step2_nb02_report.zip` and upload it.
4. Create the new GitHub repo (suggested name `fl-xai-explanation-leakage`, private until submission) and add the
   files from `repo_template/`, the two notebooks, `src/`, `build/` and `tests/`.

Synthetic test runtimes on a 4-core machine: notebook 01 about 25 s (inputs smaller than the real CICIoT2023 file),
notebook 02 audit mode about 15 min for 150 clients. On Kaggle, notebook 01 will take longer because it reads the full
10% CICIoT2023 file.

Step-by-step Kaggle instructions in Bangla: `Kaggle_guide_bn.md`.

## 3. Design decisions (change any of these in the config cells)

Re-checked on 15 Dec 2026 for what serves the paper best; all kept. Short reasons: natural class shares keep
rare-class presence (T2) meaningful, because only rare classes leave some clients without them, and nobody can call the
leakage inflated by oversampling; 200,000 rows keeps a client near 4 to 5 s, so 1,000 shadows per dataset fit in a
Kaggle session; pooling the UNSW-NB15 files gives client and aux data from one distribution as the threat model
assumes, and the original two-file split can later serve as the "auxiliary-data mismatch" ablation (Step 6).

1. **One protocol for all three datasets.** Drop identifier and label columns, canonicalise text placeholders,
   integer-encode text, float32, +-inf to NaN, drop constant columns, drop exact duplicate rows (features + label),
   audit single-column separators, stratified subsample to `N_MAX = 200,000`, then disjoint stratified pools:
   test 20%, a fixed public reference set of 300 rows, and the rest split 50/50 into **client** (victims) and
   **aux** (the server's auxiliary data). De-duplication matters here: identical rows in the client and aux pools
   would break the "disjoint auxiliary data" assumption of the threat model.
2. **CICIoT2023** uses the same 10% file as FedSHAP-IDS, but without the 20% sample: de-duplicate, then a stratified
   200,000-row sample at natural class shares (no rare-class floor, as the brief says "stratified subsample").
   With the shares reported in FedSHAP-IDS (Web 0.05%, BruteForce 0.03%) this gives roughly 100 Web and 60 BruteForce
   rows, about 40 and 24 in the client pool. Real counts come from the notebook 01 report. The column `magnitude` is
   dropped as in FedSHAP-IDS (F = 45).
3. **UNSW-NB15**: the training-set and testing-set files are pooled and re-split. FedSHAP-IDS trained on one file and
   tested on the other; Paper 2 needs client and aux data from one distribution, and this keeps the 3 datasets on one
   protocol. The `attack_cat` labels are whitespace-stripped (a "Backdoor " variant would otherwise be an 11th class).
4. **Edge-IIoTset**: the ML file (157,800 rows per Galala 2026). The 15 identifier/payload columns from the dataset
   authors' preprocessing recipe are dropped. The file has a serialisation artifact: an absent field is written "0" in
   the normal-traffic branch and "0.0" in the attack branch, so four columns separate normal from attack perfectly
   (M. M. Galala, "Provenance, Not Behaviour: A Serialisation Artifact in Edge-IIoTset ...", arXiv 2608.15761, 2026,
   not peer reviewed, read via its PDF). The notebook canonicalises all placeholders ("0", "0.0", "", "0x00000000"
   become one value), de-duplicates, and then drops any column whose one-column benign-vs-attack accuracy is still
   >= 0.999, as in that paper's corrected protocol. It also logs the raw "0" vs "0.0" counts per column before
   canonicalisation, so the artifact (or its absence) is documented from our own run.
5. **phi_k in two variants**, both stored for every client: `phi_own` (FedSHAP-IDS exactly: the first
   min(300, n_k) rows of the client's shuffled data) and `phi_ref` (the fixed 300-row reference set). This resolves
   design note 4 of Step 1. Per-class vectors (F x C, NaN for absent classes) are stored too.
6. **Many victims.** K = 5 clients x 5 seeds gives only 25 victims, too few for presence AUC or TPR at 1% FPR.
   Notebook 02 draws several partitions per seed: audit mode 2 (50 victims per dataset), full mode 10 partitions at
   alpha in {0.1, 0.5, 1, 100} (1,000 victims per dataset).
7. **pandas 3 fix (version 2 of these notebooks).** pandas 3 reports text columns as dtype `str`, not `object`;
   the first version would have missed them. Text columns are now found as "neither numeric nor bool".
8. **Bug fix in the reused FedSHAP-IDS code.** `train_lgb` switched the objective to "binary" for 2-class clients
   only after building `LGBMClassifier`, so a 2-class client crashes under LightGBM 4.6.0 ("Number of classes should be
   specified and greater than 1 for multiclass training"; reproduced here). Fixed in `fedleak_core.py`. FedSHAP-IDS
   results are not affected: such a client would have stopped the run, so none occurred there. Paper 2 needs the fix
   because alpha = 0.1, K = 20 and small shadow clients can produce 2-class clients.

## 4. What exactly the server receives (FedSHAP-IDS protocol, from the code)

Notebook 02 writes the full field-by-field table to `server_view_audit.csv`. In short:

| Upload | Size | What it reveals |
|---|---|---|
| phi_k | 4F bytes (180 B for F = 45) | mean absolute TreeSHAP per feature (the channel this paper attacks) |
| n_k | one integer | client size, directly (needed for the weights n_k/N) |
| pickled `LGBMClassifier` | several MB | `classes_` = Y_k exactly (the server needs it to map outputs to global classes); `_evals_result` = validation log-loss after every round; `_best_iteration` |
| model string inside it | | per node: `internal_count`, `leaf_count` (record counts), `internal_weight`, `leaf_weight` (sums of hessians), `internal_value`, `split_gain`; `feature_infos` = min:max of every feature on the client's training rows; `feature_importances` = split counts per feature (a second, unrequested explanation vector); `parameters` = training recipe |
| n_k,c (class-aware aggregation only) | C integers | exact class counts |

## 5. H4: what the shared model gives away in closed form

Mechanism (derived from LightGBM 4.6.0 and verified on synthetic data; the real-data check is section 6 of notebook 02):

- **n_k**: the root `internal_count` of tree 0 equals the number of local training rows; inverting the 80/20 split
  gives n_k to within 1 record. Synthetic: exact for 150 of 150 clients.
- **Y_k**: `classes_` in the pickled model lists the classes exactly (synthetic: 90 to 94% of clients match their full
  data; the rest hold a class whose only rows went to the local validation split).
- **Class mix (class-balanced training)**: with class weights w_c = n/(C n_c) and the uniform start score log(1/C),
  each iteration-0 tree's leaves give the weight per record (`leaf_weight` / `leaf_count`) and the class share of the
  weight (`leaf_value`); a leaf that is pure for class c gives n_c = n/(C w_c). Synthetic results: for classes with at least 20 training
  rows the mean count error was about 3% on the separable CIC-like and UNSW-like sets but 46% on the poorly separable
  Edge-like set (few pure leaves); classes below 20 rows (min_child_samples) cannot fill a leaf and are estimated
  poorly. So the read-out works when classes are separable, which real IDS data usually are; the Kaggle run decides.
- **Class mix (unweighted training)**: `boost_from_average` stores log(prior) at the root of each tree-0 class tree,
  so proportions are exact.
- **Sanitisation** (zero counts, hessian sums, internal values, gains; blank feature ranges and importances; drop
  `tree_sizes`): predictions unchanged (max difference 0), the n_k and class-count read-outs fail. Still left:
  Y_k, C_k, leaf values. TreeSHAP cannot run on a sanitised model (it needs the node counts), so a client must
  compute phi_k before sanitising.

**Implication for the paper (to decide in Step 3).** In the FedSHAP-IDS protocol (S1) the model channel already
reveals n_k and Y_k exactly and probably the class mix, so T2 and T3 are trivial in channel M. The interesting
comparisons are therefore: channel E alone (S2, explanation-only protocols), E against **sanitised** M, and E under
each defense. This sharpens RQ2 rather than weakening it: "explanations leak" matters most where the model is not
shared or is sanitised.

## 6. Notes for Step 3

- **Rare-class presence (T2)**: `presence_feasibility.csv` gives, per class and setting, how often a victim holds the
  class. Only classes that some clients lack give a presence signal. On the synthetic CIC-like data at alpha = 0.5,
  K = 5, about 20% of clients lacked Web or BruteForce; check the real table before choosing the T2 classes.
- **Statistics**: with 5 seeds the smallest possible two-sided p of a paired Wilcoxon test is 2/32 = 0.0625, so a
  test over seeds can never reach 0.05. Use victim clients (paired per-client errors, attack vs baseline) as the unit
  of the Wilcoxon test, and seeds for spread and bootstrap CIs.
- **Runtime**: synthetic clients took about 4 to 5.5 s each (training plus two TreeSHAP passes of 300 rows) at a
  median of 5,000 to 15,000 rows, which would put 1,000 shadows at about 1.1 to 1.5 h per dataset. The real estimate is
  `timing_summary.csv` from the Kaggle run.
- **Storage**: a pickled client model is 3 to 7 MB (synthetic), about 1.7 MB per client gzipped. Full mode keeps
  about 1,000 models per dataset (under 2 GB); shadows in Step 3 should store extracted model features, not models.
- `shadow_partition` and `sample_client_from_pool` in the core module are ready for the shadow generator.

## 7. Open points

- The real CICIoT2023 column names were not visible here; the loader only needs the `label` column (and drops
  `magnitude` if present), so any naming works. `meta.json` lists the columns read.
- Resolved by the real Kaggle runs (16 Dec 2026): class counts, the Edge-IIoTset artifact (present in the Kaggle copy,
  removed by canonicalisation), runtime and H4 on real data. See `kaggle_outputs/` and
  `kaggle_outputs/nb02_analysis/NB02_real_run_analysis.md`.

## 8. Real Kaggle results (notebook 02, audit mode, 16 Dec 2026)

Source: `kaggle_outputs/step2_nb02_report.zip` (150 victim clients, alpha 0.5, K 5, 5 seeds x 2 partitions, 15.5 min).
- n_k exact for 150 of 150 clients. Y_k exact for 47/48/49 of 50 (CIC/Edge/UNSW); every mismatch is a class with a
  single record that went to the validation split.
- Class counts from the model (pure-leaf estimator, median error): classes with 100 or more training rows 0.12 to 3.8%;
  classes below 20 rows are overestimated. Unweighted training: exact (largest error 0.02 records).
  Real Edge-IIoTset is far more separable than the synthetic stand-in (median error 0.1 to 0.2%).
- Sanitising keeps predictions identical and kills the count read-outs, but `classes_` (Y_k) and the number of trees
  stay; the tree count follows client size (Spearman 0.57 CIC, 0.28 Edge with p 0.053, 0.83 UNSW). So a sanitised model still gives
  T2 exactly and part of T3: the "sanitised M" comparison is mainly about T1, and a real model-side defense needs a
  global label space and a fixed number of trees.
- Real runtime: 3.9 to 5.6 s per client. 1,000 shadows on all 3 datasets about 3.8 h; 2,000 about 7.6 h.
- T2: at alpha 0.5 almost every client holds at least one record of each rare class (0.85 to 0.97), so use presence of
  at least one record at alpha 0.1 (0.52 to 0.66) or holding at least 20 records at alpha 0.5.

## 9. Core module after Step 2 (16 Dec 2026)

`src/fedleak_core.py` is now version 0.3.0: 0.2.1 plus Part F (attack code for notebook 03) and one robustness fix in
`h4_estimates` (it crashed on single-leaf trees, which only very small clients produce; no client in the real notebook
02 run had one, so its results are unchanged). Notebooks 01 and 02 embed 0.2.1, kept as
`src/archive/fedleak_core_0.2.1.py`. Step 3 files are in `../step3/`.

## 10. Core module after Step 4 (17 Dec 2026)

`src/fedleak_core.py` is now version 0.4.0: 0.3.0 plus Part G (defenses on the uploaded explanation, record-level and
upload-level DP, adaptive and non-adaptive attacker, fidelity, single-threaded meta-model predictions for reproducible
tables). Parts A to F are unchanged (diff: only the version line). Notebooks 03 and 04 embed 0.3.0, kept as
`src/archive/fedleak_core_0.3.0.py`. Step 5 files are in `../step5/`.

## 11. Core module after Step 5 (18 Dec 2026)

`src/fedleak_core.py` is now version 0.5.0: 0.4.0 plus Part H (ablations: the notebook 05 client with the local
model's test-pool probabilities and the federation's ensemble utility, shifted auxiliary pools, nested shadow subsets,
Holm, and notebook 05's defense loop as one function). Parts A to G are unchanged (diff: two header lines, the version
line, and Part H after Part G). Notebook 05 embeds 0.4.0, kept as `src/archive/fedleak_core_0.4.0.py`. Step 6 files
are in `../step6/`.
