# Results freeze

Frozen on 19 Dec 2026, after the last experiment (Step 6). Every number, table and figure in the paper comes from the files listed here. A later run, if any, would be listed in section 6 with new checksums.

## 1. Kaggle output zips (the only sources of results)

Paths are relative to the repository root. SHA-256 computed on 19 Dec 2026.

| zip | sha256 | bytes | entries | notebook | core | created (UTC) | minutes | content |
|---|---|---|---|---|---|---|---|---|
| kaggle_outputs/step2_nb01_report.zip | a9c8152a01c5521c5d7c0618072e6fee630b58f62a07dac4a0c6b8583c169795 | 11880 | 9 | 01_data_prep.ipynb | 0.2.1 | 2026-12-16T04:53:30Z |  | Step 2: data protocol, pools |
| kaggle_outputs/step2_nb02_report.zip | 4eff8696062ce0ef165b962908727e8f29594796b873618f45cf7dea8b0164b1 | 6351156 | 45 | 02_clients_phi.ipynb | 0.2.1 | 2026-12-16T07:04:18.242083 | 15.5 | Step 2: client pipeline, white-box model leak (H4), audit mode |
| kaggle_outputs/step3_nb03_report.zip | 377856d22711c991a644bc9ca58a8395dac0d5357fad9d45589ee280e244f078 | 2788202 | 86 | 03_pilot_attack.ipynb | 0.3.0 | 2026-12-16T17:15:33.402245 | 118.2 | Step 3: pilot attack, go/no-go |
| kaggle_outputs/step4_nb04_report.zip | 2dcefef578e7512b53426d38e6ef96cd887de5256ba57414d2dc78a57c23efdf | 10903260 | 281 | 04_main_attack.ipynb | 0.3.0 | 2026-12-17T12:50:23+00:00 | 500.2 | Step 4: main attack, all channels |
| kaggle_outputs/step5_nb05_report.zip | 8b824c602569c072f2cff65d6882e373b6fafdd9e947fa277d5b17da5f3a0b9c | 7182328 | 291 | 05_defenses.ipynb | 0.4.0 | 2026-12-17T22:13:50+00:00 | 306.1 | Step 5: 28 defenses, fidelity |
| kaggle_outputs/step6a_nb06a_report.zip | 0a667f0c74e10fb1f7c4e9bf2516eba3ebc8d01f1e8fea2d87ca4a98a53fa9a3 | 12305507 | 270 | 06a_ablation_clients.ipynb | 0.5.0 | 2026-12-18T17:21:53+00:00 | 418.2 | Step 6: K = 10/20, utility, top-k sizes, transfer |
| kaggle_outputs/step6b_nb06b_report.zip | a702a03532a19992621a69b565caa84dbc4c7a78a46c09af7cd7d3ce748849ae | 4484364 | 139 | 06b_ablation_attacker.ipynb | 0.5.0 | 2026-12-19T00:26:58+00:00 | 422.7 | Step 6: 2,000 shadows, defenses at 2,000, aux mismatch |


All runs: Kaggle free CPU image, Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, SciPy 1.16.3 (from each zip's versions.json). nb01 also lists pyarrow 23.0.1.

## 2. Code that produced them

| file | sha256 |
|---|---|
| notebooks/01_data_prep.ipynb | 538a4e3201ec59e65827252cd618d0c5b3530873626a35466e3772089d31352d |
| notebooks/02_clients_phi.ipynb | 67b1e499ff822fd795de62af8a9d8b617d05b881c5f7aaa68aff3618a8376e35 |
| notebooks/03_pilot_attack.ipynb | 9e09b454219917448e62e7c6fd4b0849f103e3393411e7dc4278e091593b6b5b |
| notebooks/04_main_attack.ipynb | ec7fdd8a802379e5dd9154b20bbb87b8b15a86e056e6ebbbdb7db54f19608e00 |
| notebooks/05_defenses.ipynb | a77358e3b2bf5d543821d88aaf40f82da8cfe10161ed8b8cbc4aa6dee1cadb88 |
| notebooks/06a_ablation_clients.ipynb | 872d81c6df88bde18984e89d19b7d08ba574eb5d588a3cffac0e192cb9267f4a |
| notebooks/06b_ablation_attacker.ipynb | 4f60bd9e04aca4f6965163a3c43a6982b73e840502dd159fa776c695488b4836 |


Shared core: `src/fedleak_core.py` (current version 0.5.0, SHA-256 `8b795350b371c823bc9a90d8fc69fba626a6f49132bee335e9d228cbf2036d5c`); earlier versions 0.2.1 to 0.4.0 are embedded in the notebooks that ran with them (column 'core' above). Synthetic test logs: `tests/SYNTHETIC_TEST_LOGS.md`.

## 3. Which step is the source for which paper claim

| claim, table or figure | notebook | source files |
|---|---|---|
| Data protocol: pools, duplicates removed, feature counts, rare-class sizes | nb01 | kaggle_outputs/step2_nb01_report.zip (data_report.md); docs/step2_design.md |
| White-box model upload leaks n_k, class set and counts (H4); sanitised model still leaks classes_ and tree count | nb02 | results/nb02_analysis/ (NB02_real_run_analysis.md, h4_count_error_by_class_size.csv) |
| Pilot go/no-go (supplementary only) | nb03 | results/nb03_analysis/ |
| Main attack from explanations (channel E) and all other channels: T1, T2 (pre-registered primary, Holm), T3; known-alpha and budget ablations to 1,000 shadows; Figures 'class mix by channel', 'T2 heatmap', 'attacker budget' | nb04 | results/nb04_analysis/ (t1_channel_comparisons_paired.csv, t2_primary_targets_all_channels.csv, t2_secondary_E_holm.csv, t1_E_per_seed.csv, ablation_known_alpha.csv, figures/) |
| Defense comparison at K = 5 (28 defenses, adaptive and non-adaptive attacker, fidelity); Figures 'defense trade-off', 'DP adaptive vs non-adaptive' | nb05 | results/nb05_analysis/ (def_table_adaptive.csv, def_table_nonadaptive_dp.csv, figures/) |
| Leakage and defenses for K = 10 and 20; transfer of K = 5 shadows; detection utility vs K and centralized; top-k sizes k = 1 to 20; Figures 'K ablation', 'top-k trade-off' | nb06a | results/nb06_analysis/ (tab_k_*.csv, tab_utility_vs_K.csv, tab_transfer_K5_shadows.csv, tab_topk_sweep_K5_1000shadows.csv) |
| Shadow budget to 2,000; defenses at 2,000 shadows; auxiliary-data mismatch; Figure 'attacker knowledge' | nb06b | results/nb06_analysis/ (tab_budget_curve_none.csv, tab_defenses_2000_vs_1000_shadows.csv, tab_aux_mismatch*.csv) |


Quoting rules:

- Channel E (no defense) numbers are quoted from Step 4. The Step 5 'none' row equals Step 4 E for CIC and Edge and is within 0.6 points for UNSW (LightGBM thread nondeterminism on Kaggle); use Step 5 only for comparisons between defenses.
- K = 5 rows inside Step 6a use 500 shadows; they show the K trend only. Headline K = 5 numbers come from Steps 4 and 5 (1,000 shadows).
- Step 6b at 1,000 shadows reproduces Step 5 exactly (max difference 9.7e-17); its 2,000-shadow numbers are a robustness check, not the headline.
- Reproducibility note for the paper: per-client phi vectors repeat to within 2.6e-4 (Step 5 vs 4) and 1.8e-5 (Step 6a vs 5) because LightGBM multithreading on Kaggle is not bit-reproducible; all attack stages are single-threaded and repeat bit for bit.

## 4. What was not run (goes to Limitations)

- No published attack re-implemented as a baseline; the closest baseline is our own model-output channel (Ms).
- Per-class SHAP uploads not tested (each client uploads one mean-|phi| importance vector, as in FedSHAP-IDS).
- CICIoT2023 without the iat feature not tested.
- Locally DP-trained models not tested; our DP guarantees hold with the trained model fixed.
- Auxiliary data from a different dataset not tested (only thinned rare classes of the same dataset).
- Only LightGBM, only K up to 20, only Dirichlet label skew; three public datasets, no live deployment.

## 5. Status

All experiments (Steps 2 to 6) are complete. The analysis code in `analysis/` rebuilds every CSV table in `results/` from the zips (`python analysis/run_all.py`).

## 6. Changes after the freeze

None.
