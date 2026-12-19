# Paper 2, Step 3: pilot attack (notebook 03)

> Design note of this step, written before its Kaggle run; status lines were added after the run. Paths refer to the
> working layout used during the project (`stepN/...`): in this repository the notebooks are in `notebooks/`, the shared
> code in `src/`, the builders in `build/`, the tests in `tests/`, the report zips in `kaggle_outputs/` and the analyses in
> `results/`. The Bangla Kaggle guides mentioned here were personal run instructions and are not included.

Status 16 Dec 2026: Kaggle run done (118 min); **verdict GO on all three datasets** (channel E cuts the T1 error by
39 to 45% vs the prior mean at alpha 0.5, Wilcoxon p <= 7.7e-12). Report: `kaggle_outputs/step3_nb03_report.zip`;
analysis: `kaggle_outputs/nb03_analysis/NB03_real_run_analysis.md`. Bangla Kaggle steps: `Kaggle_guide_nb03_bn.md`.

## 1. Files

| File | What it is |
|---|---|
| `03_pilot_attack.ipynb` | the notebook Utsho runs on Kaggle (built; do not edit by hand) |
| `build/nb03_cells.py`, `build/build_nb03.py` | notebook source and builder; the core module is embedded verbatim |
| `../step2/src/fedleak_core.py` | single source of the code, now version 0.3.0 = 0.2.1 + Part F (attack) + one robustness fix in `h4_estimates` (single-leaf trees, which only tiny clients produce; it crashed on them before). Nothing else in Parts A to E changed (diff checked). Notebooks 01 and 02 embed 0.2.1; that exact file is kept in `../step2/src/archive/`. |
| `tests/test_core.py` | unit checks, now with Part F checks |
| `tests/synthetic_test_log_step3.md` | synthetic test runs (no number there may appear in the paper) |

Runtime: about 4 to 5 s per client on Kaggle (notebook 02 timing), so about 25 to 35 min per dataset
(100 victims, 250 shadows, about 2 min of attacks) and 1.5 to 2 h for all three.

## 2. What the pilot does

Input: notebook 01 output only. For each dataset (CIC first, then Edge-IIoTset, UNSW-NB15):

1. **Victims** from the client pool: FedSHAP-IDS Dirichlet partitions, K = 5, alpha 0.1 and 0.5, seeds 42/1/2/3/4,
   2 partitions each, so about 50 victims per alpha. Same partition seeds as notebook 02, so the alpha 0.5 victims are the
   notebook 02 clients.
2. **Shadows** from the aux pool (disjoint from the client pool, same distribution): 250 clients from Dirichlet partitions
   with alpha cycling through 0.1, 0.5 and 1.0 (the server does not know alpha). Same `client_upload()` code as victims.
3. Every client stores only what the server could see plus the ground truth: phi_k on own rows, phi on the public ref
   set, n_k, `classes_`, tree count, early-stopping round, the model's mean output on 300 probe rows (the ref set), and
   for victims the closed-form H4 read-outs from the full model. No model is stored.
4. **Attacks**: meta-models trained on shadows, applied to victims.

## 3. Design decisions (my picks, with reasons)

- **Channels**: `E` (phi_k alone: explanation-only protocol S2, the paper's main question), `Eref` (phi on the public ref
  set, design note 4), `n` (size only), `E+n` (FedSHAP-IDS without the model), `Ms` (sanitised model: black-box outputs,
  `classes_`, tree count), `E+Ms`, and `M` (full model, closed-form H4, no learning).
- **Targets**: T1 class proportions; T2 presence of each rare class (client-pool count below 1,500: CIC BruteForce,
  Recon, Spoofing, Web; Edge MITM, Fingerprinting; UNSW Worms, Shellcode, Backdoor, Analysis), as "holds at least 1
  record" and "holds at least 20 records" (20 = min_child_samples). The real nb02 table showed that at alpha 0.5 almost
  every client holds at least one record, so the 1-record version is informative mainly at alpha 0.1; T3 client size
  (log n), only meaningful where n_k is not sent.
- **Meta-models**: ridge (alpha 1, 10) or logistic regression (C 1, 0.1) on standardised features, or extra trees
  (200 trees). Chosen per target and channel by K-fold cross-validation on the shadows only, so the victims are never
  used for any choice. Features from phi: its shape (phi / sum) and scale (log sum).
- **Baselines**: T1 prior mean of the shadow proportions (the brief's prior-mean baseline); T3 median shadow size;
  T2 AUC 0.5, plus the `n` channel as the size-only baseline that FedSHAP-IDS already allows.
- **Statistics**: victims are the test unit. T1 and T3: paired Wilcoxon of per-victim errors (attack vs baseline) and a
  bootstrap 95% CI of the mean difference (2,000 resamples). T2: AUC with a bootstrap 95% CI and a one-sided
  Mann-Whitney p (H0: AUC = 0.5).
- **Go/no-go rule** (channel E, per dataset; CIC decides, as in the brief): GO if E lowers the T1 error by at least 20%
  vs the prior mean at alpha 0.5 with Wilcoxon p < 0.01, or some rare class reaches presence AUC >= 0.70 with the CI
  lower bound above 0.5 (at least 5 positive and 5 negative victims). WEAK if E beats the baseline only below these
  bars; then the brief's fallback applies (smaller alpha, rare-class presence). The T2 part takes the best of several
  classes, so it is optimistic; the CI bound guards against pure noise, and Step 4 will fix the classes in advance.

## 4. Not in the pilot (Step 4 or later)

Victims at alpha 1 and 100, K = 10 and 20, more shadows (1,000 to 2,000), known-alpha shadows as an ablation,
per-class phi (class-aware variant), defenses, and the no-iat sensitivity check for CIC.

## 5. Outputs (`step3_nb03_report.zip`)

`go_no_go.csv`, `t1_proportions.csv`, `t2_presence.csv`, `t3_size.csv`, `cv_model_selection.csv`, `timing.csv`,
`nb03_report.md`, `versions.json`, the victim and shadow arrays (`*_victim_*.npz`, `*_shadow_b*.npz`) and the
per-victim predictions (`preds_<dataset>.npz`), so every later table can be recomputed without re-running Kaggle.
