# Paper 2, Step 4: main attack (notebook 04)

> Design note of this step, written before its Kaggle run; status lines were added after the run. Paths refer to the
> working layout used during the project (`stepN/...`): in this repository the notebooks are in `notebooks/`, the shared
> code in `src/`, the builders in `build/`, the tests in `tests/`, the report zips in `kaggle_outputs/` and the analyses in
> `results/`. The Bangla Kaggle guides mentioned here were personal run instructions and are not included.

Status 17 Dec 2026: real Kaggle run done (500.2 min, complete: 350 victims and 1,000 shadows per dataset).
Report: `kaggle_outputs/step4_nb04_report.zip`; analysis and draft paper tables:
`kaggle_outputs/nb04_analysis/NB04_real_run_analysis.md`. Headline (channel E): T1 error 27.8 to 53.1% below the prior in
all 9 non-IID settings; 20 of 21 pre-registered primary T2 targets significant after Holm; T3 in 8 of 9.
Bangla Kaggle steps: `Kaggle_guide_nb04_bn.md`.

## 1. Files

| File | What it is |
|---|---|
| `04_main_attack.ipynb` | the notebook Utsho runs on Kaggle (built; do not edit by hand) |
| `build/nb04_cells.py`, `build/build_nb04.py` | notebook source and builder; embeds `../step2/src/fedleak_core.py` (0.3.0, the same core as the pilot) |
| `tests/synthetic_test_log_step4.md` | synthetic test runs (no number there may appear in the paper) |
| `tests/make_tiled_main.py` | builds the full-size input for the attack-time test (synthetic only) |

## 2. Design (fixed before the run)

- **Victims** from the client pool, K = 5. alpha 0.1, 0.5, 1.0: seeds 42/1/2/3/4 x partitions 2 to 5 (100 victims per
  alpha); alpha 100 (near IID, negative control): partitions 2 and 3 (50 victims). 350 victims per dataset.
  Partitions 0 and 1 were the pilot's victims, which fixed the T2 targets; the main run uses only fresh victims.
- **Shadows** from the aux pool: 1,000 per dataset, alpha cycling through 0.1, 0.5, 1.0, 100 (250 each), seeds
  8,000,000 + j (disjoint from the pilot's).
- **Channels, targets, meta-models, statistics**: as in the pilot (`../step3/Step3_README.md`, section 3).
- **Pre-registered primary T2 targets** (from the pilot): "holds at least 20 records" for each rare class with at least
  100 client-pool records: CIC Recon, Spoofing; Edge MITM, Fingerprinting; UNSW Shellcode, Backdoor, Analysis; at alpha
  0.1, 0.5 and 1.0 (21 tests per channel). Holm correction over these per dataset and channel (`p_holm_primary`).
  Everything else (at-least-1-record targets, the rarest classes BruteForce, Web, Worms) is secondary.
- **Ablations**
  - known alpha: meta-models trained only on the 250 shadows of the victims' alpha (channel E) vs all 1,000;
  - attacker budget: 125, 250, 500 and 1,000 shadows (channels E and E+Ms for T1, E for T2 and T3).
- **Per-seed spread** and figures are computed afterwards from the saved per-victim predictions (`preds_<dataset>.npz`)
  and victim arrays, so nothing needs re-running on Kaggle.

## 3. Cost

Kaggle pilot: 5.3 to 7.1 s per client (median). 1,350 clients per dataset, 4,050 in total: about 7 to 8 h of client
training at pilot speed. The attack stage at full size took 5.8 min for one dataset in the synthetic timing test (4 cores),
so about 20 min for all three. Total about 8 h, below Kaggle's 12 h limit. The notebook stops starting new
client batches after 11 h and still runs the attacks for every complete dataset and writes the report. A stopped run
continues in a new notebook that has the earlier output as an extra input: finished client files are copied and
skipped (tested; retrained clients are bit-identical).

## 4. Outputs (`step4_nb04_report.zip`)

`t1_proportions.csv`, `t2_presence.csv` (with `primary` and `p_holm_primary`), `t3_size.csv` (all with columns
`setting` = main / known_alpha / budget and `n_shadows`; `primary` marks the target in every setting, Holm is applied
to setting main only), `cv_model_selection.csv`, `timing.csv`, `nb04_report.md`,
`versions.json`, victim and shadow arrays (`*_victim_*.npz`, `*_shadow_b*.npz`) and main-attack predictions
(`preds_<dataset>.npz`).

## 5. Reading the alpha 100 rows

Alpha 100 victims are near IID, so their class mix is close to the pool mix and the prior-mean baseline is already
almost exact. A tiny prior error makes the relative reduction unstable (it can be strongly negative); use the absolute
errors (`err`, `err_base`) for this negative-control group.

## 6. Left for Step 5 and later

Defenses (noise on phi, top-k or rank release, clipping, aggregation), the adaptive attacker, K = 10 and 20, the
class-aware variant (per-class phi), and the CIC no-iat sensitivity check.
