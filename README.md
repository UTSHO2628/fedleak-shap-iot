# Do federated explanations leak?

Code, Kaggle notebooks and frozen results for the paper

> **Do Federated Explanations Leak? Property Inference from Shared TreeSHAP Vectors in Federated IoT Intrusion Detection**
> Utsho Kumar Dey, Department of Computer Science and Engineering, Northern University of Business and Technology, Khulna, Bangladesh.
> Manuscript under review, 2026.

In explanation-sharing federated intrusion detection, each IoT client uploads the mean absolute TreeSHAP vector of its
local LightGBM model so that the server can build a global explanation. This repository contains everything used to test
whether an honest-but-curious server can infer, from that vector alone, a client's attack-class mix (T1), whether it holds
a rare attack class (T2) and how many records it has (T3), and how 28 defense settings change that.

## Contents

| Folder | What it holds |
|---|---|
| `notebooks/` | The seven Kaggle notebooks exactly as they ran (SHA-256 in `RESULTS_FREEZE.md`). Each one embeds the version of the shared code it ran with. |
| `src/fedleak_core.py` | The shared code (version 0.5.0): data protocol, FedSHAP-IDS client, shadow clients, attacks, defenses, statistics. |
| `build/` | Notebook sources (`nbXX_cells.py`) and builders that embed `src/fedleak_core.py` into each notebook. |
| `tests/` | Unit checks and synthetic-data generators used to test every notebook end to end before its real run, with the test logs. |
| `kaggle_outputs/` | The seven report zips the notebooks wrote on Kaggle. These are the only source of every number in the paper. |
| `results/` | The analysis of each zip: reports (`NBXX_real_run_analysis.md`), tables (CSV) and figures (PNG). |
| `analysis/` | The analysis code that turns the zips into `results/`, and `run_all.py`, which reruns it and checks the tables. |
| `docs/` | The design note of each step, written before its Kaggle run, with status lines added after the run. |
| `RESULTS_FREEZE.md` | Checksums of all zips and notebooks, which file supports which result, and what was not run. |

## Reproduce the results from the Kaggle outputs (about 1 minute)

```bash
pip install -r analysis/requirements.txt
python analysis/run_all.py
```

`run_all.py` runs the six analysis scripts in order. They unpack the zips into `analysis/_work/`, write tables, reports
and figures to `analysis/output/`, and then every CSV table in `results/` is compared with its rebuilt copy. On
19 Dec 2026 all 26 tables were rebuilt identically and all 8 figures were redrawn (Python 3.13.18, numpy 2.5.3, pandas
3.0.5, scipy 1.18.1, matplotlib 3.11.2). The rebuilt reports match `results/` except for the zip names in the first table
of the Step 6 report and one sentence of the Step 3 report that was reworded by hand after it was written. The
analysis scripts are the recorded analysis code as it ran; only file locations were changed, and the figure style
helpers were replaced by plain matplotlib (`analysis/figstyle.py`), so figure styling can differ slightly. The Step 6 report names its analysis code `nb06_analysis_code.ipynb`; in this repository that code is `analysis/step6_nb06.py`.

## Rerun the experiments on Kaggle (about 30 h of free CPU time in total)

All experiments ran on the free Kaggle CPU image (Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1,
scikit-learn 1.6.1, SciPy 1.16.3; see `requirements.txt`). Open each notebook in Kaggle, add the inputs listed below,
choose a CPU session and run all. Each notebook writes `/kaggle/working/<name>_report.zip`. The longer notebooks resume
after a restart when their earlier output is added as an extra input.

| Order | Notebook | Kaggle inputs | Run time on Kaggle |
|---|---|---|---|
| 1 | `01_data_prep.ipynb` | the three datasets (below) | not recorded (short) |
| 2 | `02_clients_phi.ipynb` | output of 01 | 15.5 min (audit mode) |
| 3 | `03_pilot_attack.ipynb` | output of 01 | 118.2 min |
| 4 | `04_main_attack.ipynb` | output of 01 | 500.2 min |
| 5 | `05_defenses.ipynb` | output of 01 (output of 04 optional, for a consistency check) | 306.1 min |
| 6 | `06a_ablation_clients.ipynb` | outputs of 01 and 05 | 418.2 min |
| 7 | `06b_ablation_attacker.ipynb` | outputs of 01 and 05 | 422.7 min |

Datasets (not redistributed here; add them on Kaggle):

- CICIoT2023 [Neto et al., 2023], the 10% sample file `0.1percent_8classes.csv` from the Kaggle notebook
  `madhavmalhotra/creating-a-smaller-dataset-for-ciciot2023`.
- UNSW-NB15 [Moustafa and Slay, 2015], Kaggle dataset `mrwellsdavid/unsw-nb15` (training and testing set files).
- Edge-IIoTset [Ferrag et al., 2022], Kaggle dataset `mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`
  (`ML-EdgeIIoT-dataset.csv`).

LightGBM's multithreaded training on Kaggle is not bit-reproducible: when the same clients were trained again in later
notebooks, their TreeSHAP vectors agreed to within 2.6e-4 (see `RESULTS_FREEZE.md`). All attack stages run single-threaded
and repeat bit for bit.

## Which file supports which result

| Paper item | Source |
|---|---|
| Datasets after the data protocol | `kaggle_outputs/step2_nb01_report.zip` (`data_report.md`, `class_counts.csv`) |
| Closed-form read-out of the shared LightGBM model | `results/nb02_analysis/` |
| Explanation-only attack against data-free baselines; leakage by channel; class-mix figure; AUC heatmap of the pre-specified targets; appendix table of these targets | `results/nb04_analysis/` |
| All 28 defenses; privacy-fidelity trade-off figure; DP figure; appendix table of the non-adaptive attacker | `results/nb05_analysis/` |
| Number of clients K; detection utility; attacker knowledge (shadow budget, auxiliary-data mismatch); top-k sizes | `results/nb06_analysis/` |
| Pilot study that fixed the pre-specified targets | `results/nb03_analysis/` |

## Rebuilding the notebooks and running the tests

```bash
pip install -r requirements.txt nbformat nbclient
python build/build_nb06a.py          # writes notebooks_rebuilt/06a_ablation_clients.ipynb from build/ and src/
python tests/test_core.py            # unit checks of the shared code on synthetic data
python tests/test_core_partG.py      # defenses
python tests/test_core_partH.py      # ablations
```

The builders write to `notebooks_rebuilt/`, so the notebooks in `notebooks/` are never overwritten. Built with the core
version each notebook ran with (older versions are embedded in the notebooks themselves), the rebuilt notebooks have the
same cells as those in `notebooks/`. `tests/make_synthetic_inputs.py` writes fake Kaggle inputs with the real file layout;
no number produced from synthetic data appears in the paper.

## Notes

- The client follows the FedSHAP-IDS protocol (Dey, under review at the IEEE Internet of Things Journal). This repository
  is separate from that work and reuses none of its results.
- The zips contain only per-client derived arrays (TreeSHAP vectors, class counts, sizes, attack predictions) and summary
  tables, no records from the datasets.
- The experiment notebooks and analysis scripts were written with the help of Claude (Anthropic), an AI assistant, and
  were tested on synthetic data before each run. The author approved each design, ran all experiments on Kaggle and is
  responsible for the analysis.

## License and citation

The code and result files are released under the MIT License (`LICENSE`). Citation metadata are in `CITATION.cff`;
please cite the paper once it is published.
