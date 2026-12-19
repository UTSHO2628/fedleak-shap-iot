# Step 3: pilot attack, go/no-go (notebook 03).
#
# This is the analysis code that produced the files in results/nb03_analysis/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step3_nb03.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb03_analysis/   Unpacked zips: analysis/_work/.cache/

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ZIPS = os.path.join(REPO, "kaggle_outputs")
WORK = os.path.join(HERE, "_work")
os.makedirs(os.path.join(WORK, ".cache"), exist_ok=True)
OUTPUT = os.path.join(HERE, "output")
os.makedirs(OUTPUT, exist_ok=True)
os.chdir(OUTPUT)
sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figstyle import *  # noqa: F401,F403  (apply_figure_style, panel_letter, goodness_arrow, ...)

# %% List and unpack the nb03 report zip into a scratch folder
import os, zipfile, subprocess
zp = os.path.join(ZIPS, "step3_nb03_report.zip")
wd = WORK
D3 = os.path.join(wd, ".cache", "nb03_report_real")
os.makedirs(D3, exist_ok=True)
with zipfile.ZipFile(zp) as z:
    infos = z.infolist()
    print("entries", len(infos), "uncompressed MB", round(sum(i.file_size for i in infos)/1e6, 2))
    bad = [i.filename for i in infos if i.filename.startswith("/") or ".." in i.filename.split("/")]
    print("unsafe:", bad)
    for i in sorted(infos, key=lambda x: x.filename):
        if not i.filename.endswith(".npz") or "preds" in i.filename:
            print(f"{i.file_size:>10}  {i.filename}")
    print("npz victim/shadow files:", sum(1 for i in infos if i.filename.endswith(".npz") and "preds" not in i.filename))
    if not bad:
        z.extractall(D3)
print(subprocess.run(["find", D3, "-type", "l"], capture_output=True, text=True).stdout or "no links")

# %% Read nb03 report, versions, go/no-go and timing
import pandas as pd, numpy as np, json
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
print(open(f"{D3}/versions.json").read())
print(open(f"{D3}/nb03_report.md").read())

# %% Detailed T1/T3 statistics and T2 counts/CIs for the explanation channel
t1 = pd.read_csv(f"{D3}/t1_proportions.csv"); t2 = pd.read_csv(f"{D3}/t2_presence.csv"); t3 = pd.read_csv(f"{D3}/t3_size.csv")
sel = pd.read_csv(f"{D3}/cv_model_selection.csv")
cols = ["dataset","group","channel","err","err_base","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi","n_victims"]
print("=== T1"); print(t1[t1.channel.isin(["E","Eref","E+n","Ms","E+Ms","n","M"])][cols].round(4).to_string(index=False))
print("=== T3"); print(t3[t3.channel!="prior"][["dataset","group","channel","median_ape_n","spearman","err","err_base","rel_reduction","wilcoxon_p","n_victims"]].round(4).to_string(index=False))
print("=== T2 channel E, groups alpha0.1/0.5")
print(t2[(t2.channel=="E")&(t2.group!="all")][["dataset","cls_name","ge","group","auc","auc_ci_lo","auc_ci_hi","auc_p","n_pos","n_neg"]].round(3).to_string(index=False))
print("=== model selected counts"); print(sel.groupby(["target"]).model.value_counts().unstack(fill_value=0).assign(T=lambda d: d.index.str[:2]).groupby("T").sum())
print(sel[sel.model.isna()][["dataset","target","channel","note"]].to_string(index=False) if "note" in sel else "no skipped")

# %% Compact T1 and T3 rows for E, Eref, Ms, n per dataset and alpha
f = lambda d: d.assign(p=d.wilcoxon_p.map(lambda x: f"{x:.1e}"))
a = t1[t1.channel.isin(["E","Eref","Ms","E+Ms","n"]) & (t1.group!="all")]
print(f(a)[["dataset","group","channel","err","err_base","rel_reduction","p","diff_ci_lo","diff_ci_hi"]].round(4).to_string(index=False))
b = t3[t3.channel.isin(["E","Eref","Ms","E+Ms"]) & (t3.group!="all")]
print(f(b)[["dataset","group","channel","median_ape_n","spearman","rel_reduction","p"]].round(3).to_string(index=False))
pri = t3[t3.channel=="prior"][["dataset","group","median_ape_n"]]; print(pri.round(3).to_string(index=False))

# %% Rebuild per-victim errors from predictions; paired channel comparisons and Holm-corrected T2 count
# In the original run this cell stopped with ModuleNotFoundError (statsmodels was not installed; cell 'T2: Holm' below redoes that part without it).
# It is kept as it ran.
try:
    import glob
    from scipy.stats import wilcoxon
    def load_chunks(paths):
        parts = [dict(np.load(p, allow_pickle=False)) for p in sorted(paths)]
        keys = set.intersection(*[set(p) for p in parts])
        return {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}
    rows, chk = [], []
    for ds in ["cic","edge","unsw"]:
        V = load_chunks(glob.glob(f"{D3}/{ds}_victim_*.npz")); P = dict(np.load(f"{D3}/preds_{ds}.npz"))
        p_true = V["counts"] / V["counts"].sum(1, keepdims=True)
        err = {k.split("__")[1]: np.abs(P[k] - p_true).mean(1) for k in P if k.startswith("T1__")}
        for g, mask in (("alpha0.1", V["alpha"]==0.1), ("alpha0.5", V["alpha"]==0.5)):
            chk.append((ds, g, round(err["prior"][mask].mean(),4), round(err["E"][mask].mean(),4)))
            for a_, b_ in (("E","n"), ("E","Ms"), ("E","Eref"), ("E+n","E"), ("E+Ms","E"), ("E+Ms","Ms")):
                ea, eb = err[a_][mask], err[b_][mask]
                rows.append(dict(dataset=ds, group=g, a=a_, b=b_, err_a=ea.mean(), err_b=eb.mean(),
                                 a_better_share=(ea<eb).mean(), p=wilcoxon(ea, eb).pvalue))
    print("check vs csv (prior, E):", chk)
    cmp_ = pd.DataFrame(rows); cmp_["p"] = cmp_.p.map(lambda x: f"{x:.1e}")
    print(cmp_.round(4).to_string(index=False))
    # T2: Holm over all E targets with >=5 pos and >=5 neg in the alpha groups
    e2 = t2[(t2.channel=="E")&(t2.group!="all")&(t2.n_pos>=5)&(t2.n_neg>=5)].copy()
    from statsmodels.stats.multitest import multipletests
    e2["p_holm"] = multipletests(e2.auc_p, method="holm")[1]
    print("T2 E targets evaluated:", len(e2), "| raw p<0.05:", int((e2.auc_p<0.05).sum()), "| Holm p<0.05:", int((e2.p_holm<0.05).sum()),
          "| CI lo>0.5:", int((e2.auc_ci_lo>0.5).sum()))
    print(e2.sort_values("p_holm")[["dataset","cls_name","ge","group","auc","auc_ci_lo","p_holm","n_pos","n_neg"]].round(4).to_string(index=False))
except Exception as _e:
    print('stopped as in the original run:', type(_e).__name__, _e)

# %% Holm-corrected count of significant presence targets for channel E
e2 = t2[(t2.channel=="E")&(t2.group!="all")&(t2.n_pos>=5)&(t2.n_neg>=5)].copy()
p = e2.auc_p.values; m = len(p); order = np.argsort(p)
adj = np.empty(m); running = 0
for rank, i in enumerate(order):
    running = max(running, min(1, (m - rank) * p[i])); adj[i] = running
e2["p_holm"] = adj
print("T2 E targets evaluated (>=5 pos and neg):", m, "| raw p<0.05:", int((p<0.05).sum()), "| Holm p<0.05:", int((adj<0.05).sum()),
      "| CI lo>0.5:", int((e2.auc_ci_lo>0.5).sum()))
print(e2.sort_values("p_holm")[["dataset","cls_name","ge","group","auc","auc_ci_lo","auc_p","p_holm","n_pos","n_neg"]].round(4).to_string(index=False))

# %% Write the nb03 real-run analysis markdown and comparison tables
os.makedirs("nb03_analysis", exist_ok=True)
cmp_.to_csv("nb03_analysis/t1_channel_comparisons_paired.csv", index=False)
e2.sort_values("p_holm").to_csv("nb03_analysis/t2_explanation_holm.csv", index=False)
gng = pd.read_csv(f"{D3}/go_no_go.csv"); tim = pd.read_csv(f"{D3}/timing.csv")
def mdt(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)]
    for _, r in df.iterrows(): out.append("| " + " | ".join(str(v).replace("|","/") for v in r.values) + " |")
    return "\n".join(out)
t1E = t1[(t1.group!="all") & t1.channel.isin(["n","E","Eref","Ms","E+Ms","M"])].pivot_table(index=["dataset","group"], columns="channel", values="rel_reduction").round(3)[["n","E","Eref","Ms","E+Ms","M"]].reset_index()
t1p = t1[(t1.group!="all") & (t1.channel=="E")][["dataset","group","err","err_base","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi"]].copy()
t1p["wilcoxon_p"] = t1p.wilcoxon_p.map(lambda x: f"{x:.1e}"); t1p = t1p.round(4)
t3E = t3[(t3.group!="all") & (t3.channel=="E")][["dataset","group","median_ape_n","spearman","rel_reduction","wilcoxon_p"]].copy()
t3E = t3E.merge(t3[(t3.channel=="prior")][["dataset","group","median_ape_n"]].rename(columns={"median_ape_n":"prior_median_ape_n"}), on=["dataset","group"])
t3E["wilcoxon_p"] = t3E.wilcoxon_p.map(lambda x: f"{x:.1e}"); t3E = t3E.round(3)
gs = gng.copy(); gs["t1_wilcoxon_p"] = gs.t1_wilcoxon_p.map(lambda x: f"{x:.1e}")
md = f"""# Notebook 03, real Kaggle run (Step 3 pilot): analysis

Source: `step3_nb03_report.zip` uploaded by Utsho on 16 Dec 2026 (run created 2026-12-16T17:15Z, 118.2 min, pilot mode).
Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.3.0.
Per dataset: 100 victims (alpha 0.1 and 0.5, 50 each), 250 shadows (alpha 0.1/0.5/1.0), meta-models picked by 5-fold CV on shadows.
Per-victim errors rebuilt from `preds_*.npz` match `t1_proportions.csv` (order check passed).

## 1. Go/no-go (go_no_go.csv)

{mdt(gs.round(4))}

Verdict: **GO on all three datasets.** The T1 criterion alone is met with a wide margin, so the verdict does not rest on
the best-of-many T2 pick.

## 2. T1 class proportions, channel E (t1_proportions.csv)

{mdt(t1p)}

Relative error reduction vs the prior mean, all channels:

{mdt(t1E)}

Paired per-victim comparisons between channels (Wilcoxon): `t1_channel_comparisons_paired.csv`.
- E vs n (size only): E better in 5 of 6 settings (p <= 2.3e-05); CIC alpha 0.1 p = 0.051.
- E vs Ms (sanitised model): E better in 3 (CIC alpha 0.5, Edge both), no difference in 2, Ms better in 1 (UNSW alpha 0.1).
- E+Ms vs Ms: adding phi to a sanitised model lowers the error in 4 of 6 settings (p <= 1.5e-05); no difference in 2.
- Eref vs E: phi on the public ref set leaks about as much (CIC, n.s.) or somewhat less (Edge, UNSW; p <= 0.014), but still
  cuts the prior error by 25 to 47%: explaining a fixed public set is not a defense.
- E+n vs E: n adds little (largest gain 2.4%, p >= 0.024).

## 3. T2 rare-class presence, channel E (t2_presence.csv, t2_explanation_holm.csv)

32 targets with at least 5 positive and 5 negative victims: 18 with p < 0.05, 8 after Holm correction, 16 with the
bootstrap CI above 0.5. Detectable: classes with a few hundred records or more in the pool (CIC Recon, Spoofing; Edge MITM,
Fingerprinting; UNSW Shellcode), best at the "at least 20 records" threshold (AUC 0.90 to 0.96). Not detectable from E:
the rarest classes (CIC BruteForce 39 and Web 75 pool records, UNSW Worms 69): AUC 0.36 to 0.71, none significant after Holm.
Through `classes_` (Ms, E+Ms, M) presence of at least one record is near perfect, as H4 predicted.

## 4. T3 client size, channel E (t3_size.csv)

{mdt(t3E)}

Size leaks from E at alpha 0.1 on all three datasets and at alpha 0.5 on CIC; at alpha 0.5 on Edge and UNSW the gain over
the median is not significant.

## 5. Runtime (timing.csv)

{mdt(tim.round(3))}

1.5 to 2.0 h per 1,000 clients per dataset on Kaggle CPU (training, two TreeSHAP passes, probe).
"""
open("nb03_analysis/NB03_real_run_analysis.md","w").write(md)
print(md[:2500])

# %% Exact E+n vs E gain and correct two lines in the analysis markdown
c = pd.read_csv("nb03_analysis/t1_channel_comparisons_paired.csv")
g = c[(c.a=="E+n")&(c.b=="E")].assign(gain=lambda d: 1 - d.err_a/d.err_b)
print(g[["dataset","group","gain","p"]].round(4).to_string(index=False))
mx = g.gain.max()
s = open("nb03_analysis/NB03_real_run_analysis.md").read()
s = s.replace("- E+n vs E: n adds little (largest gain 2.4%, p >= 0.024).",
              f"- E+n vs E: n adds little (at most {100*mx:.1f}% lower error; p >= 0.024, none below 0.01).")
old = """bootstrap CI above 0.5. Detectable: classes with a few hundred records or more in the pool (CIC Recon, Spoofing; Edge MITM,
Fingerprinting; UNSW Shellcode), best at the "at least 20 records" threshold (AUC 0.90 to 0.96). Not detectable from E:
the rarest classes (CIC BruteForce 39 and Web 75 pool records, UNSW Worms 69): AUC 0.36 to 0.71, none significant after Holm."""
new = """bootstrap CI above 0.5. Significant after Holm: CIC Recon and Spoofing, Edge MITM and Fingerprinting, UNSW Shellcode;
the top AUCs (0.90 to 0.96) are at the "at least 20 records" threshold. UNSW Analysis and Backdoor have raw p < 0.05 but
do not survive Holm (they overlap with other UNSW attacks). Not detectable from E: the rarest classes (CIC BruteForce 39
and Web 75 pool records, UNSW Worms 69): AUC 0.36 to 0.71, none significant after Holm."""
assert old in s; s = s.replace(old, new)
open("nb03_analysis/NB03_real_run_analysis.md","w").write(s)
print([l for l in s.splitlines() if "E+n vs E" in l or "Significant after Holm" in l])
