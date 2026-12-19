# Step 2: data protocol summary (notebook 01) and client pipeline / white-box model leak H4 (notebook 02).
#
# This is the analysis code that produced the files in results/nb02_analysis/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step2_nb01_nb02.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb02_analysis/   Unpacked zips: analysis/_work/.cache/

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

# %% Duplicate shares and rare-class pool sizes from the notebook 01 report
import zipfile, json, io
import pandas as pd
zp = os.path.join(ZIPS, "step2_nb01_report.zip")
z = zipfile.ZipFile(zp)
cc = pd.read_csv(io.BytesIO(z.read("class_counts.csv")))
metas = {d: json.loads(z.read(f"meta_{d}.json")) for d in ("cic", "unsw", "edge")}
for d, m in metas.items():
    print(f"{d}: rows read {m['rows_read']:,}, duplicates {m['duplicates_removed']:,} "
          f"({100*m['duplicates_removed']/m['rows_read']:.1f}%), kept {sum(m['n_rows'].values()):,}, F={m['n_features']}")
# duplicate share within each class (rows read per class = kept-after-dedup counts are not all rows; use dedup per class vs class total before dedup is unknown for CIC because of subsampling)
e = cc[cc.dataset == "edge"].copy()
e["after_dedup"] = e[["test", "ref", "client", "aux"]].sum(1)
e["before"] = e.after_dedup + e.dups_removed
e["dup_pct"] = 100 * e.dups_removed / e.before
print(e[["cls", "before", "after_dedup", "dup_pct"]].round(1).to_string(index=False))
u = cc[cc.dataset == "unsw"].copy()
u["after_dedup"] = u[["test", "ref", "client", "aux"]].sum(1); u["before"] = u.after_dedup + u.dups_removed
u["dup_pct"] = 100 * u.dups_removed / u.before
print(u[["cls", "before", "after_dedup", "dup_pct"]].round(1).to_string(index=False))
print(cc[cc.cls.isin(["Web", "BruteForce", "Recon", "Spoofing", "Worms", "Shellcode", "MITM", "Fingerprinting"])][["dataset", "cls", "client", "aux"]].to_string(index=False))

# %% List and unpack the nb02 report zip into a scratch folder
import os, zipfile, subprocess
zp = os.path.join(ZIPS, "step2_nb02_report.zip")
wd = WORK
dst = os.path.join(wd, ".cache", "nb02_report_real")
os.makedirs(dst, exist_ok=True)
with zipfile.ZipFile(zp) as z:
    infos = z.infolist()
    tot = sum(i.file_size for i in infos)
    print("entries", len(infos), "uncompressed MB", round(tot/1e6, 2))
    bad = [i.filename for i in infos if i.filename.startswith("/") or ".." in i.filename.split("/")]
    print("unsafe names:", bad)
    for i in infos[:80]:
        print(f"{i.file_size:>10}  {i.filename}")
    if not bad:
        z.extractall(dst)
print(subprocess.run(["find", dst, "-type", "l", "-ls"], capture_output=True, text=True).stdout or "no links")
print("cwd", os.getcwd(), "dst", dst)

# %% Read nb02 report, versions, H4 summary, sanitisation, timing and partitions summary
import os, json, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_colwidth", 60)
D = os.path.join(WORK, ".cache", "nb02_report_real")
print(open(os.path.join(D, "versions.json")).read())
print("=====nb02_report.md=====")
print(open(os.path.join(D, "nb02_report.md")).read())
for f in ["h4_summary.csv", "sanitisation_check.csv", "timing_summary.csv", "partitions_summary.csv", "h4_unweighted_check.csv"]:
    print("=====", f)
    print(pd.read_csv(os.path.join(D, f)).to_string())

# %% Inspect per-client H4 rows, Y_k mismatches, and audit tables
h4 = pd.read_csv(os.path.join(D, "h4_per_client.csv"))
print(h4.shape); print(list(h4.columns))
print(h4.head(3).T.to_string())
sva = pd.read_csv(os.path.join(D, "server_view_audit.csv"))
print("=====server_view_audit", sva.shape)
print(sva.to_string())

# %% Compact server-view table for CIC and Y_k mismatch details
print(list(sva.columns))
c = sva[sva.dataset=="cic"].drop(columns=["dataset"])
for _, r in c.iterrows():
    print(" | ".join(str(r[k])[:70] for k in c.columns))
print("=====Yk mismatches")
mm = h4[~h4.Yk_model_equals_data.astype(bool)]
print(mm[["dataset","seed","part","client","n","n_train","C_k","classes_only_in_val","counts"]].to_string())

# %% Per-class H4 count errors by class size bin, both estimators
import numpy as np, ast
print(repr(h4.loc[0,"h4_pure"])[:300]); print(repr(h4.loc[0,"counts_train"])[:200])
def parse(s):
    s = str(s).replace("nan", "None")
    v = ast.literal_eval(s)
    return v
rows = []
for _, r in h4.iterrows():
    ct = np.array(parse(r["counts_train"]), dtype=float)
    for est in ["h4_pure", "h4_ls"]:
        e = parse(r[est])
        if isinstance(e, dict):
            ec = e.get("counts", e.get("n_c", None))
        else:
            ec = e
        ec = np.array([np.nan if x is None else x for x in ec], dtype=float)
        for c_, (t, h) in enumerate(zip(ct, ec)):
            rows.append(dict(dataset=r.dataset, est=est, cls=c_, true=t, hat=h))
pc = pd.DataFrame(rows)
print(pc.head())
pc["bin"] = pd.cut(pc.true, [-0.5, 0.5, 19.5, 99.5, 999.5, 1e9], labels=["0", "1-19", "20-99", "100-999", ">=1000"])
pc["ae"] = (pc.hat - pc.true).abs(); pc["ape"] = pc.ae / pc.true.replace(0, np.nan)
g = pc.groupby(["dataset","est","bin"], observed=True).agg(n=("ae","size"), mae=("ae","mean"), mape=("ape","mean"), med_ape=("ape","median"), nan_hat=("hat", lambda x: x.isna().sum()), mean_true=("true","mean"), mean_hat=("hat","mean"))
print(g.round(4).to_string())

# %% Read oracle metrics and presence feasibility table
for ds in ["cic","edge","unsw"]:
    z = np.load(os.path.join(D, f"oracle_{ds}.npz"), allow_pickle=False)
    print(ds, {k: (z[k].round(4).tolist() if z[k].size < 50 else z[k].shape) for k in z.files})
pf = pd.read_csv(os.path.join(D, "presence_feasibility.csv"))
print(pf.shape); print(list(pf.columns))
print(pf.head(3).to_string())

# %% Tabulate presence feasibility per class across alphas, flag balanced T2 targets
print(pf.groupby(["dataset"]).alpha.unique())
w = pf.pivot_table(index=["dataset","cls","pool_count"], columns="alpha", values="p_hold_ge1").round(3)
w2 = pf.pivot_table(index=["dataset","cls","pool_count"], columns="alpha", values="p_hold_ge20").round(3)
w.columns = [f"ge1_a{a}" for a in w.columns]; w2.columns = [f"ge20_a{a}" for a in w2.columns]
t = w.join(w2).reset_index().sort_values(["dataset","pool_count"])
print(t.to_string(index=False))
# balanced T2 candidates at alpha=0.5: presence probability between 0.2 and 0.8
a5 = pf[(pf.alpha==0.5)]
cand = a5[(a5.p_hold_ge1>=0.2)&(a5.p_hold_ge1<=0.8)]
print("=====candidates alpha=0.5 (0.2<=P(present)<=0.8)")
print(cand[["dataset","cls","pool_count","p_hold_ge1","p_hold_ge20"]].to_string(index=False))

# %% Redo presence feasibility per K (pivot had averaged over K)
print(sorted(pf.K.unique()))
for K in sorted(pf.K.unique()):
    s = pf[pf.K==K]
    w = s.pivot_table(index=["dataset","cls","pool_count"], columns="alpha", values="p_hold_ge1").round(3)
    w.columns = [f"P1_a{a}" for a in w.columns]
    w2 = s.pivot_table(index=["dataset","cls","pool_count"], columns="alpha", values="p_hold_ge20").round(3)
    w2.columns = [f"P20_a{a}" for a in w2.columns]
    t = w.join(w2).reset_index().sort_values(["dataset","pool_count"])
    t = t[t.pool_count < 1500]
    print(f"===== K={K} (classes with pool_count < 1500)")
    print(t.to_string(index=False))

# %% Utility gaps vs oracle, shadow-hour sums, and quick T3 hints from tree count and phi
from scipy.stats import spearmanr
orc = {ds: dict(np.load(os.path.join(D, f"oracle_{ds}.npz"))) for ds in ["cic","edge","unsw"]}
ps = pd.read_csv(os.path.join(D, "partitions.csv"))
print(list(ps.columns))
for ds in ["cic","edge","unsw"]:
    s = ps[ps.dataset==ds]
    print(ds, "FL acc", round(s.acc.mean(),4), "oracle", float(orc[ds]["acc"]), "gap", round(float(orc[ds]["acc"])-s.acc.mean(),4),
          "| FL F1", round(s.f1_macro.mean(),4), "oracle", float(orc[ds]["f1_macro"]), "gap", round(float(orc[ds]["f1_macro"])-s.f1_macro.mean(),4))
tm = pd.read_csv(os.path.join(D, "timing_summary.csv"))
for col in ["hours_250_shadows","hours_1000_shadows","hours_2000_shadows"]:
    print(col, "sum over 3 datasets", round(tm[col].sum(),2))
print("total victims", len(h4), "partitions", len(ps))
# T3 hints: tree count and early-stopping round vs n_train
for ds in ["cic","edge","unsw"]:
    s = h4[h4.dataset==ds]
    r1 = spearmanr(s.n_train, s.n_trees); r2 = spearmanr(s.n_train, s.best_iter)
    print(ds, "spearman(n_train, n_trees)", round(r1.statistic,3), "p", f"{r1.pvalue:.2g}", "| spearman(n_train, best_iter)", round(r2.statistic,3))
z = np.load(os.path.join(D, "cic_a0.5_K5_s42_p0.npz"), allow_pickle=False)
print({k: z[k].shape for k in z.files})

# %% Check victim row totals against nb01 pool sizes
import zipfile, io
z1 = zipfile.ZipFile(os.path.join(ZIPS, "step2_nb01_report.zip"))
print(z1.namelist())
md = z1.read([n for n in z1.namelist() if n.endswith("data_report.md")][0]).decode()
import re
for line in md.splitlines():
    if re.search(r"pool|client|aux|ref|test", line, re.I):
        print(line[:200])
tot = {}
for f in sorted(os.listdir(D)):
    if f.endswith(".npz") and not f.startswith("oracle"):
        zz = np.load(os.path.join(D, f), allow_pickle=False)
        ds = f.split("_")[0]
        tot.setdefault(ds, set()).add((int(zz["n"].sum()), int(zz["idx"].shape[0]), int(zz["idx"].max())+1, len(np.unique(zz["idx"]))))
print(tot)

# %% Write nb02 real-run analysis tables and summary markdown
os.makedirs("nb02_analysis", exist_ok=True)
# H4 per class-size bin (training-split counts), pure and LS estimators
g2 = g.reset_index()
g2 = g2[g2["bin"] != "0"].copy()
g2["est"] = g2.est.str.replace("h4_", "")
g2.to_csv("nb02_analysis/h4_count_error_by_class_size.csv", index=False)
# T2 feasibility for rare classes, all K
rare = pf[pf.pool_count < 1500].copy()
rare.to_csv("nb02_analysis/t2_presence_feasibility_rare_classes.csv", index=False)

ratio = (pd.read_csv(os.path.join(D,"sanitisation_check.csv")).assign(pickle_over_phi=lambda d: (d.pickle_bytes/d.phi_bytes).round(0)))
yk = h4.groupby("dataset").Yk_model_equals_data.agg(["sum","size"])
mm_single = []
for _, r in mm.iterrows():
    c_ = np.array(parse(r["counts"])); mm_single.append(int((c_==1).sum()))
print("Yk", yk.to_dict(), "mismatch clients with >=1 single-row class:", sum(x>=1 for x in mm_single), "of", len(mm_single))
print(ratio[["dataset","pickle_over_phi"]].to_string(index=False))

def mdt(df):
    cols = [str(c).replace("|","\\|") for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v).replace("|","\\|") for v in r.values) + " |")
    return "\n".join(out)

h4s = pd.read_csv(os.path.join(D,"h4_summary.csv"))
pivot_pure = g2[g2.est=="pure"].pivot(index="bin", columns="dataset", values="mape").round(4).reindex(["1-19","20-99","100-999",">=1000"])
pivot_med = g2[g2.est=="pure"].pivot(index="bin", columns="dataset", values="med_ape").round(4).reindex(["1-19","20-99","100-999",">=1000"])
k5 = pf[(pf.K==5)&(pf.pool_count<1500)].pivot_table(index=["dataset","cls","pool_count"], columns="alpha", values=["p_hold_ge1","p_hold_ge20"]).round(3)
k5.columns = [f"{a}_alpha{b}" for a,b in k5.columns]; k5 = k5.reset_index().sort_values(["dataset","pool_count"])
k5 = k5[["dataset","cls","pool_count","p_hold_ge1_alpha0.1","p_hold_ge1_alpha0.5","p_hold_ge20_alpha0.5","p_hold_ge20_alpha1.0"]]
util = []
for ds in ["cic","edge","unsw"]:
    s = ps[ps.dataset==ds]
    util.append(dict(dataset=ds, fl_acc=round(s.acc.mean(),4), oracle_acc=round(float(orc[ds]["acc"]),4),
                     fl_f1=round(s.f1_macro.mean(),4), oracle_f1=round(float(orc[ds]["f1_macro"]),4),
                     scs_own_spearman=round(s.own_spearman.mean(),4), scs_ref_spearman=round(s.ref_spearman.mean(),4)))
util = pd.DataFrame(util)
nt = []
for ds in ["cic","edge","unsw"]:
    s = h4[h4.dataset==ds]; r1 = spearmanr(s.n_train, s.n_trees)
    nt.append(dict(dataset=ds, spearman_ntrain_ntrees=round(r1.statistic,3), p=f"{r1.pvalue:.2g}"))
nt = pd.DataFrame(nt)

md = f"""# Notebook 02, real Kaggle run (audit mode): analysis

Source: `step2_nb02_report.zip` uploaded by Utsho on 16 Dec 2026 (run created 2026-12-16T07:04Z, 15.5 min, run mode audit:
alpha 0.5, K 5, seeds 42/1/2/3/4, 2 partitions per seed, 150 victim clients over 3 datasets).
Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.2.1.
Victim rows come from the client pool only (largest index + 1 equals the client pool size of notebook 01 for all 30 partitions).

## 1. H4 summary (from h4_summary.csv)

{mdt(h4s.round(4))}

- n_train is read exactly from the model for 150 of 150 clients; n_k within 0.5 record after inverting the 80/20 split.
- Y_k from `classes_` equals the client's class set for {int(yk.loc['cic','sum'])}/50 (CIC), {int(yk.loc['edge','sum'])}/50 (Edge), {int(yk.loc['unsw','sum'])}/50 (UNSW).
  All {len(mm)} mismatches are clients holding a class with a single record that went to the local validation split.
- Unweighted training (15 clients): largest class-count error {h4s.unweighted_max_abs_count_err.max():.4f} records, so exact.
- The LS estimator is worse than the pure-leaf estimator in every class-size bin of 20 rows or more; use the pure-leaf one.

## 2. Class-count read-out by class size (pure-leaf estimator, training-split counts)

Mean absolute percentage error:

{mdt(pivot_pure.reset_index())}

Median absolute percentage error:

{mdt(pivot_med.reset_index())}

Classes with 1 to 19 training rows cannot fill a leaf (min_child_samples 20) and are overestimated
(mean estimate vs truth: CIC {g.loc[('cic','h4_pure','1-19'),'mean_hat']:.1f} vs {g.loc[('cic','h4_pure','1-19'),'mean_true']:.1f};
Edge {g.loc[('edge','h4_pure','1-19'),'mean_hat']:.1f} vs {g.loc[('edge','h4_pure','1-19'),'mean_true']:.1f};
UNSW {g.loc[('unsw','h4_pure','1-19'),'mean_hat']:.1f} vs {g.loc[('unsw','h4_pure','1-19'),'mean_true']:.1f}).
Full table: `h4_count_error_by_class_size.csv`.

## 3. Sanitisation check (from sanitisation_check.csv)

{mdt(ratio)}

- Predictions identical after sanitising (max difference 0.0); the n_train read-out drops from exact to 0.
- TreeSHAP on the sanitised model gives finite values for only part of the entries, so phi must be computed before sanitising.
- Still visible after sanitising: `classes_` and num_class (Y_k, so T2 presence), leaf values, and the number of trees,
  which follows client size:

{mdt(nt)}

## 4. Utility and explanation faithfulness (partitions.csv, oracle_*.npz)

{mdt(util)}

These use the Paper 2 data protocol (dedup, pooled UNSW); do not compare them with Paper 1 tables.

## 5. Runtime (timing_summary.csv)

{mdt(tm.round(3))}

Sum over the 3 datasets: 250 shadows {tm.hours_250_shadows.sum():.2f} h, 1000 shadows {tm.hours_1000_shadows.sum():.2f} h, 2000 shadows {tm.hours_2000_shadows.sum():.2f} h.

## 6. T2 (rare-class presence) feasibility, K = 5 (presence_feasibility.csv, classes with pool count below 1500)

{mdt(k5)}

At alpha 0.5 nearly every client holds at least one record of each rare class (0.85 to 0.97), so presence at one record
gives few negatives. Balanced T2 settings: presence of at least one record at alpha 0.1 (0.52 to 0.66), or holding at least
20 records at alpha 0.5. All K values: `t2_presence_feasibility_rare_classes.csv`.
"""
open("nb02_analysis/NB02_real_run_analysis.md","w").write(md)
print(md[:1500])
