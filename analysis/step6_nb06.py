# Step 6: K = 10/20, utility, top-k sizes, transfer (06a); 2,000 shadows and auxiliary-data mismatch (06b).
#
# This is the analysis code that produced the files in results/nb06_analysis/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step6_nb06.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb06_analysis/   Unpacked zips: analysis/_work/.cache/
# Needs step5_nb05.py to have run first (comparison with Step 5).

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

# %% Unpack Step 6 report zips and read the built-in checks
import os, zipfile, glob, json
import numpy as np, pandas as pd
W = WORK; print("cwd", os.getcwd(), "| workdir", W)
SRC = {"a": os.path.join(ZIPS, "step6a_nb06a_report.zip"),
       "b": os.path.join(ZIPS, "step6b_nb06b_report.zip")}
D = {}
for k, z in SRC.items():
    out = f"{W}/.cache/nb06{k}_report_real"; os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for i in zf.infolist():
            assert not i.filename.startswith("/") and ".." not in i.filename
        zf.extractall(out)
    D[k] = out; print(k, len(os.listdir(out)), "files")
A, B = D["a"], D["b"]
print(open(f"{A}/nb06a_report.md").read()[:2500])

# %% List the unpacked Step 6 CSV files
import os, glob, pandas as pd, numpy as np, json
W = WORK
A = os.path.join(W, ".cache/nb06a_report_real"); B = os.path.join(W, ".cache/nb06b_report_real")
print(os.getcwd())
for d in (A, B):
    fs = sorted(glob.glob(d + "/**/*.csv", recursive=True))
    print(d, len(fs))
    for f in fs: print("  ", os.path.relpath(f, d), os.path.getsize(f))

# %% Inspect 06a CSV structure
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
sa = pd.read_csv(A + "/abl_k_summary_noniid.csv")
print(sa.shape); print(sa.columns.tolist()); print(sa.head(3).T)
for f in ["abl_k_t1_proportions.csv","abl_k_t2_presence.csv","abl_k_t3_size.csv","abl_k_fidelity_per_federation.csv","abl_k_utility_summary.csv","abl_k_utility_per_federation.csv","topk_check_vs_nb05.csv","check_vs_nb05.csv"]:
    d = pd.read_csv(A + "/" + f); print("\n==", f, d.shape); print(d.columns.tolist()); print(d.head(2).to_string())

# %% List settings and defenses in 06a summary
print(sa.groupby(["dataset","setting"]).size().unstack())
print(sorted(sa.setting.unique()))
print(sa.defense.unique().tolist())
print(sa.attacker.unique().tolist())
print(sa[sa.setting.str.startswith("topk")|sa.setting.str.contains("transfer")].head(3) if True else "")
print(sa.groupby(["setting","attacker"]).defense.nunique())

# %% Build K ablation comparison per dataset
key = ["none","shape","rank","quant_b1","topk_idx_k5","topk_val_k5","secagg","dp_rec_q50_eps0.1","dp_rec_q50_eps1","dp_rec_q90_eps0.1","dp_up_eps1","dp_up_eps10","dp_up_eps100"]
kk = sa[sa.setting.isin(["K5","K10","K20"])].copy()
kk["K"] = kk.setting.str[1:].astype(int)
kk["T2"] = kk.T2_holm_sig.astype(int).astype(str) + "/" + kk.T2_targets.astype(int).astype(str)
for ds in ["cic","edge","unsw"]:
    t = kk[(kk.dataset==ds)&(kk.defense.isin(key))].pivot_table(index="defense", columns="K", values=["T1_rel_red","T1_p","fid_clean_spearman"], aggfunc="first")
    t2 = kk[(kk.dataset==ds)&(kk.defense.isin(key))].pivot(index="defense", columns="K", values="T2")
    t = t.reindex(key)
    out = pd.concat({"T1rel": t["T1_rel_red"].round(4), "T1p": t["T1_p"].map(lambda v: float(f"{v:.2g}")), "T2": t2.reindex(key), "fid": t["fid_clean_spearman"].round(3)}, axis=1)
    print("\n####", ds); print(out.to_string())
# count of defenses with T1 p<0.05 per K
kk["T1_sig"] = kk.T1_p < 0.05
print(kk.groupby(["dataset","K"]).agg(n_def=("defense","size"), T1_sig=("T1_sig","sum"), T2_sig_any=("T2_holm_sig", lambda s: (s>0).sum())))

# %% Per-target primary T2 across K, no defense
kk["T1_sig"] = (kk.T1_p < 0.05) & (kk.T1_rel_red > 0)
kk["T1_worse"] = (kk.T1_p < 0.05) & (kk.T1_rel_red < 0)
print(kk.groupby(["dataset","K"]).agg(T1_sig=("T1_sig","sum"), T1_worse=("T1_worse","sum")).unstack())
t2a = pd.read_csv(A + "/abl_k_t2_presence.csv")
p = t2a[(t2a.primary) & (t2a.defense=="none") & t2a.setting.isin(["K5","K10","K20"])].copy()
p["sig"] = p.p_holm_primary < 0.05
pv = p.pivot_table(index=["dataset","cls_name","group"], columns="setting", values=["auc","n_pos","n_neg","sig"], aggfunc="first")
pv = pv.reindex(columns=["K5","K10","K20"], level=1)
print(pv.to_string())

# %% Show utility summary and centralized references
us = pd.read_csv(A + "/abl_k_utility_summary.csv")
print(us.to_string())
for f in sorted(glob.glob(A + "/**/central_util_*.json", recursive=True)) + sorted(glob.glob(A + "/**/refs.json", recursive=True)):
    print(os.path.relpath(f, A)); print(open(f).read()[:600])

# %% Top-k sweep and transfer rows
tk = sa[sa.setting=="K5_topk"].copy()
tk["kind"] = tk.defense.str.extract(r"topk_(idx|val)")[0].fillna("none")
tk["k"] = tk.defense.str.extract(r"_k(\d+)$")[0].astype(float)
tk["T2"] = tk.T2_holm_sig.astype(int).astype(str) + "/" + tk.T2_targets.astype(int).astype(str)
print(tk.sort_values(["dataset","kind","k"])[["dataset","defense","shadows","victims","T1_rel_red","T1_p","T2","T2_mean_auc","T3_rel_red","fid_clean_spearman","fid_cen_spearman"]].to_string())
tr = sa[sa.setting.str.contains("shadowsK5")|((sa.setting.isin(["K10","K20"]))&(sa.defense=="none"))]
print(tr[["dataset","setting","defense","shadows","victims","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T3_rel_red","T3_p" if "T3_p" in sa else "T3_mape"]].sort_values(["dataset","setting"]).to_string())

# %% Inspect 06b summary
# In the original run this cell stopped with KeyError ['victims'] in the print statement; 'sb' was already read and is used by later cells.
# It is kept as it ran.
try:
    sb = pd.read_csv(B + "/abl_att_summary_noniid.csv")
    print(sb.shape, sb.columns.tolist())
    print(sb.groupby(["setting"]).defense.unique())
    sb["T2"] = sb.T2_holm_sig.astype(int).astype(str) + "/" + sb.T2_targets.astype(int).astype(str)
    print(sb[["dataset","setting","defense","attacker","shadows","victims","T1_rel_red","T1_p","T2","T2_mean_auc","T2_tpr_1fpr","T3_rel_red","fid_clean_spearman"]].to_string())
except Exception as _e:
    print('stopped as in the original run:', type(_e).__name__, _e)

# %% Show 06b summary and paired-test table
print(sb[["dataset","setting","defense","attacker","shadows","T1_rel_red","T1_p","T2","T2_mean_auc","T2_tpr_1fpr","T3_rel_red","fid_clean_spearman"]].to_string())
pt = pd.read_csv(B + "/abl_att_paired_t1.csv"); print(pt.shape, pt.columns.tolist()); print(pt.head(3).to_string())
print(pt.comparison.unique() if "comparison" in pt else pt.iloc[:, :4].drop_duplicates().to_string())

# %% Pooled paired tests, T2 vs nb05, pool counts
print(pt.group.unique())
q = pt[pt.group.isin(["noniid","non-iid","all_noniid"]) | ~pt.group.str.startswith("alpha")]
print(q[["dataset","comparison","defense","setting_a","setting_b","group","err","err_base","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi","n_victims"]].to_string())
t2c = pd.read_csv(B + "/abl_att_t2_primary_vs_nb05.csv"); print(t2c.shape, t2c.columns.tolist()); print(t2c.head(4).to_string())
mm = pd.read_csv(B + "/mm_pool_counts.csv"); print(mm.to_string())

# %% Edge paired tests and meta-model choice under aux mismatch
print(pt[(pt.dataset=="edge")][["comparison","defense","setting_a","setting_b","group","err","err_base","rel_reduction","wilcoxon_p","n_victims"]].to_string())
cv = pd.read_csv(B + "/abl_att_cv_model_selection.csv"); print(cv.columns.tolist())
c = cv[(cv.dataset=="edge") & cv.setting.isin(["shadows500","aux_mm50","aux_mm25"]) & (cv.defense=="none")]
print(c.head(40).to_string())

# %% Look at 06b prediction files
fs = sorted(glob.glob(B + "/**/preds_abl_att_*.npz", recursive=True)); print([os.path.relpath(f,B) for f in fs][:20], len(fs))
z = np.load([f for f in fs if "edge" in f][0], allow_pickle=False); print({k: z[k].shape for k in z.files})

# %% Which classes shift under Edge aux mismatch
names = mm[(mm.dataset=="edge")&(mm.pool=="mm50")].cls_name.tolist()
d = pd.DataFrame({ "full500": z["shadows500__none__adaptive__T1"].mean(0), "mm50": z["aux_mm50__none__adaptive__T1"].mean(0), "mm25": z["aux_mm25__none__adaptive__T1"].mean(0),
                  "prior_full": z["shadows500__prior__T1"].mean(0), "prior_mm25": z["aux_mm25__prior__T1"].mean(0)}, index=names)
print(d.round(4).to_string())
print("mean abs diff of predictions mm25 vs full500 per class:"); print(np.abs(z["aux_mm25__none__adaptive__T1"]-z["shadows500__none__adaptive__T1"]).mean(0).round(4))
# victim truth available?
cand = glob.glob(W + "/.cache/**/*victim*edge*.npz", recursive=True) + glob.glob(W + "/.cache/**/edge*victim*.npz", recursive=True)
print(cand[:10])

# %% T2 primary at 2000 vs 1000 and budget table
t2c["sig"] = t2c.p_holm_primary < 0.05; t2c["sig05"] = t2c.p_holm_primary_nb05 < 0.05
g = t2c.groupby(["dataset","defense"]).agg(n=("sig","size"), sig2000=("sig","sum"), sig1000_nb05=("sig05","sum"), auc2000=("auc","mean"), auc1000=("auc_nb05","mean"), tpr2000=("tpr_at_1fpr","mean"), tpr1000=("tpr_at_1fpr_nb05","mean")).round(3)
print(g.to_string())
# budget curve table
bud = sb[sb.setting.str.startswith("shadows") & (sb.defense=="none")].copy()
bud["T2"] = bud.T2_holm_sig.astype(int).astype(str)+"/"+bud.T2_targets.astype(int).astype(str)
print(bud.pivot(index="shadows", columns="dataset", values=["T1_rel_red","T2","T2_mean_auc","T3_rel_red"]).to_string())

# %% Find nb05 summary and Step 6 timing
C5 = os.path.join(W, ".cache/nb05_report_real")
print([os.path.relpath(f, C5) for f in sorted(glob.glob(C5 + "/**/*.csv", recursive=True))])
for d in (A, B):
    t = pd.read_csv(d + "/timing.csv"); print(t.to_string()[:1500])
print(open(A + "/nb06a_report.md").read()[:1500])

# %% Write K ablation, T2 target and utility tables
OUT = "nb06_analysis"; os.makedirs(OUT + "/tables", exist_ok=True); os.makedirs(OUT + "/figures", exist_ok=True)
cols = ["dataset","K","defense","shadows","victims","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T2_tpr_1fpr","T3_rel_red","T3_mape","fid_clean_spearman","fid_cen_spearman"]
allk = kk[cols].sort_values(["dataset","defense","K"])
allk.to_csv(OUT + "/tables/tab_k_ablation_all_defenses.csv", index=False)
allk[allk.defense.isin(key)].assign(o=lambda d: d.defense.map({k:i for i,k in enumerate(key)})).sort_values(["dataset","o","K"]).drop(columns="o").to_csv(OUT + "/tables/tab_k_ablation_key_defenses.csv", index=False)
# which defenses do not leak significantly in T1 per K
nl = kk[~kk.T1_sig].groupby(["dataset","K"]).defense.apply(lambda s: ", ".join(s)).unstack()
print(nl.to_string())
pp = p[["dataset","cls_name","group","setting","auc","auc_ci_lo","auc_ci_hi","tpr_at_1fpr","n_pos","n_neg","p_holm_primary","sig"]].copy()
pp["K"] = pp.setting.str[1:].astype(int); pp = pp.drop(columns="setting").sort_values(["dataset","cls_name","group","K"])
pp.to_csv(OUT + "/tables/tab_k_t2_primary_targets_none.csv", index=False)
cen = json.load(open(A + "/refs.json"))["utility_central"]
u = us.copy()
for m in ["acc","f1_macro","auc_macro"]:
    u["central_" + m] = u.dataset.map(lambda d: cen[d][m]); u["gap_" + m] = u[m] - u["central_" + m]
u.to_csv(OUT + "/tables/tab_utility_vs_K.csv", index=False)
print(u[["dataset","K","alpha","acc","gap_acc","f1_macro","gap_f1_macro"]].round(4).to_string())

# %% Write top-k, transfer, budget and 2000-shadow defense tables
tk2 = tk[["dataset","kind","k","defense","shadows","victims","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T3_rel_red","fid_clean_spearman","fid_cen_spearman"]].sort_values(["dataset","kind","k"])
tk2.to_csv(OUT + "/tables/tab_topk_sweep_K5_1000shadows.csv", index=False)
trn = sa[sa.setting.isin(["K10","K20","K10_shadowsK5","K20_shadowsK5"]) & (sa.defense=="none")].copy()
trn["victim_K"] = trn.setting.str.extract(r"K(\d+)")[0].astype(int); trn["shadow_K"] = np.where(trn.setting.str.contains("shadowsK5"), 5, trn.victim_K)
trn = trn[["dataset","victim_K","shadow_K","shadows","victims","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T3_rel_red","T3_mape"]].sort_values(["dataset","victim_K","shadow_K"], ascending=[True,True,False])
trn.to_csv(OUT + "/tables/tab_transfer_K5_shadows.csv", index=False)
print(trn.round(4).to_string())
bud2 = sb[sb.setting.str.startswith("shadows") & (sb.defense=="none")][["dataset","shadows","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T2_tpr_1fpr","T3_rel_red"]].sort_values(["dataset","shadows"])
bud2.to_csv(OUT + "/tables/tab_budget_curve_none.csv", index=False)
# defenses at 2000 vs 1000
nb05 = pd.read_csv(C5 + "/def_summary_noniid.csv"); print(nb05.columns.tolist()); print(nb05.attacker.unique())
n5 = nb05[nb05.attacker=="adaptive"][["dataset","defense","T1_rel_red","T1_p","T2_holm_sig","fid_clean_spearman"]].rename(columns={"T1_rel_red":"T1_rel_red_1000","T1_p":"T1_p_1000","T2_holm_sig":"T2_holm_sig_1000","fid_clean_spearman":"fid_1000"})
d20 = sb[sb.setting=="shadows2000"][["dataset","defense","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","fid_clean_spearman"]].rename(columns={"T1_rel_red":"T1_rel_red_2000","T1_p":"T1_p_2000","T2_holm_sig":"T2_holm_sig_2000","fid_clean_spearman":"fid_2000"})
pr = pt[(pt.comparison=="budget")&(pt.group=="noniid")][["dataset","defense","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi"]].rename(columns={"rel_reduction":"paired_err_cut_2000_vs_1000","wilcoxon_p":"paired_p"})
dd = d20.merge(n5, on=["dataset","defense"], how="left").merge(pr, on=["dataset","defense"], how="left")
dd = dd[["dataset","defense","T1_rel_red_1000","T1_p_1000","T1_rel_red_2000","T1_p_2000","paired_err_cut_2000_vs_1000","paired_p","diff_ci_lo","diff_ci_hi","T2_holm_sig_1000","T2_holm_sig_2000","T2_targets","T2_mean_auc","fid_1000","fid_2000"]]
dd.to_csv(OUT + "/tables/tab_defenses_2000_vs_1000_shadows.csv", index=False)
print(dd.round(4).to_string())

# %% Write auxiliary-data mismatch tables
am = sb[sb.setting.isin(["shadows500","aux_mm50","aux_mm25"]) & (sb.defense=="none")][["dataset","setting","shadows","T1_rel_red","T1_p","T2_holm_sig","T2_targets","T2_mean_auc","T2_tpr_1fpr","T3_rel_red"]].copy()
pam = pt[(pt.comparison=="aux_mismatch")&(pt.group=="noniid")][["dataset","setting_a","err","err_base","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi"]].rename(columns={"setting_a":"setting","err":"err_mismatch","err_base":"err_full_pool","rel_reduction":"paired_err_cut_vs_full","wilcoxon_p":"paired_p"})
am = am.merge(pam, on=["dataset","setting"], how="left")
am["setting"] = pd.Categorical(am.setting, ["shadows500","aux_mm50","aux_mm25"]); am = am.sort_values(["dataset","setting"])
am.to_csv(OUT + "/tables/tab_aux_mismatch.csv", index=False)
print(am.round(4).to_string())
mm.to_csv(OUT + "/tables/tab_aux_mismatch_pool_counts.csv", index=False)
# class-level diagnostic: mean predicted share per class, all 3 datasets
rows = []
for ds in ["cic","edge","unsw"]:
    zz = np.load(B + f"/preds_abl_att_{ds}.npz", allow_pickle=False)
    nm = mm[(mm.dataset==ds)&(mm.pool=="mm50")].sort_values("cls")
    for i, r in enumerate(nm.itertuples()):
        rows.append(dict(dataset=ds, cls=r.cls, cls_name=r.cls_name, shifted=r.shifted,
            pred_full500=zz["shadows500__none__adaptive__T1"][:, i].mean(), pred_mm50=zz["aux_mm50__none__adaptive__T1"][:, i].mean(), pred_mm25=zz["aux_mm25__none__adaptive__T1"][:, i].mean(),
            prior_full500=zz["shadows500__prior__T1"][:, i].mean(), prior_mm25=zz["aux_mm25__prior__T1"][:, i].mean(),
            mean_abs_change_mm25=np.abs(zz["aux_mm25__none__adaptive__T1"][:, i]-zz["shadows500__none__adaptive__T1"][:, i]).mean()))
cd = pd.DataFrame(rows); cd.to_csv(OUT + "/tables/tab_aux_mismatch_class_shift_diagnostic.csv", index=False)
print(cd.sort_values(["dataset","mean_abs_change_mm25"], ascending=[True,False]).groupby("dataset").head(3).round(4).to_string())
print("note: predictions averaged over all 350 victims (incl. alpha 100)")

# %% Print values for the K figure
figdefs = ["none","dp_rec_q50_eps1","dp_up_eps100","topk_idx_k5","dp_rec_q50_eps0.1","secagg"]
s = kk[kk.defense.isin(figdefs)].pivot_table(index=["dataset","defense"], columns="K", values=["T1_rel_red","fid_clean_spearman"]).round(3)
print(s.to_string())

# %% Draw leakage and fidelity vs K figure
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
apply_figure_style(sizes=(9, 8, 7))
DSN = {"cic": "CICIoT2023", "edge": "Edge-IIoTset", "unsw": "UNSW-NB15"}
STY = {
 "none":              dict(label="no defense", color="black", marker="*", ms=7, ls="-"),
 "dp_rec_q50_eps1":   dict(label="record-level DP, ε = 1", color="#0072B2", marker="o", ms=4, ls="-"),
 "dp_up_eps100":      dict(label="upload-level DP, ε = 100", color="#D55E00", marker="s", ms=4, ls="-"),
 "topk_idx_k5":       dict(label="top-5 feature indices", color="#6B6B6B", marker="^", ms=5, ls="-", mfc="white"),
 "dp_rec_q50_eps0.1": dict(label="record-level DP, ε = 0.1", color="#56B4E9", marker="o", ms=4, ls="--", mfc="white"),
 "secagg":            dict(label="secure aggregation", color="#009E73", marker="D", ms=4, ls="-"),
}
Ks = [5, 10, 20]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row", gridspec_kw=dict(wspace=0.08, hspace=0.22))
for j, ds in enumerate(["cic", "edge", "unsw"]):
    d = kk[kk.dataset == ds]
    for dfn, st in STY.items():
        r = d[d.defense == dfn].set_index("K").reindex(Ks)
        kw = dict(color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"], lw=1.2, mec=st["color"], mfc=st.get("mfc", st["color"]))
        axes[0, j].plot(Ks, 100 * r.T1_rel_red, **kw, zorder=4 if dfn in ("none", "secagg") else 3)
        if dfn not in ("none", "secagg"):
            axes[1, j].plot(Ks, r.fid_clean_spearman, **kw, zorder=3)
    axes[0, j].axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    axes[1, j].axhline(1.0, color="black", lw=0.9, ls=":", zorder=2)
    axes[0, j].set_title(DSN[ds])
    axes[1, j].set_xscale("log")
    axes[1, j].xaxis.set_major_locator(FixedLocator(Ks)); axes[1, j].xaxis.set_major_formatter(FixedFormatter(["5", "10", "20"])); axes[1, j].xaxis.set_minor_locator(NullLocator())
axes[0, 0].set_xlim(4.4, 22.5)
axes[0, 0].set_ylim(-6, 48); axes[1, 0].set_ylim(0.25, 1.06)
axes[0, 0].set_ylabel("Class-mix error\nreduction (%)")
axes[1, 0].set_ylabel("Fidelity of global\nexplanation (Spearman ρ)")
axes[1, 1].set_xlabel("Clients per federation (K)")
axes[1, 2].text(21.5, 1.0 - 0.025, "no defense and secure\naggregation: ρ = 1", ha="right", va="top", fontsize=7, color="#444444")
goodness_arrow(axes[0, 2], "lower = more private", loc="upper right")
goodness_arrow(axes[1, 0], "higher = better", loc="lower right")
panel_letter(axes[0, 0], "a"); panel_letter(axes[1, 0], "b")
h = [Line2D([], [], color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"], lw=1.2, mec=st["color"], mfc=st.get("mfc", st["color"]), label=st["label"]) for st in STY.values()]
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.955), frameon=False, fontsize=8, handlelength=2.2, columnspacing=1.2)
# Shows: Leakage and fidelity vs clients per federation: line plots, K = 5, 10, 20 across; (a) class-mix error reduction up, (b) fidelity up; CICIoT2023, Edge-IIoTset, UNSW-NB15. No defense falls 35.0→21.4%, 42.3→33.7%, 33.4→25.4%; secure aggregation stays at or below 1.4%.
# Methods:
# 1. Notebook 06a Kaggle run: 300 non-IID victim clients per K and dataset (alpha 0.1, 0.5, 1.0; 5 seeds), 500 shadow clients built at the same K.
# 2. K = 5 uses the first 500 of notebook 05's shadows and its non-IID victims; K = 10 and 20 use new partitions with the same client pipeline.
# 3. Each defense is applied to every upload; the adaptive attacker picks its meta-model by 5-fold CV on the defended shadows.
# 4. (a) relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 victims.
# 5. (b) Spearman rho between the plain mean of defended uploads and the undefended mean, averaged over the victim federations.
# 6. Five of 28 defenses shown; all 28 are in tab_k_ablation_all_defenses.csv.
fig.savefig("nb06_analysis/figures/fig_k_ablation.png")
check_figure(fig, "nb06_analysis/figures/fig_k_ablation.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw K figure with the note moved
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row", gridspec_kw=dict(wspace=0.08, hspace=0.22))
for j, ds in enumerate(["cic", "edge", "unsw"]):
    d = kk[kk.dataset == ds]
    for dfn, st in STY.items():
        r = d[d.defense == dfn].set_index("K").reindex(Ks)
        kw = dict(color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"], lw=1.2, mec=st["color"], mfc=st.get("mfc", st["color"]))
        axes[0, j].plot(Ks, 100 * r.T1_rel_red, **kw, zorder=4 if dfn in ("none", "secagg") else 3)
        if dfn not in ("none", "secagg"):
            axes[1, j].plot(Ks, r.fid_clean_spearman, **kw, zorder=3)
    axes[0, j].axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    axes[1, j].axhline(1.0, color="black", lw=0.9, ls=":", zorder=2)
    axes[0, j].set_title(DSN[ds])
    axes[1, j].set_xscale("log")
    axes[1, j].xaxis.set_major_locator(FixedLocator(Ks)); axes[1, j].xaxis.set_major_formatter(FixedFormatter(["5", "10", "20"])); axes[1, j].xaxis.set_minor_locator(NullLocator())
axes[0, 0].set_xlim(4.4, 22.5)
axes[0, 0].set_ylim(-6, 48); axes[1, 0].set_ylim(0.25, 1.06)
axes[0, 0].set_ylabel("Class-mix error\nreduction (%)")
axes[1, 0].set_ylabel("Fidelity of global\nexplanation (Spearman ρ)")
axes[1, 1].set_xlabel("Clients per federation (K)")
axes[1, 1].text(4.7, 0.975, "no defense and secure\naggregation: ρ = 1", ha="left", va="top", fontsize=7, color="#444444")
goodness_arrow(axes[0, 2], "lower = more private", loc="upper right")
goodness_arrow(axes[1, 0], "higher = better", loc="lower right")
panel_letter(axes[0, 0], "a"); panel_letter(axes[1, 0], "b")
h = [Line2D([], [], color=st["color"], marker=st["marker"], ms=st["ms"], ls=st["ls"], lw=1.2, mec=st["color"], mfc=st.get("mfc", st["color"]), label=st["label"]) for st in STY.values()]
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.955), frameon=False, fontsize=8, handlelength=2.2, columnspacing=1.2)
# Shows: Leakage and fidelity vs clients per federation: line plots, K = 5, 10, 20 across; (a) class-mix error reduction up, (b) fidelity up; CICIoT2023, Edge-IIoTset, UNSW-NB15. No defense falls 35.0→21.4%, 42.3→33.7%, 33.4→25.4%; secure aggregation stays at or below 1.4%.
# Changed: the rho = 1 note moved to the Edge-IIoTset panel, off the UNSW-NB15 lines.
# Methods:
# 1. Notebook 06a Kaggle run: 300 non-IID victim clients per K and dataset (alpha 0.1, 0.5, 1.0; 5 seeds), 500 shadow clients built at the same K.
# 2. K = 5 uses the first 500 of notebook 05's shadows and its non-IID victims; K = 10 and 20 use new partitions with the same client pipeline.
# 3. Each defense is applied to every upload; the adaptive attacker picks its meta-model by 5-fold CV on the defended shadows.
# 4. (a) relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 victims.
# 5. (b) Spearman rho between the plain mean of defended uploads and the undefended mean, averaged over the victim federations.
# 6. Five of 28 defenses shown; all 28 are in tab_k_ablation_all_defenses.csv.
fig.savefig("nb06_analysis/figures/fig_k_ablation.png")
check_figure(fig, "nb06_analysis/figures/fig_k_ablation.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Check for earlier dataset colours
print({k: globals().get(k) for k in ["dcol","dmk","NAMES"]})

# %% Read dataset colours from the Step 4 budget figure
from PIL import Image
im = np.asarray(Image.open("nb04_analysis/figures/fig_attacker_budget.png").convert("RGB"))
# collect saturated colours
px = im.reshape(-1, 3); sat = (px.max(1).astype(int) - px.min(1)) > 80
vals, cnt = np.unique(px[sat], axis=0, return_counts=True)
top = vals[np.argsort(-cnt)[:8]]; print(["#%02x%02x%02x" % tuple(v) for v in top], np.sort(cnt)[::-1][:8])

# %% Print values for the budget figure
print(bud2.assign(T1=lambda d: (100*d.T1_rel_red).round(1), auc=lambda d: d.T2_mean_auc.round(3))[["dataset","shadows","T1","auc"]].pivot(index="shadows", columns="dataset").to_string())
print(am.assign(T1=lambda d: (100*d.T1_rel_red).round(1))[["dataset","setting","T1","paired_err_cut_vs_full","paired_p"]].round(4).to_string())

# %% Draw shadow budget and aux mismatch figure
apply_figure_style(sizes=(9, 8, 7))
dcol = {"cic": "#1f4e9c", "edge": "#b35806", "unsw": "#5e3c99"}; dmk = {"cic": "o", "edge": "s", "unsw": "^"}
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.9], wspace=0.55))
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    r = bud2[bud2.dataset == ds].sort_values("shadows")
    a1.plot(r.shadows, 100 * r.T1_rel_red, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    a2.plot(r.shadows, r.T2_mean_auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.shadows.values); ys.append(r.T2_mean_auc.values); labs.append(DSN[ds]); cs.append(dcol[ds])
    m = am[am.dataset == ds].set_index("setting").reindex(["shadows500", "aux_mm50", "aux_mm25"])
    a3.plot([0, 1, 2], 100 * m.T1_rel_red.values, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1k", "2k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients")
a1.set_xlim(105, 2400); a2.set_xlim(105, 4600)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 48)
a1.set_title("Class mix, no defense")
a2.set_ylabel("Mean AUC, primary\npresence targets"); a2.set_ylim(0.66, 0.9)
a2.set_title("Rare-class presence (≥ 20)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
a3.set_xticks([0, 1, 2]); a3.set_xticklabels(["all", "50%", "25%"]); a3.set_xlim(-0.3, 2.3)
a3.set_xlabel("Rare-class rows kept\nin attacker's data"); a3.set_ylim(20, 48)
a3.set_title("Mismatch, 500 shadows")
panel_letter(a1, "a"); panel_letter(a2, "b"); panel_letter(a3, "c")
# Shows: Attacker budget and data mismatch: line plots; (a) class-mix error reduction and (b) mean primary presence AUC vs shadow clients 125-2,000; (c) reduction when rare-class aux rows are cut. Edge-IIoTset flat after 1k (43.5→43.7%); at 25% it drops 42.3→23.6%.
# Methods:
# 1. Notebook 06b Kaggle run: the same 300 non-IID victims per dataset as notebooks 04 and 05; no defense.
# 2. (a, b) The attacker trains on the first 125 to 2,000 shadows (1,000 new shadows continue notebook 05's rule); meta-models re-chosen by CV each time.
# 3. (a) 1 - mean class-mix error / prior-mean error; (b) mean AUC over the pre-registered primary targets (6, 6, 9 per dataset).
# 4. (c) 500 shadows built from an auxiliary pool where every class with fewer than 1,500 client-pool rows keeps 50% or 25% of its rows; "all" is the first 500 full-pool shadows.
# 5. Colours and markers mark datasets as in panel b's labels.
fig.savefig("nb06_analysis/figures/fig_shadow_budget_mismatch.png")
check_figure(fig, "nb06_analysis/figures/fig_shadow_budget_mismatch.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw budget figure with panel c axis label
apply_figure_style(sizes=(9, 8, 7))
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.9], wspace=0.6))
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    r = bud2[bud2.dataset == ds].sort_values("shadows")
    a1.plot(r.shadows, 100 * r.T1_rel_red, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    a2.plot(r.shadows, r.T2_mean_auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.shadows.values); ys.append(r.T2_mean_auc.values); labs.append(DSN[ds]); cs.append(dcol[ds])
    m = am[am.dataset == ds].set_index("setting").reindex(["shadows500", "aux_mm50", "aux_mm25"])
    a3.plot([0, 1, 2], 100 * m.T1_rel_red.values, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1k", "2k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients")
a1.set_xlim(105, 2400); a2.set_xlim(105, 4600)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 48)
a1.set_title("Class mix, no defense")
a2.set_ylabel("Mean AUC, primary\npresence targets"); a2.set_ylim(0.66, 0.9)
a2.set_title("Rare-class presence (≥ 20)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
a3.set_xticks([0, 1, 2]); a3.set_xticklabels(["all", "50%", "25%"]); a3.set_xlim(-0.3, 2.3)
a3.set_xlabel("Rare-class rows kept\nin attacker's data"); a3.set_ylim(20, 48)
a3.set_ylabel("Class-mix error\nreduction (%)")
a3.set_title("Mismatch, 500 shadows")
panel_letter(a1, "a"); panel_letter(a2, "b"); panel_letter(a3, "c")
# Shows: Attacker budget and data mismatch: line plots; (a) class-mix error reduction and (b) mean primary presence AUC vs shadow clients 125-2,000; (c) reduction when rare-class aux rows are cut. Edge-IIoTset flat after 1k (43.5→43.7%); at 25% it drops 42.3→23.6%.
# Changed: y-axis label added to panel c.
# Methods:
# 1. Notebook 06b Kaggle run: the same 300 non-IID victims per dataset as notebooks 04 and 05; no defense.
# 2. (a, b) The attacker trains on the first 125 to 2,000 shadows (1,000 new shadows continue notebook 05's rule); meta-models re-chosen by CV each time.
# 3. (a) 1 - mean class-mix error / prior-mean error; (b) mean AUC over the pre-registered primary targets (6, 6, 9 per dataset).
# 4. (c) 500 shadows built from an auxiliary pool where every class with fewer than 1,500 client-pool rows keeps 50% or 25% of its rows; "all" is the first 500 full-pool shadows.
# 5. Colours and markers mark datasets as in panel b's labels.
fig.savefig("nb06_analysis/figures/fig_shadow_budget_mismatch.png")
check_figure(fig, "nb06_analysis/figures/fig_shadow_budget_mismatch.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw budget figure with shared-axis layout
apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 2.8))
outer = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.3], wspace=0.42)
left = outer[0].subgridspec(1, 2, width_ratios=[1.3, 0.75], wspace=0.06)
a1 = fig.add_subplot(left[0]); a3 = fig.add_subplot(left[1], sharey=a1); a2 = fig.add_subplot(outer[1])
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    r = bud2[bud2.dataset == ds].sort_values("shadows")
    a1.plot(r.shadows, 100 * r.T1_rel_red, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    a2.plot(r.shadows, r.T2_mean_auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.shadows.values); ys.append(r.T2_mean_auc.values); labs.append(DSN[ds]); cs.append(dcol[ds])
    m = am[am.dataset == ds].set_index("setting").reindex(["shadows500", "aux_mm50", "aux_mm25"])
    a3.plot([0, 1, 2], 100 * m.T1_rel_red.values, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1k", "2k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients")
a1.set_xlim(105, 2400); a2.set_xlim(105, 5200)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 48)
a1.set_title("Class mix: shadow budget")
plt.setp(a3.get_yticklabels(), visible=False)
a3.set_xticks([0, 1, 2]); a3.set_xticklabels(["all", "50%", "25%"]); a3.set_xlim(-0.35, 2.35)
a3.set_xlabel("Rare-class rows\nkept (500 shadows)")
a3.set_title("aux. mismatch")
a2.set_ylabel("Mean AUC, primary\npresence targets"); a2.set_ylim(0.66, 0.9)
a2.set_title("Rare-class presence (≥ 20)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
panel_letter(a1, "a"); panel_letter(a3, "b", dx=-0.08); panel_letter(a2, "c")
# Shows: Attacker budget and data mismatch: line plots; (a) class-mix error reduction vs shadow clients 125-2,000, (b) with rare-class aux rows cut, (c) mean primary presence AUC. Edge-IIoTset flat after 1k (43.5→43.7%); at 25% it drops 42.3→23.6%.
# Changed: mismatch panel moved next to panel a and shares its y-axis; presence AUC is now panel c.
# Methods:
# 1. Notebook 06b Kaggle run: the same 300 non-IID victims per dataset as notebooks 04 and 05; no defense.
# 2. (a, c) The attacker trains on the first 125 to 2,000 shadows (1,000 new shadows continue notebook 05's rule); meta-models re-chosen by CV each time.
# 3. (a, b) 1 - mean class-mix error / prior-mean error; (c) mean AUC over the pre-registered primary targets (6, 6, 9 per dataset).
# 4. (b) 500 shadows built from an auxiliary pool where every class with fewer than 1,500 client-pool rows keeps 50% or 25% of its rows; "all" is the first 500 full-pool shadows.
# 5. Colours and markers mark datasets as in panel c's labels.
fig.savefig("nb06_analysis/figures/fig_shadow_budget_mismatch.png")
check_figure(fig, "nb06_analysis/figures/fig_shadow_budget_mismatch.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Fix panel b title placement
apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 2.8))
outer = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.3], wspace=0.42)
left = outer[0].subgridspec(1, 2, width_ratios=[1.3, 0.75], wspace=0.06)
a1 = fig.add_subplot(left[0]); a3 = fig.add_subplot(left[1], sharey=a1); a2 = fig.add_subplot(outer[1])
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    r = bud2[bud2.dataset == ds].sort_values("shadows")
    a1.plot(r.shadows, 100 * r.T1_rel_red, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    a2.plot(r.shadows, r.T2_mean_auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.shadows.values); ys.append(r.T2_mean_auc.values); labs.append(DSN[ds]); cs.append(dcol[ds])
    m = am[am.dataset == ds].set_index("setting").reindex(["shadows500", "aux_mm50", "aux_mm25"])
    a3.plot([0, 1, 2], 100 * m.T1_rel_red.values, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1k", "2k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients")
a1.set_xlim(105, 2400); a2.set_xlim(105, 5200)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 48)
a1.set_title("Class mix: shadow budget")
plt.setp(a3.get_yticklabels(), visible=False)
a3.set_xticks([0, 1, 2]); a3.set_xticklabels(["all", "50%", "25%"]); a3.set_xlim(-0.35, 2.35)
a3.set_xlabel("Rare-class rows\nkept (500 shadows)")
a3.set_title("aux. mismatch", loc="right")
a2.set_ylabel("Mean AUC, primary\npresence targets"); a2.set_ylim(0.66, 0.9)
a2.set_title("Rare-class presence (≥ 20)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
panel_letter(a1, "a"); panel_letter(a3, "b", dx=0.0); panel_letter(a2, "c")
# Shows: Attacker budget and data mismatch: line plots; (a) class-mix error reduction vs shadow clients 125-2,000, (b) with rare-class aux rows cut, (c) mean primary presence AUC. Edge-IIoTset flat after 1k (43.5→43.7%); at 25% it drops 42.3→23.6%.
# Changed: panel b's title right-aligned so it clears the panel letter.
# Methods:
# 1. Notebook 06b Kaggle run: the same 300 non-IID victims per dataset as notebooks 04 and 05; no defense.
# 2. (a, c) The attacker trains on the first 125 to 2,000 shadows (1,000 new shadows continue notebook 05's rule); meta-models re-chosen by CV each time.
# 3. (a, b) 1 - mean class-mix error / prior-mean error; (c) mean AUC over the pre-registered primary targets (6, 6, 9 per dataset).
# 4. (b) 500 shadows built from an auxiliary pool where every class with fewer than 1,500 client-pool rows keeps 50% or 25% of its rows; "all" is the first 500 full-pool shadows.
# 5. Colours and markers mark datasets as in panel c's labels.
fig.savefig("nb06_analysis/figures/fig_shadow_budget_mismatch.png")
check_figure(fig, "nb06_analysis/figures/fig_shadow_budget_mismatch.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Shorten panel titles in budget figure
apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 2.8))
outer = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.3], wspace=0.42)
left = outer[0].subgridspec(1, 2, width_ratios=[1.3, 0.75], wspace=0.06)
a1 = fig.add_subplot(left[0]); a3 = fig.add_subplot(left[1], sharey=a1); a2 = fig.add_subplot(outer[1])
xs, ys, labs, cs = [], [], [], []
for ds in ["cic", "edge", "unsw"]:
    r = bud2[bud2.dataset == ds].sort_values("shadows")
    a1.plot(r.shadows, 100 * r.T1_rel_red, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    a2.plot(r.shadows, r.T2_mean_auc, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
    xs.append(r.shadows.values); ys.append(r.T2_mean_auc.values); labs.append(DSN[ds]); cs.append(dcol[ds])
    m = am[am.dataset == ds].set_index("setting").reindex(["shadows500", "aux_mm50", "aux_mm25"])
    a3.plot([0, 1, 2], 100 * m.T1_rel_red.values, marker=dmk[ds], color=dcol[ds], lw=1.6, ms=4)
for ax in (a1, a2):
    ax.set_xscale("log", base=2); ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1k", "2k"])
    ax.minorticks_off(); ax.set_xlabel("Shadow clients")
a1.set_xlim(105, 2400); a2.set_xlim(105, 5200)
a1.set_ylabel("Class-mix error reduction\nvs prior mean (%)"); a1.set_ylim(20, 48)
a1.set_title("Class mix vs budget")
plt.setp(a3.get_yticklabels(), visible=False)
a3.set_xticks([0, 1, 2]); a3.set_xticklabels(["all", "50%", "25%"]); a3.set_xlim(-0.35, 2.35)
a3.set_xlabel("Rare-class rows\nkept (500 shadows)")
a3.set_title("Mismatch", loc="right")
a2.set_ylabel("Mean AUC, primary\npresence targets"); a2.set_ylim(0.66, 0.9)
a2.set_title("Rare-class presence (≥ 20)")
end_of_line_labels(a2, xs, ys, labs, colors=cs, dx=0.04)
panel_letter(a1, "a"); panel_letter(a3, "b", dx=0.0); panel_letter(a2, "c")
# Shows: Attacker budget and data mismatch: line plots; (a) class-mix error reduction vs shadow clients 125-2,000, (b) with rare-class aux rows cut, (c) mean primary presence AUC. Edge-IIoTset flat after 1k (43.5→43.7%); at 25% it drops 42.3→23.6%.
# Changed: shorter titles for panels a and b so the panel letter b stands clear.
# Methods:
# 1. Notebook 06b Kaggle run: the same 300 non-IID victims per dataset as notebooks 04 and 05; no defense.
# 2. (a, c) The attacker trains on the first 125 to 2,000 shadows (1,000 new shadows continue notebook 05's rule); meta-models re-chosen by CV each time.
# 3. (a, b) 1 - mean class-mix error / prior-mean error; (c) mean AUC over the pre-registered primary targets (6, 6, 9 per dataset).
# 4. (b) 500 shadows built from an auxiliary pool where every class with fewer than 1,500 client-pool rows keeps 50% or 25% of its rows; "all" is the first 500 full-pool shadows.
# 5. Colours and markers mark datasets as in panel c's labels.
fig.savefig("nb06_analysis/figures/fig_shadow_budget_mismatch.png")
check_figure(fig, "nb06_analysis/figures/fig_shadow_budget_mismatch.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Draw top-k size trade-off figure
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
KST = {"idx": dict(color="#6B6B6B", marker="^", ls="--", mfc="white", label="top-k feature indices only"),
       "val": dict(color="#CC79A7", marker="v", ls="-", mfc="#CC79A7", label="top-k indices and values")}
for ax, ds in zip(axes, ["cic", "edge", "unsw"]):
    d = tk2[tk2.dataset == ds]
    for kind, st in KST.items():
        r = d[d.kind == kind].sort_values("k")
        ax.plot(r.fid_clean_spearman, 100 * r.T1_rel_red, color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, zorder=3)
        for x, y, k in zip(r.fid_clean_spearman, 100 * r.T1_rel_red, r.k.astype(int)):
            if k in (1, 20):
                ax.annotate(f"k={k}", (x, y), xytext=(4, -9 if kind == "idx" else 5), textcoords="offset points", fontsize=7, color="#444444" if kind == "idx" else "#8A3F6E")
    n0 = d[d.kind == "none"].iloc[0]
    ax.scatter([n0.fid_clean_spearman], [100 * n0.T1_rel_red], s=70, c="black", marker="*", zorder=5)
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    ax.set_title(DSN[ds]); ax.set_xlim(0.25, 1.08)
axes[0].set_ylim(-2, 48)
axes[0].set_ylabel("Class-mix error\nreduction (%)")
axes[1].set_xlabel("Fidelity of global explanation (Spearman ρ with the undefended one)")
goodness_arrow(axes[0], "lower = more private", loc="upper left")
h = [Line2D([], [], color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, label=st["label"]) for st in KST.values()]
h.append(Line2D([], [], color="black", marker="*", ls="", ms=8, label="no defense"))
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93), frameon=False, fontsize=8, columnspacing=1.4)
# Shows: Top-k size sweep: privacy vs fidelity, fidelity across, class-mix error reduction up, k = 1, 3, 5, 10, 20; CICIoT2023, Edge-IIoTset, UNSW-NB15. Indices-only k=20 keeps fidelity 0.88-0.94 with 7.8-12.6% reduction; with values k=20 is near no defense.
# Methods:
# 1. Notebook 06a Kaggle run at K = 5 with notebook 05's 350 victims and 1,000 shadows; rows k = 5 and 10 repeat notebook 05 exactly.
# 2. Each client uploads only its k largest phi features: indices only (a 0/1 mask) or indices with their values (other features set to 0).
# 3. Adaptive attacker: meta-model picked by 5-fold CV on the defended shadows.
# 4. y: relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 non-IID victims.
# 5. x: Spearman rho between the plain mean of defended uploads and the undefended mean, averaged over the victim federations.
fig.savefig("nb06_analysis/figures/fig_topk_tradeoff.png")
check_figure(fig, "nb06_analysis/figures/fig_topk_tradeoff.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw top-k figure with labels moved
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
OFF = {("idx", 1): (4, -10, "left"), ("idx", 20): (4, -10, "left"), ("val", 1): (-2, 7, "left"), ("val", 20): (-9, 4, "right")}
for ax, ds in zip(axes, ["cic", "edge", "unsw"]):
    d = tk2[tk2.dataset == ds]
    for kind, st in KST.items():
        r = d[d.kind == kind].sort_values("k")
        ax.plot(r.fid_clean_spearman, 100 * r.T1_rel_red, color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, zorder=3)
        for x, y, k in zip(r.fid_clean_spearman, 100 * r.T1_rel_red, r.k.astype(int)):
            if k in (1, 20):
                dx, dy, ha = OFF[(kind, k)]
                ax.annotate(f"k={k}", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7, color="#444444" if kind == "idx" else "#8A3F6E")
    n0 = d[d.kind == "none"].iloc[0]
    ax.scatter([n0.fid_clean_spearman], [100 * n0.T1_rel_red], s=70, c="black", marker="*", zorder=5)
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    ax.set_title(DSN[ds]); ax.set_xlim(0.25, 1.05)
axes[0].set_ylim(-2, 50)
axes[0].set_ylabel("Class-mix error\nreduction (%)")
axes[1].set_xlabel("Fidelity of global explanation (Spearman ρ with the undefended one)")
goodness_arrow(axes[0], "lower = more private", loc="upper left")
h = [Line2D([], [], color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, label=st["label"]) for st in KST.values()]
h.append(Line2D([], [], color="black", marker="*", ls="", ms=8, label="no defense"))
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93), frameon=False, fontsize=8, columnspacing=1.4)
# Shows: Top-k size sweep: privacy vs fidelity, fidelity across, class-mix error reduction up, k = 1, 3, 5, 10, 20; CICIoT2023, Edge-IIoTset, UNSW-NB15. Indices-only k=20 keeps fidelity 0.88-0.94 with 7.8-12.6% reduction; with values k=20 is near no defense.
# Changed: k labels placed off the lines and inside their own panels.
# Methods:
# 1. Notebook 06a Kaggle run at K = 5 with notebook 05's 350 victims and 1,000 shadows; rows k = 5 and 10 repeat notebook 05 exactly.
# 2. Each client uploads only its k largest phi features: indices only (a 0/1 mask) or indices with their values (other features set to 0).
# 3. Adaptive attacker: meta-model picked by 5-fold CV on the defended shadows.
# 4. y: relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 non-IID victims.
# 5. x: Spearman rho between the plain mean of defended uploads and the undefended mean, averaged over the victim federations.
fig.savefig("nb06_analysis/figures/fig_topk_tradeoff.png")
check_figure(fig, "nb06_analysis/figures/fig_topk_tradeoff.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Move k=1 label in top-k figure
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
OFF = {("idx", 1): (4, -10, "left"), ("idx", 20): (4, -10, "left"), ("val", 1): (-6, -2, "right"), ("val", 20): (-9, 4, "right")}
for ax, ds in zip(axes, ["cic", "edge", "unsw"]):
    d = tk2[tk2.dataset == ds]
    for kind, st in KST.items():
        r = d[d.kind == kind].sort_values("k")
        ax.plot(r.fid_clean_spearman, 100 * r.T1_rel_red, color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, zorder=3)
        for x, y, k in zip(r.fid_clean_spearman, 100 * r.T1_rel_red, r.k.astype(int)):
            if k in (1, 20):
                dx, dy, ha = OFF[(kind, k)]
                ax.annotate(f"k={k}", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7, color="#444444" if kind == "idx" else "#8A3F6E")
    n0 = d[d.kind == "none"].iloc[0]
    ax.scatter([n0.fid_clean_spearman], [100 * n0.T1_rel_red], s=70, c="black", marker="*", zorder=5)
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    ax.set_title(DSN[ds]); ax.set_xlim(0.15, 1.05)
axes[0].set_ylim(-2, 50)
axes[0].set_ylabel("Class-mix error\nreduction (%)")
axes[1].set_xlabel("Fidelity of global explanation (Spearman ρ with the undefended one)")
goodness_arrow(axes[0], "lower = more private", loc="upper left")
h = [Line2D([], [], color=st["color"], marker=st["marker"], ls=st["ls"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.2, label=st["label"]) for st in KST.values()]
h.append(Line2D([], [], color="black", marker="*", ls="", ms=8, label="no defense"))
fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93), frameon=False, fontsize=8, columnspacing=1.4)
# Shows: Top-k size sweep: privacy vs fidelity, fidelity across, class-mix error reduction up, k = 1, 3, 5, 10, 20; CICIoT2023, Edge-IIoTset, UNSW-NB15. Indices-only k=20 keeps fidelity 0.88-0.94 with 7.8-12.6% reduction; with values k=20 is near no defense.
# Changed: the k=1 label of the values series moved to the left of its point.
# Methods:
# 1. Notebook 06a Kaggle run at K = 5 with notebook 05's 350 victims and 1,000 shadows; rows k = 5 and 10 repeat notebook 05 exactly.
# 2. Each client uploads only its k largest phi features: indices only (a 0/1 mask) or indices with their values (other features set to 0).
# 3. Adaptive attacker: meta-model picked by 5-fold CV on the defended shadows.
# 4. y: relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 non-IID victims.
# 5. x: Spearman rho between the plain mean of defended uploads and the undefended mean, averaged over the victim federations.
fig.savefig("nb06_analysis/figures/fig_topk_tradeoff.png")
check_figure(fig, "nb06_analysis/figures/fig_topk_tradeoff.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Read run headers and checksums of all Kaggle zips
import zipfile, re, hashlib
P = ZIPS
zips = ["step2_nb01_report.zip","step2_nb02_report.zip","step3_nb03_report.zip",
        "step4_nb04_report.zip","step5_nb05_report.zip","step6a_nb06a_report.zip","step6b_nb06b_report.zip"]
rows = []
for zp in zips:
    full = os.path.join(P, zp); h = hashlib.sha256(open(full, "rb").read()).hexdigest()
    with zipfile.ZipFile(full) as zf:
        names = zf.namelist()
        md = [n for n in names if n.endswith("_report.md") or re.search(r"report\.md$", n)]
        head = zf.read(md[0]).decode("utf-8", "replace")[:600] if md else ""
        vj = [n for n in names if n.endswith("versions.json")]
        ver = zf.read(vj[0]).decode()[:400] if vj else ""
    created = re.search(r"created ([0-9T:\-+.]+)", head); total = re.search(r"total ([0-9.]+) min", head)
    rows.append(dict(zip=zp, sha256=h, bytes=os.path.getsize(full), entries=len(names), report=md[0] if md else "", created=created.group(1) if created else "", total_min=total.group(1) if total else ""))
    print(zp, "|", md[:1], "|", head[:300].replace("\n", " / ")); print("   versions:", ver.replace("\n", " ")[:300])
zt = pd.DataFrame(rows); print(zt.drop(columns="sha256").to_string())

# %% Build Markdown tables for the write-up
def mdt(df):
    d = df.copy(); d.columns = [str(c).replace("|", "\\|") for c in d.columns]
    out = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    for _, r in d.iterrows(): out += "| " + " | ".join(str(v).replace("|", "\\|") for v in r.values) + " |\n"
    return out
def fp(p): return "<1e-300" if p == 0 else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")
pct = lambda v: f"{100*v:.1f}"
# Table 1: K ablation key defenses
t1 = kk[kk.defense.isin(key)].copy(); t1["o"] = t1.defense.map({k: i for i, k in enumerate(key)})
T1 = {}
for ds in ["cic","edge","unsw"]:
    x = t1[t1.dataset == ds].sort_values(["o","K"])
    rows = []
    for dfn, g in x.groupby("o", sort=True):
        g = g.set_index("K"); r = {"defense": g.defense.iloc[0]}
        for K in Ks: r[f"T1 % K{K}"] = f"{pct(g.loc[K,'T1_rel_red'])} ({fp(g.loc[K,'T1_p'])})"
        for K in Ks: r[f"T2 K{K}"] = f"{int(g.loc[K,'T2_holm_sig'])}/{int(g.loc[K,'T2_targets'])}"
        for K in Ks: r[f"fid K{K}"] = f"{g.loc[K,'fid_clean_spearman']:.2f}"
        rows.append(r)
    T1[ds] = pd.DataFrame(rows)
print(mdt(T1["cic"])[:900])

# %% Write part 1 of the Step 6 analysis report
g = lambda ds, setting, dfn, col: sa[(sa.dataset==ds)&(sa.setting==setting)&(sa.defense==dfn)][col].iloc[0]
gb = lambda ds, setting, dfn, col: sb[(sb.dataset==ds)&(sb.setting==setting)&(sb.defense==dfn)][col].iloc[0]
L = []
A_ = L.append
A_("# Step 6 real Kaggle runs (notebooks 06a and 06b): analysis\n")
A_("Analysis date 19 Dec 2026. Every number below is computed from the two Kaggle report zips (no new experiment). "
   "Tables are in `tables/`, figures in `figures/`. Abbreviations: T1 = class-mix error reduction vs the shadow prior mean (%), pooled over the 300 non-IID victims (alpha 0.1, 0.5, 1.0); "
   "p = Wilcoxon signed-rank (victims are the test unit); T2 = pre-registered primary rare-class presence targets (>= 20 records) that are Holm-significant / number of targets; "
   "fid = Spearman rho between the plain mean of defended uploads and the undefended mean (fidelity of the server's global explanation). Attacker: adaptive (meta-model chosen by 5-fold CV on defended shadows).\n")
A_("## 0. Runs and built-in checks\n")
A_(mdt(zt[zt.zip.str.contains("step6")][["zip","sha256","entries","created","total_min"]].rename(columns={"total_min":"minutes"})))
ck = pd.read_csv(A + "/check_vs_nb05.csv"); tc = pd.read_csv(A + "/topk_check_vs_nb05.csv"); cb = pd.read_csv(B + "/check_vs_nb05.csv")
A_(f"\n- 06a, K = 5 utility federations rebuilt from notebook 05's victim partitions: {len(ck)} files, {int(ck.clients.sum())} clients, all client sizes equal: {bool(ck.same_n.all())}; max |phi difference| {ck.max_abs_phi_diff.max():.1e} (LightGBM threads on Kaggle, as in Step 5).")
A_(f"- 06a, top-k rows that repeat notebook 05 (none, top-5, top-10): {len(tc)} rows, max |T1 error difference| {tc.abs_diff_err.max():.1e}.")
A_(f"- 06b, no defense at 1,000 shadows vs notebook 05: columns {', '.join(cb.columns)}; max values: " + ", ".join(f"{c} {cb[c].abs().max():.1e}" for c in cb.columns if cb[c].dtype.kind in 'fi') + ".")
A_("- Victims per K (non-IID): CIC 300/299/296, Edge 300/300/300, UNSW 300/299/300 for K = 5/10/20 (clients with too few rows are skipped by the client pipeline).\n")
A_("## 1. Number of clients K (notebook 06a)\n")
A_("Design reminder: 500 shadows per K built at the same K (K = 5 uses notebook 05's first 500 shadows and its 300 non-IID victims), all 28 defenses, adaptive attacker. "
   "Because K = 5 here uses 500 shadows, its numbers are lower than the Step 5 headline numbers (1,000 shadows); quote Step 5 for K = 5 in the main text and use this table only for the K trend.\n")
for ds in ["cic","edge","unsw"]:
    A_(f"**{DSN[ds]}** (T1 % with p in brackets)\n"); A_(mdt(T1[ds]))
A_("Findings:\n")
A_(f"- Leakage falls as K grows but stays strong and significant: no defense T1 {pct(g('cic','K5','none','T1_rel_red'))} -> {pct(g('cic','K20','none','T1_rel_red'))}% (CIC), {pct(g('edge','K5','none','T1_rel_red'))} -> {pct(g('edge','K20','none','T1_rel_red'))}% (Edge), {pct(g('unsw','K5','none','T1_rel_red'))} -> {pct(g('unsw','K20','none','T1_rel_red'))}% (UNSW), all p < 1e-30.")
A_("- The defense ranking of Step 5 holds at every K: secure aggregation and upload-level DP with eps 1 or 10 are the only settings without a significant positive T1 leak at K = 5 and 10 on all three datasets (25 of 28 defenses leak significantly at every K on every dataset). "
   f"One exception: UNSW at K = 20, secure aggregation shows a small significant T1 gain ({pct(g('unsw','K20','secagg','T1_rel_red'))}%, p = {fp(g('unsw','K20','secagg','T1_p'))}; T2 0/9), while dp_rec_q90_eps0.1 is not significant there. This is a federation-level signal (every client of a federation uploads the same aggregate), as already seen for alpha 100 in Step 5.")
A_("- Primary T2 counts do not fall with K (CIC 5, 6, 6 of 6; Edge 4, 6, 5 of 6; UNSW 6, 9, 8 of 9). The per-target table (`tab_k_t2_primary_targets_none.csv`) shows why: at K = 5 several targets have very few negatives (CIC Spoofing alpha 1.0: 2 negatives of 100), at larger K clients are smaller, so '>= 20 records' is better balanced and the test has more power. AUC itself does not rise systematically with K. Do not claim that presence leakage grows with K.")
A_(f"- Fidelity of DP defenses rises with K because the server averages more independent noise draws: record-level DP eps 0.1 (q50) fid {g('cic','K5','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} -> {g('cic','K20','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} (CIC), {g('edge','K5','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} -> {g('edge','K20','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} (Edge), {g('unsw','K5','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} -> {g('unsw','K20','dp_rec_q50_eps0.1','fid_clean_spearman'):.2f} (UNSW); upload-level DP eps 100 {g('cic','K5','dp_up_eps100','fid_clean_spearman'):.2f} -> {g('cic','K20','dp_up_eps100','fid_clean_spearman'):.2f}, {g('edge','K5','dp_up_eps100','fid_clean_spearman'):.2f} -> {g('edge','K20','dp_up_eps100','fid_clean_spearman'):.2f}, {g('unsw','K5','dp_up_eps100','fid_clean_spearman'):.2f} -> {g('unsw','K20','dp_up_eps100','fid_clean_spearman'):.2f}. Even at K = 20 no DP setting reaches both fid >= 0.9 and a non-significant T1.")
A_("- Upload-level DP eps 1 at K = 10 and 20 makes the attacker significantly worse than the prior (negative T1, p < 0.05 on all three datasets): the meta-model fits noise. This is not leakage; report T1 as 'no gain'.\n")
open(OUT + "/_part1.md", "w").write("\n".join(L)); print(len(L))

# %% Write part 2 of the Step 6 analysis report
L[-2] = L[-2].replace("because the server averages more independent noise draws", "because the server averages more uploads, so independent noise and rounding errors partly cancel (top-k and 1-bit quantisation fidelity rises with K too)")
# per-target T2 table (compact)
pt2 = pp.copy(); pt2["cell"] = pt2.apply(lambda r: f"{r.auc:.2f} ({int(r.n_neg)} neg){' *' if r.sig else ''}", axis=1)
pt2w = pt2.pivot_table(index=["dataset","cls_name","group"], columns="K", values="cell", aggfunc="first").reset_index()
pt2w.columns = ["dataset","target class","alpha group","K5","K10","K20"]
A_("Primary T2 targets, no defense: AUC (negatives among 100 victims; * = Holm p < 0.05)\n"); A_(mdt(pt2w))
A_("### 1.1 Transfer: shadows built at K = 5, victims at K = 10 or 20 (no defense)\n")
trd = trn.copy()
trd["T1 %"] = trd.apply(lambda r: f"{pct(r.T1_rel_red)} ({fp(r.T1_p)})", axis=1); trd["T2"] = trd.T2_holm_sig.astype(int).astype(str) + "/" + trd.T2_targets.astype(int).astype(str)
trd["T3 MAPE of n"] = trd.T3_mape.map(lambda v: f"{v:.2f}")
A_(mdt(trd[["dataset","victim_K","shadow_K","T1 %","T2","T3 MAPE of n"]]))
A_(f"- Class mix transfers: an attacker who wrongly assumes K = 5 keeps most of the T1 leak on Edge and UNSW (Edge K20 {pct(g('edge','K20_shadowsK5','none','T1_rel_red'))}% vs {pct(g('edge','K20','none','T1_rel_red'))}% matched; UNSW K20 {pct(g('unsw','K20_shadowsK5','none','T1_rel_red'))}% vs {pct(g('unsw','K20','none','T1_rel_red'))}%) but loses more than half on CIC at K = 20 ({pct(g('cic','K20_shadowsK5','none','T1_rel_red'))}% vs {pct(g('cic','K20','none','T1_rel_red'))}%). Presence (T2) stays 4-9 significant targets.")
A_(f"- Client size does not transfer: median absolute % error of n rises from {g('cic','K20','none','T3_mape'):.2f} to {g('cic','K20_shadowsK5','none','T3_mape'):.2f} (CIC), {g('edge','K20','none','T3_mape'):.2f} to {g('edge','K20_shadowsK5','none','T3_mape'):.2f} (Edge), {g('unsw','K20','none','T3_mape'):.2f} to {g('unsw','K20_shadowsK5','none','T3_mape'):.2f} (UNSW) at K = 20. T3 'relative reduction' stays positive only because the prior is mismatched too; use MAPE for this row.\n")
A_("## 2. Detection utility of the federated detector vs K (notebook 06a)\n")
A_("n_k-weighted ensemble of the local LightGBM models on the whole test pool; mean over federations (K = 5: 5 federations of partition 2; K = 10: 10; K = 20: 5). Centralized = one LightGBM on the whole client pool. Defenses act only on the phi uploads, so these numbers are the same under every defense in this pipeline.\n")
ut = u.copy()
ut["acc"] = ut.apply(lambda r: f"{r.acc:.4f} ± {r.acc_sd:.4f}", axis=1); ut["macro-F1"] = ut.apply(lambda r: f"{r.f1_macro:.4f} ± {r.f1_macro_sd:.4f}", axis=1)
ut["macro AUC"] = ut.auc_macro.map(lambda v: f"{v:.4f}"); ut["gap acc"] = ut.gap_acc.map(lambda v: f"{v:+.4f}"); ut["gap F1"] = ut.gap_f1_macro.map(lambda v: f"{v:+.4f}")
A_(mdt(ut[["dataset","K","alpha","federations","acc","macro-F1","macro AUC","gap acc","gap F1"]]))
A_("Centralized reference (acc / macro-F1 / macro AUC): " + "; ".join(f"{DSN[d]} {cen[d]['acc']:.4f} / {cen[d]['f1_macro']:.4f} / {cen[d]['auc_macro']:.4f}" for d in ["cic","edge","unsw"]) + ".\n")
A_("- At alpha 0.5 and 1.0, K barely changes accuracy (all within 0.01 of each other per dataset) and macro-F1 moves by at most 0.05. At alpha 0.1 accuracy drops by 0.08 to 0.18 below centralized with large spread across federations (sd 0.015 to 0.12).")
A_("- Federated macro-F1 is below centralized for CIC and UNSW at every setting; for Edge at alpha 0.5 and 1.0 it is slightly above (gap +0.016 to +0.022), and UNSW accuracy at alpha 0.5/1.0 is 0.004 to 0.016 above centralized while its macro-F1 is lower. Report both metrics; do not claim federated beats centralized.\n")
A_("## 3. Top-k size sweep at K = 5, 1,000 shadows (notebook 06a)\n")
tkd = tk2.copy(); tkd["T1 %"] = tkd.apply(lambda r: f"{pct(r.T1_rel_red)} ({fp(r.T1_p)})", axis=1); tkd["T2"] = tkd.T2_holm_sig.astype(int).astype(str) + "/" + tkd.T2_targets.astype(int).astype(str)
tkd["fid"] = tkd.fid_clean_spearman.map(lambda v: f"{v:.2f}"); tkd["k"] = tkd.k.map(lambda v: "-" if pd.isna(v) else str(int(v)))
A_(mdt(tkd[["dataset","kind","k","T1 %","T2","fid"]]))
A_(f"- Indices with values: leakage climbs with k toward no defense (CIC k = 20: {pct(g('cic','K5_topk','topk_val_k20','T1_rel_red'))}% vs {pct(g('cic','K5_topk','none','T1_rel_red'))}%; Edge {pct(g('edge','K5_topk','topk_val_k20','T1_rel_red'))}% vs {pct(g('edge','K5_topk','none','T1_rel_red'))}%).")
A_(f"- Indices only: leakage peaks at k = 3 to 5 and then falls, while fidelity keeps rising; k = 20 gives fid {g('cic','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} / {g('edge','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} / {g('unsw','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} with T1 {pct(g('cic','K5_topk','topk_idx_k20','T1_rel_red'))} / {pct(g('edge','K5_topk','topk_idx_k20','T1_rel_red'))} / {pct(g('unsw','K5_topk','topk_idx_k20','T1_rel_red'))}% (CIC / Edge / UNSW). This is the best fidelity-privacy trade-off among the non-cryptographic defenses we tested, but every k still leaks significantly in T1 (all p <= 0.012) and some T2 targets stay significant (k = 20: 1/6, 4/6, 2/9). It is a mitigation, not a defense.")
A_("- k = 1 (one index per client) still leaks: T1 2.1% (CIC), 3.1% (Edge), 14.4% (UNSW).\n")
open(OUT + "/_part2.md", "w").write("\n".join(L[22:])); print(len(L))
print(tk2[tk2.kind=="idx"].T1_p.max())

# %% Compare top-20 indices with Step 5 defenses at similar fidelity
n5a = nb05[nb05.attacker=="adaptive"][["dataset","defense","T1_rel_red","T1_p","T2_holm_sig","fid_clean_spearman"]]
extra = tk[tk.defense.isin(["topk_idx_k1","topk_idx_k3","topk_idx_k20","topk_val_k1","topk_val_k3","topk_val_k20"])][["dataset","defense","T1_rel_red","T1_p","T2_holm_sig","fid_clean_spearman"]]
allK5 = pd.concat([n5a, extra])
for ds in ["cic","edge","unsw"]:
    x = allK5[(allK5.dataset==ds)&(allK5.fid_clean_spearman>=0.85)&(allK5.defense!="none")].sort_values("T1_rel_red")
    print(ds); print(x.round(4).head(8).to_string())

# %% Write part 3 of the Step 6 analysis report
i_ut = [i for i, s in enumerate(L) if s.startswith("- At alpha 0.5 and 1.0, K barely")][0]
L[i_ut] = "- At alpha 0.5 and 1.0, K barely changes accuracy (within 0.006 of each other per dataset and alpha) and macro-F1 moves by at most 0.054 (UNSW alpha 0.5). At alpha 0.1 accuracy is 0.045 to 0.185 below centralized with large spread across federations (sd 0.015 to 0.123)."
i_tk = [i for i, s in enumerate(L) if s.startswith("- Indices only: leakage peaks")][0]
L[i_tk] = (f"- Indices only: leakage is highest at k = 3 or 5 and lower at k = 20, while fidelity keeps rising; k = 20 gives fid {g('cic','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} / {g('edge','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} / {g('unsw','K5_topk','topk_idx_k20','fid_clean_spearman'):.2f} with T1 {pct(g('cic','K5_topk','topk_idx_k20','T1_rel_red'))} / {pct(g('edge','K5_topk','topk_idx_k20','T1_rel_red'))} / {pct(g('unsw','K5_topk','topk_idx_k20','T1_rel_red'))}% (CIC / Edge / UNSW). "
           "Among all non-cryptographic settings of Steps 5 and 6 with fidelity >= 0.85, top-20 indices has the lowest T1 on every dataset (next lowest: CIC quant_b4 26.4%, Edge top-10 indices 13.7%, UNSW dp_rec_q90_eps1 26.3%). "
           "But every k still leaks significantly in T1 (all p <= 0.012) and some T2 targets stay significant (k = 20: 1/6, 4/6, 2/9). It is a mitigation, not a defense.")
A_("## 4. Shadow budget up to 2,000 (notebook 06b, no defense)\n")
bd = bud2.copy(); bd["T1 %"] = bd.apply(lambda r: f"{pct(r.T1_rel_red)}", axis=1); bd["T2"] = bd.T2_holm_sig.astype(int).astype(str) + "/" + bd.T2_targets.astype(int).astype(str)
bdw = bd.pivot(index="shadows", columns="dataset", values=["T1 %","T2"]); bdw.columns = [f"{a} {DSN[b]}" for a, b in bdw.columns]
A_(mdt(bdw.reset_index()))
pb = pt[(pt.comparison=="budget")&(pt.defense=="none")&(pt.group=="noniid")].set_index("dataset")
A_("Paired test, 2,000 vs 1,000 shadows on the same 300 victims (class-mix error): " + "; ".join(f"{DSN[d]} error cut {pct(pb.loc[d,'rel_reduction'])}% (p = {fp(pb.loc[d,'wilcoxon_p'])})" for d in ["cic","edge","unsw"]) + ".\n")
A_("- CIC and UNSW still gain from more shadows (curve not flat at 2,000), Edge is flat from 1,000. So the Step 4/5 numbers (1,000 shadows) are a lower bound on what a stronger attacker gets for CIC and UNSW. Mean primary T2 AUC also rises (CIC 0.862 -> 0.879, Edge 0.797 -> 0.839), Holm counts stay 6/6, 6/6, 8/9.\n")
A_("## 5. Defenses at 2,000 shadows vs notebook 05 at 1,000 (notebook 06b)\n")
ddd = dd.copy()
ddd["T1 % @1000"] = ddd.apply(lambda r: f"{pct(r.T1_rel_red_1000)} ({fp(r.T1_p_1000)})", axis=1); ddd["T1 % @2000"] = ddd.apply(lambda r: f"{pct(r.T1_rel_red_2000)} ({fp(r.T1_p_2000)})", axis=1)
ddd["paired cut %"] = ddd.apply(lambda r: f"{pct(r.paired_err_cut_2000_vs_1000)} ({fp(r.paired_p)})", axis=1)
ddd["T2 1000 -> 2000"] = ddd.apply(lambda r: f"{int(r.T2_holm_sig_1000)} -> {int(r.T2_holm_sig_2000)} of {int(r.T2_targets)}", axis=1); ddd["fid"] = ddd.fid_2000.map(lambda v: f"{v:.2f}")
A_(mdt(ddd[["dataset","defense","T1 % @1000","T1 % @2000","paired cut %","T2 1000 -> 2000","fid"]]))
A_("- Doubling the attacker's shadows does not break any defense that held in Step 5: secure aggregation stays non-significant in T1 on all datasets (CIC -1.6%, Edge 0.4%, UNSW -2.6%) with 0 T2 targets; upload-level DP eps 10 stays at or below 1.2% with 0 T2 targets.")
A_(f"- One new borderline result: CIC upload-level DP eps 10 now has a small significant T1 ({pct(dd[(dd.dataset=='cic')&(dd.defense=='dp_up_eps10')].T1_rel_red_2000.iloc[0])}%, p = {fp(dd[(dd.dataset=='cic')&(dd.defense=='dp_up_eps10')].T1_p_2000.iloc[0])}); its paired change vs 1,000 shadows is not significant (p = {fp(dd[(dd.dataset=='cic')&(dd.defense=='dp_up_eps10')].paired_p.iloc[0])}). Report it as 'about 1%' rather than 'zero'.")
A_("- Where the attacker gains, the gain is small: record-level DP eps 1 (+1.6, +1.2, +3.0% error cut; p 0.026, 0.008, 3e-6), Edge upload DP eps 100 (+1.3%, p 9e-5), UNSW 1-bit quantisation (+1.5%, p 0.022). Primary T2 counts change by at most 2 (CIC upload DP eps 100: 0 -> 2).\n")
A_("## 6. Auxiliary-data mismatch (notebook 06b, 500 shadows, no defense)\n")
A_("The attacker's auxiliary pool keeps only 50% or 25% of the rows of every class with fewer than 1,500 client-pool rows (CIC: BruteForce, Recon, Spoofing, Web; Edge: Fingerprinting, MITM; UNSW: Analysis, Backdoor, Shellcode, Worms; seed 9.5M). Compared with the first 500 full-pool shadows on the same victims.\n")
amd = am.copy(); amd["T1 %"] = amd.apply(lambda r: f"{pct(r.T1_rel_red)} ({fp(r.T1_p)})", axis=1); amd["T2"] = amd.T2_holm_sig.astype(int).astype(str) + "/" + amd.T2_targets.astype(int).astype(str)
amd["paired cut % vs full"] = amd.apply(lambda r: "-" if pd.isna(r.paired_err_cut_vs_full) else f"{pct(r.paired_err_cut_vs_full)} ({fp(r.paired_p)})", axis=1)
amd["mean T2 AUC"] = amd.T2_mean_auc.map(lambda v: f"{v:.3f}")
A_(mdt(amd[["dataset","setting","T1 %","paired cut % vs full","T2","mean T2 AUC"]]))
A_("- The attack survives a poorer auxiliary pool on all three datasets: T1 stays significant (p <= 4e-16) and 4 to 7 primary T2 targets stay Holm-significant.")
A_("- CIC is robust (50%: slightly better, +3.2% error cut, p 0.003; 25%: no change). UNSW loses a little at 25% (-2.4%, p 0.009). Edge loses most: T1 42.3% -> 37.2% (50%) -> 23.6% (25%).")
cde = cd[(cd.dataset=="edge")].set_index("cls_name")
A_(f"- Diagnostic (`tab_aux_mismatch_class_shift_diagnostic.csv`, means over all 350 victims): the Edge loss does not come from the two thinned classes but from common ones the mismatched attacker now confuses, mainly Ransomware (mean predicted share {cde.loc['Ransomware','pred_mm25']:.3f} at 25% vs {cde.loc['Ransomware','pred_full500']:.3f} with the full pool; prior {cde.loc['Ransomware','prior_full500']:.3f}). We did not test the cause further; describe it as 'shadow federations no longer cover the victims' explanation patterns'.\n")
open(OUT + "/_part3.md", "w").write("\n".join(L[39:])); print(len(L))

# %% Finish and save the Step 6 analysis report
i_dg = [i for i, s in enumerate(L) if s.startswith("- Diagnostic (")][0]
L[i_dg] = (f"- Diagnostic (`tab_aux_mismatch_class_shift_diagnostic.csv`, means over all 350 victims): at 25% the Edge predictions that change most are for common classes, mainly Ransomware (mean predicted share {cde.loc['Ransomware','pred_mm25']:.3f} vs {cde.loc['Ransomware','pred_full500']:.3f} with the full pool; prior {cde.loc['Ransomware','prior_full500']:.3f}; mean absolute change {cde.loc['Ransomware','mean_abs_change_mm25']:.3f}), "
           f"while the two thinned classes change little (Fingerprinting {cde.loc['Fingerprinting','mean_abs_change_mm25']:.3f}, MITM {cde.loc['MITM','mean_abs_change_mm25']:.3f}). We did not test the cause further; a safe wording is that shadow federations built from a poorer pool cover the victims' explanation patterns less well.\n")
A_("## 7. Figures (paper drafts)\n")
A_("![Leakage and fidelity vs K](figures/fig_k_ablation.png)\n")
A_("**Figure (K ablation).** Class-mix leakage (a) and fidelity of the server's global explanation (b) for five defenses as the number of clients per federation grows from 5 to 20. Each point pools 300 non-IID victim clients (alpha 0.1, 0.5, 1.0) attacked with 500 shadow clients built at the same K; adaptive attacker. Leakage without defense falls with K but stays above 21% on every dataset; secure aggregation stays at or below 1.4%. Fidelity of every perturbation defense rises with K. All 28 defenses: `tab_k_ablation_all_defenses.csv`.\n")
A_("![Shadow budget and auxiliary mismatch](figures/fig_shadow_budget_mismatch.png)\n")
A_("**Figure (attacker knowledge).** (a) Class-mix leakage and (c) mean AUC of the pre-registered presence targets as the attacker's shadow budget grows from 125 to 2,000 clients (no defense, same 300 non-IID victims). (b) Class-mix leakage at 500 shadows when the attacker's auxiliary pool keeps only 50% or 25% of the rows of rare classes. CICIoT2023 and UNSW-NB15 still gain at 2,000 shadows; Edge-IIoTset is flat after 1,000 but is the most sensitive to a poor auxiliary pool.\n")
A_("![Top-k size trade-off](figures/fig_topk_tradeoff.png)\n")
A_("**Figure (top-k sizes).** Privacy-fidelity trade-off of top-k sharing for k = 1, 3, 5, 10, 20 at K = 5 with 1,000 shadows. Sharing indices with values approaches no defense as k grows; sharing indices only keeps leakage between 2% and 17% at every k while fidelity reaches 0.88 to 0.94 at k = 20. Leakage is significant for every k.\n")
A_("## 8. How to use these results in the paper\n")
A_("- Main text numbers stay where they were: attack (channel E) from Step 4, defense comparison at K = 5 from Step 5. Step 6 supports robustness claims: (i) leakage persists for K up to 20, (ii) the defense ranking holds for K up to 20 and with 2,000 shadows, (iii) DP fidelity improves with K but no DP setting gives fidelity >= 0.9 without significant leakage, (iv) leakage is a lower bound for CIC and UNSW (budget curve still rising), (v) the attack survives a poorer auxiliary pool, (vi) detection utility of the plain federation.")
A_("- Top-20 indices is worth one paragraph in the discussion as a practical mitigation (best fidelity-leakage point among non-cryptographic options) with the caveat that it still leaks.")
A_("- Wording rules: say 'presence targets stay significant at larger K' (not 'leak more'); say 'about 1%' for CIC upload DP eps 10 at 2,000 shadows; for upload DP eps 1 say 'no gain over the prior'.")
A_("- Limitations to state (not run, results frozen): no published attack baseline re-implemented (closest is our Ms channel); per-class phi not tested; CIC without the iat feature not tested; DP-trained local models not tested; auxiliary data from a different dataset not tested; K only up to 20; LightGBM only; DP guarantees hold with the model fixed (as in Step 5).\n")
A_("## 9. Files\n")
files = sorted(os.listdir(OUT + "/tables")); A_("Tables (`tables/`): " + ", ".join(f"`{f}`" for f in files) + ".")
A_("Figures (`figures/`): `fig_k_ablation.png`, `fig_shadow_budget_mismatch.png`, `fig_topk_tradeoff.png`. Analysis code: `nb06_analysis_code.ipynb`.\n")
md = "\n".join(L)
open(OUT + "/NB06_real_run_analysis.md", "w").write(md)
for f in ["_part1.md","_part2.md","_part3.md"]: os.remove(OUT + "/" + f)
print(len(md), md.count("\n"))

# %% Adjust two phrases in the analysis report
md = md.replace("the meta-model fits noise. This is not leakage", "most likely the meta-model fits noise. This is not leakage").replace("AUC (negatives among 100 victims;", "AUC (negatives among about 100 victims per alpha group;")
open(OUT + "/NB06_real_run_analysis.md", "w").write(md); print("ok", md.count("most likely"))
