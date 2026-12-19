# Step 5: 28 defenses, adaptive and non-adaptive attacker, fidelity (notebook 05).
#
# This is the analysis code that produced the files in results/nb05_analysis/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step5_nb05.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb05_analysis/   Unpacked zips: analysis/_work/.cache/
# Needs step4_nb04.py to have run first (comparison with Step 4).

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

# %% List and unpack the Step 5 Kaggle report zip
import zipfile, os, pathlib
zp = os.path.join(ZIPS, "step5_nb05_report.zip")
z = zipfile.ZipFile(zp)
infos = z.infolist()
print("entries", len(infos), "unpacked MB", round(sum(i.file_size for i in infos) / 1e6, 1))
bad = [i.filename for i in infos if i.filename.startswith("/") or ".." in pathlib.PurePosixPath(i.filename).parts]
print("unsafe paths", bad)
dest = os.path.join(WORK, ".cache", "nb05_report_real")
os.makedirs(dest, exist_ok=True)
for i in infos:
    if i.filename in bad or i.is_dir(): continue
    if (i.external_attr >> 16) & 0o170000 == 0o120000: print("skip link", i.filename); continue
    z.extract(i, dest)
names = sorted(os.listdir(dest))
print(len(names)); print([n for n in names if not n.endswith(".npz")]); print(sum(n.endswith(".npz") for n in names), "npz")

# %% Load Step 5 report tables and check completeness
import os, json, glob, numpy as np, pandas as pd
D = os.path.join(WORK, ".cache", "nb05_report_real")
rep = open(f"{D}/nb05_report.md").read()
print(rep[:1500])
print(json.load(open(f"{D}/versions.json")))
T = pd.read_csv(f"{D}/timing.csv"); print(T.to_string())
C = pd.read_csv(f"{D}/check_vs_nb04.csv"); print(C.groupby("dataset").agg(files=("file","size"), clients=("clients","sum"), same_n=("same_n","all"), maxdiff=("max_abs_phi_diff","max")))
R1 = pd.read_csv(f"{D}/def_t1_proportions.csv"); R2 = pd.read_csv(f"{D}/def_t2_presence.csv"); R3 = pd.read_csv(f"{D}/def_t3_size.csv")
SEL = pd.read_csv(f"{D}/def_cv_model_selection.csv"); FID = pd.read_csv(f"{D}/def_fidelity_per_federation.csv"); SUM = pd.read_csv(f"{D}/def_summary_noniid.csv")
for n, d in (("R1", R1), ("R2", R2), ("R3", R3), ("SEL", SEL), ("FID", FID), ("SUM", SUM)): print(n, d.shape)
print(R1.groupby(["dataset","attacker"]).defense.nunique())
print(R1.n_victims.groupby([R1.dataset, R1.group]).first().unstack())
for ds in ("cic","edge","unsw"):
    print(ds, sum(len(np.load(f)["n"]) for f in glob.glob(f"{D}/{ds}_victim_*.npz")), "victims", sum(len(np.load(f)["n"]) for f in glob.glob(f"{D}/{ds}_shadow_b*.npz")), "shadows")

# %% Print adaptive-attacker defense summary per dataset
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
DEFS = list(SUM[SUM.dataset=="cic"][SUM.attacker=="adaptive"].defense)
print(DEFS)
show = ["T1_rel_red","T1_p","T2_mean_auc","T2_holm_sig","T2_targets","T2_tpr_1fpr","T3_rel_red","fid_clean_spearman","fid_cen_spearman","fid_cen_jaccard10"]
for ds in ("cic","edge","unsw"):
    s = SUM[(SUM.dataset==ds)&(SUM.attacker=="adaptive")].set_index("defense")[show]
    print("=====", ds); print(s.round(3).to_string())

# %% Print CIC and Edge adaptive summaries compactly
import warnings; warnings.filterwarnings("ignore")
cols = ["T1_rel_red","T1_p","T2_mean_auc","T2_holm_sig","T2_tpr_1fpr","T3_rel_red","fid_clean_spearman","fid_cen_spearman"]
for ds in ("cic","edge"):
    s = SUM[(SUM.dataset==ds)&(SUM.attacker=="adaptive")].set_index("defense")[cols]
    print("=====", ds); print(s.round(3).to_string(header=[c.replace("fid_","f_").replace("spearman","sp") for c in cols]))

# %% Compare Step 5 undefended row with Step 4 channel E
D4 = os.path.join(WORK, ".cache", "nb04_report_real")
print(os.path.exists(D4), len(os.listdir(D4)) if os.path.exists(D4) else 0)
if not os.path.exists(f"{D4}/t1_proportions.csv"):
    import zipfile
    zipfile.ZipFile(os.path.join(ZIPS, "step4_nb04_report.zip")).extractall(D4)
A1 = pd.read_csv(f"{D4}/t1_proportions.csv"); A2 = pd.read_csv(f"{D4}/t2_presence.csv"); A3 = pd.read_csv(f"{D4}/t3_size.csv")
print(A1.columns.tolist()); print(A1.setting.unique(), A1.channel.unique() if "channel" in A1 else "")
e4 = A1[(A1.setting=="main")&(A1.channel=="E")][["dataset","group","rel_reduction","err"]]
n5 = R1[(R1.defense=="none")&(R1.attacker=="adaptive")][["dataset","group","rel_reduction","err"]]
m = e4.merge(n5, on=["dataset","group"], suffixes=("_nb04E","_nb05none"))
m["diff_pts"] = 100*(m.rel_reduction_nb05none - m.rel_reduction_nb04E)
print(m.round(4).to_string())
p4 = A2[(A2.setting=="main")&(A2.channel=="E")&A2.primary][["dataset","group","cls_name","auc","p_holm_primary"]]
p5 = R2[(R2.defense=="none")&(R2.attacker=="adaptive")&R2.primary][["dataset","group","cls_name","auc","p_holm_primary"]]
mm = p4.merge(p5, on=["dataset","group","cls_name"], suffixes=("_4","_5"))
mm["dauc"] = mm.auc_5 - mm.auc_4
print(mm.round(4).to_string()); print("primary sig nb04 E:", int((mm.p_holm_primary_4<0.05).sum()), "nb05 none:", int((mm.p_holm_primary_5<0.05).sum()), "max |dAUC|", mm.dauc.abs().max())

# %% Count clients whose phi differs from Step 4
rows = []
for f in sorted(glob.glob(f"{D}/*_victim_*.npz") + glob.glob(f"{D}/*_shadow_b*.npz")):
    g = os.path.join(D4, os.path.basename(f))
    if not os.path.exists(g): continue
    a, b = np.load(f), np.load(g)
    d = np.abs(a["phi_own"] - b["phi_own"]).max(1); rel = d / np.maximum(b["phi_own"].sum(1), 1e-12)
    bi = (a["best_iter"] != b["best_iter"]) if "best_iter" in b.files else np.zeros(len(d), bool)
    for i in range(len(d)):
        rows.append(dict(dataset=os.path.basename(f).split("_")[0], role="victim" if "_victim_" in f else "shadow", maxdiff=d[i], rel=rel[i], best_iter_diff=bool(bi[i])))
P = pd.DataFrame(rows)
print(P.groupby("dataset").agg(clients=("maxdiff","size"), phi_differs=("maxdiff", lambda x: int((x > 0).sum())), phi_diff_gt_1e6=("maxdiff", lambda x: int((x > 1e-6).sum())),
                               max_rel=("rel","max"), best_iter_differs=("best_iter_diff","sum")))
print(P[P.maxdiff > 1e-6].groupby(["dataset","role"]).size())

# %% Inspect files where phi differs from Step 4
print(C[C.max_abs_phi_diff > 0].to_string())
for fn in C[(C.max_abs_phi_diff > 1e-6)].file:
    a, b = np.load(f"{D}/{fn}"), np.load(f"{D4}/{fn}")
    print(fn, len(a["n"]), len(b["n"]), np.abs(a["phi_own"] - b["phi_own"]).max())

# %% Summarise each defense over the 9 non-IID settings and 21 primary targets
NONIID = ["alpha0.1","alpha0.5","alpha1.0"]
def per_def(att):
    r1 = R1[(R1.attacker==att)&R1.group.isin(NONIID)]; r3 = R3[(R3.attacker==att)&R3.group.isin(NONIID)]
    r2 = R2[(R2.attacker==att)&R2.primary]
    out = []
    for d in DEFS:
        a, c, b = r1[r1.defense==d], r3[r3.defense==d], r2[r2.defense==d]
        if not len(a): continue
        out.append(dict(defense=d,
            T1_sig=int(((a.rel_reduction>0)&(a.wilcoxon_p<0.05)).sum()), T1_min=a.rel_reduction.min(), T1_max=a.rel_reduction.max(),
            T2_holm=int((b.p_holm_primary<0.05).sum()), T2_auc_min=b.auc.min(), T2_auc_max=b.auc.max(),
            T3_sig=int(((c.rel_reduction>0)&(c.wilcoxon_p<0.05)).sum()), T3_min=c.rel_reduction.min(), T3_max=c.rel_reduction.max()))
    return pd.DataFrame(out).set_index("defense")
fn = FID[FID.alpha<100].groupby("defense").agg(f_clean=("clean_spearman","mean"), f_cen=("cen_spearman","mean"), j10_cen=("cen_jaccard10","mean"), top1_cen=("cen_top1_match","mean"))
fn_ds = FID[FID.alpha<100].groupby(["defense","dataset"]).clean_spearman.mean().unstack()
AD = per_def("adaptive").join(fn).join(fn_ds.rename(columns=lambda c: "fclean_"+c))
NA = per_def("non-adaptive")
print(AD.round(3).to_string())
print(NA.round(3).to_string())
print("primary T2 rows per defense:", R2[(R2.attacker=='adaptive')&R2.primary].groupby('defense').size().unique(), "with p:", R2[(R2.attacker=='adaptive')&R2.primary&R2.auc_p.notna()].groupby('defense').size().unique())

# %% Check secagg, strongest DP rows, clipping effect and alpha 100 control
a = R1[(R1.attacker=="adaptive")&R1.group.isin(NONIID)]
print(a[a.defense=="secagg"][["dataset","group","rel_reduction","wilcoxon_p","diff_ci_lo","diff_ci_hi"]].round(4).to_string())
print(a[a.defense.isin(["dp_rec_q50_eps0.1","dp_rec_q90_eps0.1","dp_up_eps10"])][["dataset","group","defense","rel_reduction","wilcoxon_p"]].round(4).to_string())
# clip-only vs none, per setting
w = a.pivot_table(index=["dataset","group"], columns="defense", values="rel_reduction")
print((w["dp_rec_q50_epsinf"] - w["none"]).round(3).to_string())
# alpha 100 control: absolute errors
c = R1[(R1.attacker=="adaptive")&(R1.group=="alpha100.0")&R1.defense.isin(["none","secagg","dp_up_eps1","dp_rec_q50_eps0.1"])]
print(c[["dataset","defense","err","err_base","rel_reduction","wilcoxon_p"]].round(4).to_string())

# %% Tabulate DP leakage counts for adaptive and non-adaptive attackers
NA2 = NA.copy()
series = []
for fam, names in (("dp_rec_q50", [f"dp_rec_q50_eps{e}" for e in ("0.1","0.3","1","3","10")]), ("dp_rec_q90", [f"dp_rec_q90_eps{e}" for e in ("0.1","0.3","1","3","10")]),
                   ("dp_up", [f"dp_up_eps{e}" for e in ("1","10","100","1000")])):
    for n in names:
        eps = float(n.split("eps")[1])
        series.append(dict(family=fam, eps=eps, T1_ad=AD.loc[n,"T1_sig"], T1_na=NA.loc[n,"T1_sig"], T2_ad=AD.loc[n,"T2_holm"], T2_na=NA.loc[n,"T2_holm"],
                           T3_ad=AD.loc[n,"T3_sig"], T3_na=NA.loc[n,"T3_sig"], fid=AD.loc[n,"f_clean"]))
SER = pd.DataFrame(series); print(SER.to_string())
# union of attackers per DP setting (either attacker significant)
def union_counts(n):
    a1 = R1[(R1.defense==n)&R1.group.isin(NONIID)].assign(sig=lambda d: (d.rel_reduction>0)&(d.wilcoxon_p<0.05)).groupby(["dataset","group"]).sig.any().sum()
    a2 = R2[(R2.defense==n)&R2.primary].assign(sig=lambda d: d.p_holm_primary<0.05).groupby(["dataset","group","cls"]).sig.any().sum()
    return int(a1), int(a2)
print({n: union_counts(n) for n in SER.apply(lambda r: f"{r.family}_eps{r.eps:g}", axis=1)})

# %% Print the trade-off figure data per dataset
F1 = SUM[SUM.attacker=="adaptive"][["dataset","defense","T1_rel_red","fid_clean_spearman"]].copy()
F1["T1_pct"] = 100 * F1.T1_rel_red
print(F1.pivot(index="defense", columns="dataset", values="T1_pct").loc[DEFS].round(1).to_string())
print(F1.pivot(index="defense", columns="dataset", values="fid_clean_spearman").loc[DEFS].round(3).to_string())

# %% Draw privacy vs fidelity trade-off figure for all defenses
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
apply_figure_style(sizes=(9, 8, 7))
os.makedirs("nb05_analysis/figures", exist_ok=True)
DSN = {"cic": "CICIoT2023", "edge": "Edge-IIoTset", "unsw": "UNSW-NB15"}
C_REC, C_UP, C_SEC, C_GREY = "#E69F00", "#0072B2", "#009E73", "#6B6B6B"
fam = {
    "rec50": ([f"dp_rec_q50_eps{e}" for e in ("0.1", "0.3", "1", "3", "10", "inf")], dict(color=C_REC, ls="-", marker="o", mfc=C_REC)),
    "rec90": ([f"dp_rec_q90_eps{e}" for e in ("0.1", "0.3", "1", "3", "10", "inf")], dict(color=C_REC, ls="--", marker="o", mfc="white")),
    "up":    ([f"dp_up_eps{e}" for e in ("1", "10", "100", "1000")], dict(color=C_UP, ls="-", marker="s", mfc=C_UP)),
}
fmt = ["shape", "rank", "quant_b8", "quant_b4", "quant_b2", "quant_b1"]
topk = ["topk_idx_k5", "topk_idx_k10", "topk_val_k5", "topk_val_k10"]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, ds in zip(axes, ("cic", "edge", "unsw")):
    d = F1[F1.dataset == ds].set_index("defense")
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    for k, (names, st) in fam.items():
        ax.plot(d.loc[names, "fid_clean_spearman"], d.loc[names, "T1_pct"], lw=1.2, ms=4, mec=st["color"], **st, zorder=3)
    ax.scatter(d.loc[fmt, "fid_clean_spearman"], d.loc[fmt, "T1_pct"], s=18, c=C_GREY, marker="o", zorder=4)
    ax.scatter(d.loc[topk, "fid_clean_spearman"], d.loc[topk, "T1_pct"], s=22, facecolors="white", edgecolors=C_GREY, marker="^", lw=1, zorder=4)
    ax.scatter([d.loc["none", "fid_clean_spearman"]], [d.loc["none", "T1_pct"]], s=60, c="black", marker="*", zorder=5)
    ax.scatter([d.loc["secagg", "fid_clean_spearman"]], [d.loc["secagg", "T1_pct"]], s=40, c=C_SEC, marker="D", edgecolors="black", lw=0.6, zorder=5)
    ax.set_title(DSN[ds]); ax.set_xlim(-0.04, 1.06); ax.set_ylim(-6, 50)
    ax.set_xlabel("Fidelity (Spearman ρ)")
axes[0].set_ylabel("Class-mix error reduction (%)")
axes[0].annotate("secure aggregation", xy=(1.0, F1[(F1.dataset == "cic") & (F1.defense == "secagg")].T1_pct.iloc[0]), xytext=(0.52, 4.5),
                 fontsize=7, color="#00704F", arrowprops=dict(arrowstyle="-", color="#00704F", lw=0.6))
goodness_arrow(axes[0], "lower = more private", loc="upper left")
h = [Line2D([], [], marker="*", color="black", ls="", ms=8, label="no defense"),
     Line2D([], [], marker="D", color=C_SEC, mec="black", ls="", ms=5, label="secure aggregation"),
     Line2D([], [], marker="o", color=C_GREY, ls="", ms=4, label="scale, rank, quantisation"),
     Line2D([], [], marker="^", mfc="white", mec=C_GREY, ls="", ms=5, label="top-k release"),
     Line2D([], [], color=C_REC, marker="o", ms=4, label="record-level DP, C at q50"),
     Line2D([], [], color=C_REC, ls="--", marker="o", mfc="white", ms=4, label="record-level DP, C at q90"),
     Line2D([], [], color=C_UP, marker="s", ms=4, label="upload-level DP")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=8, handlelength=1.8, columnspacing=1.2)
# Shows: Privacy vs fidelity of 28 defenses: scatter, fidelity across, class-mix error reduction up, panels CICIoT2023, Edge-IIoTset, UNSW-NB15. Only secure aggregation is near 0% at fidelity 1 (-2.0, 0.2, -1.4%).
# Methods:
# 1. Notebook 05 Kaggle run: same 350 victims and 1,000 shadows per dataset as Step 4; each defense applied to every client's phi_k.
# 2. Adaptive attacker: meta-model chosen by 5-fold CV on the defended shadows, applied to the defended victims.
# 3. y: relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 non-IID victims (alpha 0.1, 0.5, 1.0).
# 4. x: Spearman rho between the federation's global explanation (plain mean of defended uploads) and the undefended one, mean over 60 non-IID federations.
# 5. DP lines run from the smallest epsilon (left) to the largest; record-level lines end at clipping without noise.
fig.savefig("nb05_analysis/figures/fig_defense_tradeoff.png")
check_figure(fig, "nb05_analysis/figures/fig_defense_tradeoff.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw trade-off figure with one shared x label
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, ds in zip(axes, ("cic", "edge", "unsw")):
    d = F1[F1.dataset == ds].set_index("defense")
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    for k, (names, st) in fam.items():
        ax.plot(d.loc[names, "fid_clean_spearman"], d.loc[names, "T1_pct"], lw=1.2, ms=4, mec=st["color"], **st, zorder=3)
    ax.scatter(d.loc[fmt, "fid_clean_spearman"], d.loc[fmt, "T1_pct"], s=18, c=C_GREY, marker="o", zorder=4)
    ax.scatter(d.loc[topk, "fid_clean_spearman"], d.loc[topk, "T1_pct"], s=22, facecolors="white", edgecolors=C_GREY, marker="^", lw=1, zorder=4)
    ax.scatter([d.loc["none", "fid_clean_spearman"]], [d.loc["none", "T1_pct"]], s=60, c="black", marker="*", zorder=5)
    ax.scatter([d.loc["secagg", "fid_clean_spearman"]], [d.loc["secagg", "T1_pct"]], s=40, c=C_SEC, marker="D", edgecolors="black", lw=0.6, zorder=5)
    ax.set_title(DSN[ds]); ax.set_xlim(-0.04, 1.06); ax.set_ylim(-6, 50)
axes[0].set_ylabel("Class-mix error reduction (%)")
fig.supxlabel("Fidelity of the server's global explanation (Spearman ρ with the undefended one)", fontsize=9, y=-0.02)
axes[0].annotate("secure aggregation", xy=(1.0, F1[(F1.dataset == "cic") & (F1.defense == "secagg")].T1_pct.iloc[0]), xytext=(0.38, 4.5),
                 fontsize=7, color="#00704F", arrowprops=dict(arrowstyle="-", color="#00704F", lw=0.6))
goodness_arrow(axes[0], "lower = more private", loc="upper left")
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=8, handlelength=1.8, columnspacing=1.2)
# Shows: Privacy vs fidelity of 28 defenses: scatter, fidelity across, class-mix error reduction up, panels CICIoT2023, Edge-IIoTset, UNSW-NB15. Only secure aggregation is near 0% at fidelity 1 (-2.0, 0.2, -1.4%).
# Changed: one shared x-axis label instead of three; secure-aggregation label moved left.
# Methods:
# 1. Notebook 05 Kaggle run: same 350 victims and 1,000 shadows per dataset as Step 4; each defense applied to every client's phi_k.
# 2. Adaptive attacker: meta-model chosen by 5-fold CV on the defended shadows, applied to the defended victims.
# 3. y: relative reduction of the class-mix MAE vs the shadow prior mean, pooled over the 300 non-IID victims (alpha 0.1, 0.5, 1.0).
# 4. x: Spearman rho between the federation's global explanation (plain mean of defended uploads) and the undefended one, mean over 60 non-IID federations.
# 5. DP lines run from the smallest epsilon (left) to the largest; record-level lines end at clipping without noise.
fig.savefig("nb05_analysis/figures/fig_defense_tradeoff.png")
check_figure(fig, "nb05_analysis/figures/fig_defense_tradeoff.png", final_width_in=7.2, min_pt=7)
plt.close(fig)
print(FID[FID.alpha<100].groupby("dataset").pid.nunique())

# %% Draw DP adaptive vs non-adaptive leakage figure
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.3))
spec = [("dp_rec_q50", C_REC, "o", "record-level DP (C at q50)"), ("dp_up", C_UP, "s", "upload-level DP")]
for ax, (col, n, ttl, lab) in zip(axes, (("T1", 9, "Class mix (T1)", "Settings with significant leakage\n(of 9: 3 datasets x 3 alpha)"),
                                         ("T2", 21, "Rare-class presence (T2, primary)", "Targets Holm-significant\n(of 21 pre-registered)"))):
    for f, c, mk, name in spec:
        s = SER[SER.family == f]
        ax.plot(s.eps, s[f"{col}_ad"], color=c, marker=mk, ms=4, lw=1.4, ls="-")
        ax.plot(s.eps, s[f"{col}_na"], color=c, marker=mk, ms=4, lw=1.2, ls="--", mfc="white")
    ax.set_xscale("log"); ax.set_xticks([0.1, 1, 10, 100, 1000]); ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_xlim(0.07, 1500); ax.set_ylim(-0.6, n + 0.8); ax.set_xlabel("Privacy budget ε (log scale)")
    ax.set_ylabel(lab); ax.set_title(ttl)
goodness_arrow(axes[0], "lower = more private", loc="upper left")
hh = [Line2D([], [], color=C_REC, marker="o", ms=4, label="record-level DP (C at q50)"), Line2D([], [], color=C_UP, marker="s", ms=4, label="upload-level DP"),
      Line2D([], [], color="black", ls="-", label="adaptive attacker"), Line2D([], [], color="black", ls="--", label="non-adaptive attacker")]
fig.legend(handles=hh, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=8, handlelength=2.2)
panel_letter(axes[0], "a"); panel_letter(axes[1], "b")
# Shows: DP leakage vs epsilon: line plot, epsilon across (log), leakage counts up, record-level vs upload-level DP, adaptive (solid) vs non-adaptive (dashed). Record-level DP leaks T1 in 9/9 settings at every epsilon for the adaptive attacker; non-adaptive finds 1/9 at 0.1.
# Methods:
# 1. Notebook 05 Kaggle run; DP noise is Laplace on the clipped record mean (record-level) or the clipped phi_k (upload-level).
# 2. Adaptive attacker: meta-models chosen by 5-fold CV on shadows with the same DP noise; non-adaptive: Step-4-style models trained on clean shadows.
# 3. a: settings (dataset x alpha 0.1/0.5/1.0, 100 victims each) where the class-mix error is lower than the prior mean with paired Wilcoxon p < 0.05, no correction.
# 4. b: the 21 pre-registered ">= 20 records" targets with Holm-adjusted Mann-Whitney p < 0.05 (Holm per dataset, defense and attacker).
fig.savefig("nb05_analysis/figures/fig_dp_adaptive_vs_nonadaptive.png")
check_figure(fig, "nb05_analysis/figures/fig_dp_adaptive_vs_nonadaptive.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Redraw DP figure with integer ticks and room for cue
from matplotlib.ticker import MaxNLocator
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.3))
for ax, (col, n, top, ttl, lab) in zip(axes, (("T1", 9, 11.2, "Class mix (T1)", "Settings with significant leakage\n(of 9: 3 datasets x 3 alpha)"),
                                              ("T2", 21, 25.5, "Rare-class presence (T2, primary)", "Targets Holm-significant\n(of 21 pre-registered)"))):
    for f, c, mk, name in spec:
        s = SER[SER.family == f]
        ax.plot(s.eps, s[f"{col}_ad"], color=c, marker=mk, ms=4, lw=1.4, ls="-")
        ax.plot(s.eps, s[f"{col}_na"], color=c, marker=mk, ms=4, lw=1.2, ls="--", mfc="white")
    ax.set_xscale("log"); ax.set_xticks([0.1, 1, 10, 100, 1000]); ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_xlim(0.07, 1500); ax.set_ylim(-0.8, top); ax.set_xlabel("Privacy budget ε (log scale)")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(lab); ax.set_title(ttl)
goodness_arrow(axes[0], "lower = more private", loc="upper left")
fig.legend(handles=hh, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.97), frameon=False, fontsize=8, handlelength=2.2)
panel_letter(axes[0], "a"); panel_letter(axes[1], "b")
# Shows: DP leakage vs epsilon: line plot, epsilon across (log), leakage counts up, record-level vs upload-level DP, adaptive (solid) vs non-adaptive (dashed). Record-level DP leaks T1 in 9/9 settings at every epsilon for the adaptive attacker; non-adaptive finds 1/9 at 0.1.
# Changed: integer y ticks; y range raised so the direction cue clears the data.
# Methods:
# 1. Notebook 05 Kaggle run; DP noise is Laplace on the clipped record mean (record-level) or the clipped phi_k (upload-level).
# 2. Adaptive attacker: meta-models chosen by 5-fold CV on shadows with the same DP noise; non-adaptive: Step-4-style models trained on clean shadows.
# 3. a: settings (dataset x alpha 0.1/0.5/1.0, 100 victims each) where the class-mix error is lower than the prior mean with paired Wilcoxon p < 0.05, no correction.
# 4. b: the 21 pre-registered ">= 20 records" targets with Holm-adjusted Mann-Whitney p < 0.05 (Holm per dataset, defense and attacker).
fig.savefig("nb05_analysis/figures/fig_dp_adaptive_vs_nonadaptive.png")
check_figure(fig, "nb05_analysis/figures/fig_dp_adaptive_vs_nonadaptive.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# %% Check remaining details and save analysis tables
x = R2[(R2.defense=="dp_up_eps1")&(R2.attacker=="non-adaptive")&R2.primary&(R2.p_holm_primary<0.05)]
print(x[["dataset","group","cls_name","auc","auc_ci_lo","auc_p","p_holm_primary","n_pos","n_neg"]].to_string())
# secagg T2 any significant? T3?
print(R2[(R2.defense=="secagg")&R2.primary].p_holm_primary.min(), R3[(R3.defense=="secagg")&R3.group.isin(NONIID)][["dataset","group","rel_reduction","wilcoxon_p"]].round(3).to_string())
# fidelity of secagg vs centralized equals none? and top-1 
print(FID[(FID.alpha<100)].groupby("defense")[["clean_kendall","clean_jaccard10","clean_top1_match"]].mean().loc[["none","secagg","topk_idx_k10","dp_up_eps100","dp_rec_q50_eps1"]].round(3))
os.makedirs("nb05_analysis", exist_ok=True)
TAB = AD.reset_index(); TAB.insert(1, "attacker", "adaptive")
TAB.to_csv("nb05_analysis/def_table_adaptive.csv", index=False)
NA.reset_index().assign(attacker="non-adaptive").to_csv("nb05_analysis/def_table_nonadaptive_dp.csv", index=False)
m.to_csv("nb05_analysis/none_vs_step4_E_T1.csv", index=False); mm.to_csv("nb05_analysis/none_vs_step4_E_T2_primary.csv", index=False)
F1.pivot(index="defense", columns="dataset", values="T1_pct").loc[DEFS].round(2).join(F1.pivot(index="defense", columns="dataset", values="fid_clean_spearman").loc[DEFS].round(4), lsuffix="_T1pct", rsuffix="_fid").to_csv("nb05_analysis/fig_defense_tradeoff_data.csv")
SER.to_csv("nb05_analysis/fig_dp_adaptive_vs_nonadaptive_data.csv", index=False)
print("saved")

# %% Build Markdown tables of defense results
def pct(a, b): return f"{100*a:.1f} to {100*b:.1f}"
LAB = {"none": "none (Step 4 channel E)", "shape": "scale withheld", "rank": "rank only", "topk_idx_k5": "top-5 indices", "topk_idx_k10": "top-10 indices",
       "topk_val_k5": "top-5 values", "topk_val_k10": "top-10 values", "quant_b8": "8-bit", "quant_b4": "4-bit", "quant_b2": "2-bit", "quant_b1": "1-bit",
       "secagg": "secure aggregation"}
def lab(d):
    if d in LAB: return LAB[d]
    if d.startswith("dp_rec"):
        q, e = d[7:].split("_eps"); return f"record DP, C {q}, " + ("clip only" if e == "inf" else f"eps {e}")
    return f"upload DP, eps {d.split('eps')[1]}"
lines = ["| Defense | T1 sig (of 9) | T1 reduction % | T2 Holm (of 21) | T2 AUC | T3 sig (of 9) | Fidelity rho clean | rho central | Jaccard@10 central |", "|---|---|---|---|---|---|---|---|---|"]
for d, r in AD.iterrows():
    lines.append(f"| {lab(d)} | {r.T1_sig} | {pct(r.T1_min, r.T1_max)} | {r.T2_holm} | {r.T2_auc_min:.2f} to {r.T2_auc_max:.2f} | {r.T3_sig} | {r.f_clean:.2f} | {r.f_cen:.2f} | {r.j10_cen:.2f} |")
TABLE_AD = "\n".join(lines)
lines = ["| DP setting | T1 sig adaptive / non-adaptive | T1 reduction % non-adaptive | T2 Holm adaptive / non-adaptive | T3 sig adaptive / non-adaptive |", "|---|---|---|---|---|"]
for d, r in NA.iterrows():
    lines.append(f"| {lab(d)} | {AD.loc[d,'T1_sig']} / {r.T1_sig} | {pct(r.T1_min, r.T1_max)} | {AD.loc[d,'T2_holm']} / {r.T2_holm} | {AD.loc[d,'T3_sig']} / {r.T3_sig} |")
TABLE_NA = "\n".join(lines)
print(TABLE_AD[:600]); print(TABLE_NA[:400])
print(T.assign(minutes=T.sec_total/60)[["dataset","role","clients","sec_median","minutes"]].round(2).to_string())

# %% Rebuild tables with integer counts
lines = ["| Defense | T1 sig (of 9) | T1 reduction % | T2 Holm (of 21) | T2 AUC | T3 sig (of 9) | Fidelity rho clean | rho central | Jaccard@10 central |", "|---|---|---|---|---|---|---|---|---|"]
for d, r in AD.iterrows():
    lines.append(f"| {lab(d)} | {int(r.T1_sig)} | {pct(r.T1_min, r.T1_max)} | {int(r.T2_holm)} | {r.T2_auc_min:.2f} to {r.T2_auc_max:.2f} | {int(r.T3_sig)} | {r.f_clean:.2f} | {r.f_cen:.2f} | {r.j10_cen:.2f} |")
TABLE_AD = "\n".join(lines)
lines = ["| DP setting | T1 sig adaptive / non-adaptive | T1 reduction % non-adaptive | T2 Holm adaptive / non-adaptive | T3 sig adaptive / non-adaptive |", "|---|---|---|---|---|"]
for d, r in NA.iterrows():
    lines.append(f"| {lab(d)} | {int(AD.loc[d,'T1_sig'])} / {int(r.T1_sig)} | {pct(r.T1_min, r.T1_max)} | {int(AD.loc[d,'T2_holm'])} / {int(r.T2_holm)} | {int(AD.loc[d,'T3_sig'])} / {int(r.T3_sig)} |")
TABLE_NA = "\n".join(lines)
print(TABLE_AD); print(TABLE_NA)

# %% Write the Step 5 real-run analysis report
cal = {d: json.load(open(f"{D}/calib_{d}.json")) for d in ("cic", "edge", "unsw")}
md = f"""# Notebook 05 real Kaggle run: defenses (Step 5)

Source: `step5_nb05_report.zip` (Utsho's Kaggle run, created 17 Dec 2026 22:13 UTC, 306.1 min, run mode main, core
0.4.0; Python 3.13.18, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1). Every number below comes from that zip; the
tables in this folder were computed from it. Analysis date 18 Dec 2026.

## 1. Run integrity

- Complete: 350 victims per dataset (100 each at alpha 0.1, 0.5, 1.0 and 50 at alpha 100), 1,000 shadows used per
  dataset (CIC has 1,048 on disk; the notebook uses the first 1,000, as in Step 4). All 28 defenses ran with the adaptive
  attacker on all three datasets, and the 16 DP settings also with the non-adaptive attacker. Fidelity: 70 federations
  per dataset (60 non-IID).
- Same clients as Step 4: the notebook compared 271 files (4,098 clients) with the attached notebook 04 output: every
  n_k equal, max |phi difference| {C.max_abs_phi_diff.max():.1e}. Against the notebook 04 zip analysed on 17 Dec, 21 of
  4,098 clients differ (18 by more than 1e-6; 17 of them UNSW), largest difference {P.rel.max():.1e} of the client's phi
  total. Cause: LightGBM's multithreaded training on Kaggle is not bit-reproducible for a few clients. Effect is tiny
  (section 2).
- Clip bounds from 25 calibration clients per dataset (7,500 records, auxiliary pool, never victims):
  C_rec q50 CIC {cal['cic']['C_rec']['q50']:.3f}, Edge {cal['edge']['C_rec']['q50']:.3f}, UNSW {cal['unsw']['C_rec']['q50']:.3f};
  q90 {cal['cic']['C_rec']['q90']:.3f}, {cal['edge']['C_rec']['q90']:.3f}, {cal['unsw']['C_rec']['q90']:.3f};
  C_up {cal['cic']['C_up']:.3f}, {cal['edge']['C_up']:.3f}, {cal['unsw']['C_up']:.3f}.
- Time: clients 3.3 to 4.7 s median; defense stage 12.5 (CIC), 12.4 (Edge), 17.6 (UNSW) min. Total 306.1 min, well
  under the 10 h cut-off.

## 2. The undefended row reproduces Step 4 channel E

- T1 (relative MAE reduction vs prior): CIC and Edge identical to Step 4 in all groups; UNSW within 0.6 points in the
  non-IID groups (1.4 points at alpha 100). Primary T2: 20/21 Holm-significant in both runs, same miss (UNSW Backdoor
  alpha 1.0); largest AUC difference {mm.dauc.abs().max():.3f} (same target). Files: `none_vs_step4_E_T1.csv`,
  `none_vs_step4_E_T2_primary.csv`.
- For the paper: quote Step 4 for channel E; use Step 5 for comparisons between defenses (same run, same victims).

## 3. Main table: adaptive attacker (attacker knows the defense and trains on defended shadows)

T1 sig = non-IID settings (3 datasets x alpha 0.1/0.5/1.0, 100 victims each) where the class-mix error is below the
prior mean with paired Wilcoxon p < 0.05 (no correction: this makes it harder, not easier, to call a defense
effective). T1 reduction = range over those 9 settings. T2 Holm = the 21 pre-registered ">= 20 records" targets with
Holm p < 0.05 (per dataset, defense and attacker). T3 sig = settings where log n_k error is below the prior median
(p < 0.05). Fidelity = mean over the 60 non-IID federations per dataset (180 in total) of Spearman rho between the
server's global explanation from the defended uploads and the undefended one (`clean`) or the centralized reference
(`central`). File: `def_table_adaptive.csv`.

{TABLE_AD}

## 4. Findings

1. **Changing the format does not protect.** Withholding the scale, rank-only and 8-bit or 4-bit quantisation keep
   T1 leakage in 9/9 settings (22.7 to 49.5%) and 15 to 19 of 21 T2 targets, at fidelity 0.94 to 1.00.
2. **Coarse releases reduce but do not remove leakage, and cost fidelity.** Top-5 indices: T1 9/9 (8.6 to 18.4%),
   T2 5/21, fidelity 0.73. 1-bit: T1 9/9 (6.0 to 24.3%), T2 1/21, fidelity 0.54.
3. **Record-level DP is the wrong unit for this threat.** Even at eps 0.1 (C at q50) the class mix still leaks in 9/9
   settings (3.8 to 8.2%), while fidelity falls to 0.41. It does remove the rare-class signal at eps 0.1 to 0.3 (T2 0 to
   2/21). Clipping alone (no noise) increased leakage over no defense in all 9 settings (q50: +0.2 to +6.3 points).
   Reason: record-level DP hides any one record, but the class mix is a property of the whole client data set.
4. **Upload-level (client-level) DP stops the attack only where the explanation becomes useless.** eps 1: T1 0/9,
   T2 0/21, T3 0/9, fidelity 0.03. eps 10: T1 1/9 (at most 2.5%), T2 0/21, fidelity 0.20. eps 100: T1 9/9 (10.7 to
   21.5%) at fidelity 0.69. eps 1000: close to no defense.
5. **Secure aggregation is the only tested defense that removes per-client leakage with no loss of fidelity.** T1 1/9
   (CIC alpha 1.0: 3.0% reduction, p = 0.025; the other 8 range from -5.3 to +0.5% and are not significant), T2 0/21
   (AUC 0.42 to 0.63), T3 0/9, fidelity 1.00 (the plain mean is unchanged by construction).
6. **No defense other than secure aggregation reaches fidelity >= 0.8 together with no significant T1 leakage** (Figure
   1). Format changes and DP trace roughly one shared curve of leakage against fidelity on all three datasets.

## 5. Adaptive vs non-adaptive attacker on DP releases

The non-adaptive attacker applies the clean-trained (Step 4 style) meta-models to the noisy release. File:
`def_table_nonadaptive_dp.csv`.

{TABLE_NA}

- For T1 the adaptive attacker is much stronger: the non-adaptive one sees noise as a shifted input and is often far
  worse than the prior (down to -105.8%). Record DP eps 0.1: 9/9 vs 1/9; upload DP eps 100: 9/9 vs 4/9.
- For T2 the non-adaptive attacker is sometimes stronger (AUC is rank-based, so the shift matters less): record DP
  q50 eps 0.3: 7/21 vs 2/21; eps 1: 11 vs 8; upload DP eps 100: 6 vs 2. At upload DP eps 1, one non-adaptive target
  (Edge MITM alpha 1.0, AUC 0.66) is Holm-significant.
- Paper point: a defense must be evaluated against both attackers; a non-adaptive evaluation alone would overstate DP
  protection for the class mix.

## 6. Near-IID control (alpha 100)

Use absolute errors. Edge: every setting is worse than the prior (no defense 0.0115 vs prior 0.0052), as in Step 4.
CIC and UNSW: secure aggregation still beats the prior (error 0.0186 vs 0.0287 CIC, 0.0135 vs 0.0209 UNSW; p < 0.001),
because the federation mean shows that the whole federation is near-IID. That is a federation-level property, not a
per-client one: secure aggregation does not hide what the federation as a whole looks like.

## 7. What to write in the paper (suggestion)

- Recommended defense: secure aggregation of the explanation vectors, so the server never sees a single client's phi_k.
  FedSHAP-IDS's n_k-weighted mean can run inside it (securely sum n_k phi_k and n_k). Cost: no per-client explanation
  for auditing; federation-level properties stay visible.
- Formal DP needs the client as the privacy unit and eps <= 10 to stop the attack, which destroys the explanation
  (fidelity <= 0.20). Record-level DP does not protect the class mix at any tested eps.
- Caveats to state: DP holds with the trained model fixed (only the explanation step is privatised); fidelity uses the
  plain mean; K = 5; one attacker family (ridge, logistic, extra trees).

## 8. Figures (in `figures/`, 7.2 in wide, PNG)

![Privacy vs fidelity of the 28 defenses](figures/fig_defense_tradeoff.png)

Figure 1. Class-mix leakage against explanation fidelity for all 28 defense settings, adaptive attacker. y: relative
reduction of the class-mix MAE vs the shadow prior mean over the 300 non-IID victims of each dataset; x: Spearman rho
between the federation's global explanation from the defended uploads and the undefended one, mean over 60 non-IID
federations. DP lines run from the smallest eps (left) to the largest; record-level lines end at clipping without
noise. Only secure aggregation sits at fidelity 1 with no leakage. Data: `fig_defense_tradeoff_data.csv`.

![DP leakage, adaptive vs non-adaptive attacker](figures/fig_dp_adaptive_vs_nonadaptive.png)

Figure 2. Leakage under DP against the privacy budget, adaptive (solid) vs non-adaptive (dashed) attacker. a: non-IID
settings (of 9) with significant class-mix leakage (paired Wilcoxon p < 0.05). b: pre-registered rare-class targets (of
21) with Holm p < 0.05. Record-level DP with C at the 50th percentile of per-record norms; the C at q90 curves are
similar (table in section 5). Data: `fig_dp_adaptive_vs_nonadaptive_data.csv`.

## 9. Files in this folder

`def_table_adaptive.csv`, `def_table_nonadaptive_dp.csv`, `none_vs_step4_E_T1.csv`, `none_vs_step4_E_T2_primary.csv`,
`fig_defense_tradeoff_data.csv`, `fig_dp_adaptive_vs_nonadaptive_data.csv`, `figures/`. The raw report zip is
`../step5_nb05_report.zip`.
"""
open("nb05_analysis/NB05_real_run_analysis.md", "w").write(md)
print(len(md), "chars;", "em dash" if "\u2014" in md else "no em dash", "| en dash" if "\u2013" in md else "| no en dash")
