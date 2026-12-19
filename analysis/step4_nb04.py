# Step 4: main attack, all channels, T1/T2/T3, ablations (notebook 04).
#
# This is the analysis code that produced the files in results/nb04_analysis/, recorded cell by cell as it ran on the
# Kaggle output zips in kaggle_outputs/. For this repository only file locations were changed, and the figure
# style helpers now come from analysis/figstyle.py (plain matplotlib), so figures can differ slightly in style.
# Run from anywhere:  python analysis/step4_nb04.py     (or: python analysis/run_all.py, which runs every step in order)
# Output: analysis/output/nb04_analysis/   Unpacked zips: analysis/_work/.cache/
# Needs step3_nb03.py to have run first (pilot vs main comparison).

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

# %% List and unpack the nb04 report zip into a scratch folder
import zipfile, os, pathlib
zp = os.path.join(ZIPS, "step4_nb04_report.zip")
z = zipfile.ZipFile(zp)
infos = z.infolist()
tot = sum(i.file_size for i in infos)
print("entries", len(infos), "unpacked MB", round(tot/1e6, 2))
bad = [i.filename for i in infos if i.filename.startswith("/") or ".." in pathlib.PurePosixPath(i.filename).parts or ".git" in i.filename.lower()]
links = [i.filename for i in infos if (i.external_attr >> 16) & 0o170000 == 0o120000]
print("bad paths", bad, "links", links)
dst = os.path.join(WORK, ".cache", "nb04_report_real")
os.makedirs(dst, exist_ok=True)
for i in infos:
    if i.filename in bad or i.filename in links: continue
    z.extract(i, dst)
names = sorted(i.filename for i in infos)
non = [n for n in names if not n.endswith(".npz")]
print("non-npz:", non)
import collections
c = collections.Counter((n.split("_")[0], "victim" if "_victim_" in n else "shadow" if "_shadow_" in n else "preds" if n.startswith("preds") else "other") for n in names if n.endswith(".npz"))
print(sorted(c.items()))
print("folders:", sorted({os.path.dirname(n) for n in names}))

# %% Read nb04 report, versions, timing, and check completeness of victims and shadows
import os, json, glob, numpy as np, pandas as pd
D = os.path.join(WORK, ".cache", "nb04_report_real")
print(json.load(open(f"{D}/versions.json")))
rep = open(f"{D}/nb04_report.md").read()
print(rep[:900])
T1 = pd.read_csv(f"{D}/t1_proportions.csv"); T2 = pd.read_csv(f"{D}/t2_presence.csv"); T3 = pd.read_csv(f"{D}/t3_size.csv")
SEL = pd.read_csv(f"{D}/cv_model_selection.csv"); TIM = pd.read_csv(f"{D}/timing.csv")
print(TIM.to_string())
for nm, df in (("T1", T1), ("T2", T2), ("T3", T3), ("SEL", SEL)):
    print(nm, df.shape, df.groupby(["dataset", "setting"]).size().to_dict())
def load(paths):
    parts = [dict(np.load(p, allow_pickle=False)) for p in sorted(paths)]
    keys = set.intersection(*[set(p) for p in parts])
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}
VV, SS = {}, {}
for ds in ("cic", "edge", "unsw"):
    V = load(glob.glob(f"{D}/{ds}_victim_*.npz")); S = load(glob.glob(f"{D}/{ds}_shadow_b*.npz"))
    VV[ds], SS[ds] = V, S
    ua, ca = np.unique(V["alpha"], return_counts=True)
    print(ds, "victims", len(V["n"]), dict(zip(ua.tolist(), ca.tolist())), "| shadows", len(S["n"]),
          dict(zip(*[x.tolist() for x in np.unique(S["alpha"][:1000], return_counts=True)])),
          "| parts", sorted(set(V["part"].tolist())), "seeds", sorted(set(V["seed"].tolist())))

# %% T1 main results: channel E stats per alpha, all-channel relative reductions, absolute errors for alpha 100
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
M1 = T1[T1.setting == "main"].copy()
e1 = M1[M1.channel == "E"][["dataset", "group", "err", "err_base", "rel_reduction", "wilcoxon_p", "diff_ci_lo", "diff_ci_hi", "n_victims"]]
print(e1.round(4).to_string(index=False))
print()
piv = M1.pivot_table(index=["dataset", "group"], columns="channel", values="rel_reduction")[["n", "E", "Eref", "E+n", "Ms", "E+Ms", "M"]]
print(piv.round(3).to_string())
print()
print("absolute T1 error (mean L1/C) by channel:")
print(M1.pivot_table(index=["dataset", "group"], columns="channel", values="err")[["prior", "n", "E", "Eref", "Ms", "E+Ms", "M"]].round(4).to_string())
print()
print("max wilcoxon p for E vs prior over non-iid groups:", M1[(M1.channel=="E") & (M1.group!="alpha100.0")].wilcoxon_p.max())

# %% Pre-registered primary T2 targets: AUC, CI, Holm p per channel; check primary list matches plan
M2 = T2[T2.setting == "main"].copy()
P = M2[M2.primary]
print("primary targets per dataset/channel:", P.groupby(["dataset", "channel"]).size().unstack().to_string())
print("primary classes:", P.groupby("dataset").cls_name.unique().to_dict())
cols = ["dataset", "cls_name", "group", "auc", "auc_ci_lo", "auc_ci_hi", "auc_p", "p_holm_primary", "n_pos", "n_neg"]
for ch in ["E", "Eref", "E+n", "n", "Ms", "E+Ms", "M"]:
    x = P[P.channel == ch]
    sig = (x.p_holm_primary < 0.05).sum(); sig01 = (x.p_holm_primary < 0.01).sum()
    print(f"\n== {ch}: {len(x)} primary tests, Holm<0.05: {sig}, Holm<0.01: {sig01}, CI lo>0.5: {(x.auc_ci_lo > 0.5).sum()}, min n_pos/n_neg {x[['n_pos','n_neg']].min().min()}")
    if ch in ("E",):
        print(x[cols].sort_values(["dataset", "cls_name", "group"]).round(4).to_string(index=False))
print()
print(P.pivot_table(index=["dataset", "cls_name", "group"], columns="channel", values="auc")[["n", "E", "Eref", "E+n", "Ms", "E+Ms", "M"]].round(3).to_string())

# %% Secondary T2 targets for channel E (rarest classes, at-least-1 threshold) with Holm over the secondary set
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    return adj
sec = M2[(M2.channel == "E") & (~M2.primary) & (M2.group != "noniid")].copy()
sec["testable"] = (sec.n_pos >= 5) & (sec.n_neg >= 5)
print("secondary E rows", len(sec), "testable (>=5 pos & neg)", sec.testable.sum())
st = sec[sec.testable & sec.auc_p.notna()].copy()
st["p_holm_sec"] = holm(st.auc_p.values)
print("Holm<0.05 among testable secondary:", (st.p_holm_sec < 0.05).sum(), "of", len(st))
print(st.sort_values(["dataset", "cls_name", "ge", "group"])[["dataset", "cls_name", "pool_count", "ge", "group", "auc", "auc_ci_lo", "auc_ci_hi", "auc_p", "p_holm_sec", "n_pos", "n_neg"]].round(4).to_string(index=False))
print()
rare = sec[sec.cls_name.isin(["BruteForce", "Web", "Worms"])]
print("rarest classes, all E rows:")
print(rare[["dataset", "cls_name", "ge", "group", "auc", "auc_ci_lo", "auc_p", "n_pos", "n_neg"]].round(3).to_string(index=False))
SECT = st

# %% Rebuild per-victim T1 errors from predictions, verify against the CSV, and run paired channel comparisons
from scipy.stats import wilcoxon
PR = {ds: dict(np.load(f"{D}/preds_{ds}.npz")) for ds in ("cic", "edge", "unsw")}
print({ds: sorted(k for k in PR[ds] if k.startswith("T1"))  for ds in PR})
rows, chk = [], []
pairs = [("E", "n"), ("E", "Ms"), ("E+Ms", "Ms"), ("Eref", "E"), ("E+n", "E"), ("E+Ms", "E")]
ERR1 = {}
for ds in PR:
    V = VV[ds]; truth = V["counts"] / V["counts"].sum(1, keepdims=True)
    groups = {f"alpha{a}": V["alpha"] == a for a in (0.1, 0.5, 1.0, 100.0)}; groups["noniid"] = V["alpha"] < 100
    err = {k.split("__")[1]: np.abs(PR[ds][k] - truth).mean(1) for k in PR[ds] if k.startswith("T1__")}
    ERR1[ds] = err
    for g, m in groups.items():
        r = M1[(M1.dataset == ds) & (M1.group == g)].set_index("channel")
        for ch, e in err.items():
            chk.append(abs(e[m].mean() - r.loc[ch, "err"]))
        for a, b in pairs:
            ea, eb = err[a][m], err[b][m]
            p = wilcoxon(ea, eb).pvalue
            rows.append(dict(dataset=ds, group=g, a=a, b=b, err_a=ea.mean(), err_b=eb.mean(),
                             rel_change=ea.mean() / eb.mean() - 1, a_better_share=(ea < eb).mean(), p=p))
print("max |rebuilt - csv| T1 err:", max(chk))
PAIR = pd.DataFrame(rows)
def verdict(r):
    if r.p >= 0.01: return "n.s."
    return "a better" if r.err_a < r.err_b else "b better"
PAIR["verdict_p01"] = PAIR.apply(verdict, axis=1)
for (a, b), g in PAIR[PAIR.group != "noniid"].groupby(["a", "b"], sort=False):
    print(f"\n{a} vs {b}:", g.verdict_p01.value_counts().to_dict())
    print(g[["dataset", "group", "err_a", "err_b", "rel_change", "p", "verdict_p01"]].round(4).to_string(index=False))

# %% T3 client size results for all channels, main setting
M3 = T3[T3.setting == "main"].copy()
print(M3[M3.channel == "E"][["dataset", "group", "median_ape_n", "spearman", "err", "err_base", "rel_reduction", "wilcoxon_p", "diff_ci_lo", "diff_ci_hi"]].round(4).to_string(index=False))
print()
print("median APE of n by channel:")
print(M3.pivot_table(index=["dataset", "group"], columns="channel", values="median_ape_n")[["prior", "E", "Eref", "Ms", "E+Ms", "M"]].round(3).to_string())
print()
print("rel reduction of |log n error| vs median, by channel:")
print(M3.pivot_table(index=["dataset", "group"], columns="channel", values="rel_reduction")[["E", "Eref", "Ms", "E+Ms"]].round(3).to_string())
print("wilcoxon p by channel:")
print(M3.pivot_table(index=["dataset", "group"], columns="channel", values="wilcoxon_p")[["E", "Eref", "Ms", "E+Ms"]].map(lambda v: f"{v:.2g}").to_string())

# %% Ablations: known vs unknown alpha (paired per victim) and attacker budget curve
KA = T1[(T1.setting == "known_alpha") & (T1.channel == "E")][["dataset", "group", "n_shadows", "err", "err_base", "rel_reduction", "wilcoxon_p"]]
UA = M1[(M1.channel == "E") & M1.group.str.startswith("alpha")][["dataset", "group", "err", "err_base", "rel_reduction"]]
KU = KA.merge(UA, on=["dataset", "group"], suffixes=("_known", "_unknown"))
KU["known_minus_unknown_err"] = KU.err_known - KU.err_unknown
print(KU.round(4).to_string(index=False))
print()
# budget: T1 E and E+Ms on noniid, T2 primary mean AUC for E, T3 E
B1 = T1[(T1.setting.isin(["main", "budget"])) & (T1.group == "noniid") & T1.channel.isin(["E", "E+Ms"])]
print("T1 rel reduction (non-IID victims) by n_shadows:")
print(B1.pivot_table(index=["dataset", "channel"], columns="n_shadows", values="rel_reduction").round(3).to_string())
print("T1 err (non-IID):")
print(B1.pivot_table(index=["dataset", "channel"], columns="n_shadows", values="err").round(4).to_string())
B2 = T2[T2.setting.isin(["main", "budget"]) & (T2.channel == "E") & T2.primary]
print("\nPrimary T2 targets, channel E: mean AUC and count with raw p<0.05, by n_shadows:")
g = B2.groupby(["dataset", "n_shadows"]).agg(mean_auc=("auc", "mean"), n=("auc", "size"), p05=("auc_p", lambda p: int((p < 0.05).sum())))
print(g.round(3).unstack(0).to_string())
B3 = T3[T3.setting.isin(["main", "budget"]) & (T3.channel == "E") & (T3.group == "noniid")]
print("\nT3 E (non-IID) median APE by n_shadows:")
print(B3.pivot_table(index="dataset", columns="n_shadows", values="median_ape_n").round(3).to_string())

# %% Fair known-vs-unknown alpha comparison at equal shadow count (250)
U250 = T1[(T1.setting == "budget") & (T1.n_shadows == 250) & (T1.channel == "E") & T1.group.str.startswith("alpha")][["dataset", "group", "err", "rel_reduction"]]
F = KA[["dataset", "group", "err"]].merge(U250, on=["dataset", "group"], suffixes=("_known250", "_unknown250")).merge(
    UA[["dataset", "group", "err"]].rename(columns={"err": "err_unknown1000"}), on=["dataset", "group"])
F["rel_gain_known_vs_unknown250"] = 1 - F.err_known250 / F.err_unknown250
print(F.round(4).to_string(index=False))
nonIID = F[F.group != "alpha100.0"]
print("non-IID: known better than unknown@250 in", int((nonIID.rel_gain_known_vs_unknown250 > 0).sum()), "of", len(nonIID),
      "| gain range", nonIID.rel_gain_known_vs_unknown250.min().round(3), "to", nonIID.rel_gain_known_vs_unknown250.max().round(3))
KAF = F

# %% Per-seed spread of the channel E T1 error reduction (5 seeds) from saved predictions
rows = []
for ds in PR:
    V = VV[ds]; err = ERR1[ds]
    for a in (0.1, 0.5, 1.0):
        for s in sorted(set(V["seed"].tolist())):
            m = (V["alpha"] == a) & (V["seed"] == s)
            rows.append(dict(dataset=ds, group=f"alpha{a}", seed=s, n=int(m.sum()),
                             rel_E=1 - err["E"][m].mean() / err["prior"][m].mean(),
                             rel_EMs=1 - err["E+Ms"][m].mean() / err["prior"][m].mean()))
SEED = pd.DataFrame(rows)
SS_ = SEED.groupby(["dataset", "group"]).agg(n_per_seed=("n", "min"), E_min=("rel_E", "min"), E_max=("rel_E", "max"), E_sd=("rel_E", "std"),
                                            EMs_min=("rel_EMs", "min"), EMs_max=("rel_EMs", "max")).reset_index()
print(SS_.round(3).to_string(index=False))
print("seeds with E rel reduction <= 0:", int((SEED.rel_E <= 0).sum()), "of", len(SEED))

# %% Pilot vs main replication of channel E results (T1 and primary T2)
PD = os.path.join(WORK, ".cache", "nb03_report_real")
print(sorted(os.listdir(PD))[:5], len(os.listdir(PD)))
p1 = pd.read_csv(f"{PD}/t1_proportions.csv"); p2 = pd.read_csv(f"{PD}/t2_presence.csv")
pe = p1[(p1.channel == "E")][["dataset", "group", "rel_reduction", "n_victims"]].rename(columns={"rel_reduction": "pilot_rel", "n_victims": "pilot_n"})
me = M1[(M1.channel == "E")][["dataset", "group", "rel_reduction", "n_victims"]].rename(columns={"rel_reduction": "main_rel", "n_victims": "main_n"})
REP1 = pe.merge(me, on=["dataset", "group"])
print(REP1.round(3).to_string(index=False))
pcol = "cls_name" if "cls_name" in p2.columns else None
print(p2.columns.tolist())

# %% Write the nb04 real-run analysis markdown and supporting CSV tables
OUTD = "nb04_analysis"; os.makedirs(OUTD, exist_ok=True)
def mdt(df, fmt=None):
    df = df.copy()
    cols = [str(c).replace("|", "\\|") for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        vals = []
        for c, v in zip(df.columns, r.values):
            if fmt and c in fmt and isinstance(v, (float, np.floating)) and not pd.isna(v): vals.append(fmt[c](v))
            elif isinstance(v, (float, np.floating)): vals.append("" if pd.isna(v) else f"{v:.3f}")
            else: vals.append(str(v).replace("|", "\\|"))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)
g2 = lambda v: f"{v:.2g}"
f4 = lambda v: f"{v:.4f}"

# tables
t1E = M1[M1.channel == "E"][["dataset", "group", "err", "err_base", "rel_reduction", "wilcoxon_p", "diff_ci_lo", "diff_ci_hi", "n_victims"]]
t1all = M1.pivot_table(index=["dataset", "group"], columns="channel", values="rel_reduction")[["n", "E", "Eref", "E+n", "Ms", "E+Ms", "M"]].reset_index()
t1abs100 = M1[M1.group == "alpha100.0"].pivot_table(index="dataset", columns="channel", values="err")[["prior", "n", "E", "Eref", "Ms", "E+Ms", "M"]].reset_index()
prim = P[["dataset", "cls_name", "pool_count", "group", "channel", "auc", "auc_ci_lo", "auc_ci_hi", "auc_p", "p_holm_primary", "n_pos", "n_neg"]].sort_values(["channel", "dataset", "cls_name", "group"])
primE = prim[prim.channel == "E"].drop(columns="channel")
cnt = P.groupby("channel").apply(lambda x: pd.Series(dict(tests=len(x), holm_lt_05=int((x.p_holm_primary < 0.05).sum()),
        holm_lt_01=int((x.p_holm_primary < 0.01).sum()), ci_lo_gt_05=int((x.auc_ci_lo > 0.5).sum()), median_auc=float(x.auc.median()))), include_groups=False)
cnt = cnt.loc[["n", "E", "Eref", "E+n", "Ms", "E+Ms", "M"]].reset_index()
aucpiv = P.pivot_table(index=["dataset", "cls_name", "group"], columns="channel", values="auc")[["n", "E", "Eref", "Ms", "E+Ms", "M"]].reset_index()
t3E = M3[M3.channel == "E"][["dataset", "group", "median_ape_n", "spearman", "rel_reduction", "wilcoxon_p"]].merge(
    M3[M3.channel == "prior"][["dataset", "group", "median_ape_n"]].rename(columns={"median_ape_n": "prior_median_ape_n"}), on=["dataset", "group"])
t3ape = M3.pivot_table(index=["dataset", "group"], columns="channel", values="median_ape_n")[["prior", "E", "Eref", "Ms", "E+Ms", "M"]].reset_index()
bud = B1.pivot_table(index=["dataset", "channel"], columns="n_shadows", values="rel_reduction").reset_index()
bud.columns = [str(c) for c in bud.columns]
bud2 = g.reset_index().pivot_table(index="n_shadows", columns="dataset", values="mean_auc").reset_index() if False else None
bT2 = B2.groupby(["dataset", "n_shadows"]).agg(mean_auc=("auc", "mean"), raw_p_lt_05=("auc_p", lambda p: int((p < 0.05).sum())), targets=("auc", "size")).reset_index()

# CSVs
PAIR.to_csv(f"{OUTD}/t1_channel_comparisons_paired.csv", index=False, float_format="%.6g")
prim.to_csv(f"{OUTD}/t2_primary_targets_all_channels.csv", index=False, float_format="%.6g")
SECT[["dataset", "cls_name", "pool_count", "ge", "group", "auc", "auc_ci_lo", "auc_ci_hi", "auc_p", "p_holm_sec", "n_pos", "n_neg"]].to_csv(
    f"{OUTD}/t2_secondary_E_holm.csv", index=False, float_format="%.6g")
KAF.to_csv(f"{OUTD}/ablation_known_alpha.csv", index=False, float_format="%.6g")
SEED.to_csv(f"{OUTD}/t1_E_per_seed.csv", index=False, float_format="%.6g")

np_ = PAIR[PAIR.group.isin(["alpha0.1", "alpha0.5", "alpha1.0"])]
def vc(a, b):
    x = np_[(np_.a == a) & (np_.b == b)].verdict_p01.value_counts().to_dict(); return x

L = []
L += ["# Notebook 04, real Kaggle run (Step 4 main attack): analysis", "",
      "Source: `step4_nb04_report.zip` uploaded by Utsho on 17 Dec 2026 (run created 2026-12-17T12:50:23Z, 500.2 min, main mode).",
      "Versions: Python 3.13.18, numpy 2.1.3, pandas 2.3.3, LightGBM 4.6.0, SHAP 0.54.1, scikit-learn 1.6.1, scipy 1.16.3, core 0.3.0.",
      "Complete: 350 victims per dataset (alpha 0.1, 0.5, 1.0: 100 each; alpha 100: 50), seeds 42/1/2/3/4, partitions 2 to 5 (no",
      "overlap with the pilot). 1,000 shadows per dataset, 250 per alpha (CIC needed one extra block because some partitions had",
      "single-class clients; the attack used the first 1,000). Per-victim T1 errors rebuilt from `preds_*.npz` match",
      "`t1_proportions.csv` (max difference 1e-16).",
      "Groups: non-IID = alpha 0.1, 0.5, 1.0 (9 settings over 3 datasets); alpha 100 = near-IID negative control.", "",
      "## 1. Headline", "",
      "- **T1 class mix from E alone:** lower error than the prior mean in all 9 non-IID settings, by 27.8 to 53.1%",
      "  (Wilcoxon p <= 7.2e-13, 100 victims each). Every one of the 45 seed-by-alpha cells shows a reduction (range 23.6 to 56.9%).",
      "- **Pre-registered primary T2 (>=20 records of a rare class), channel E:** 20 of 21 targets significant after Holm",
      "  (p < 0.05; 16 below 0.01), AUC 0.60 to 0.96. The one miss: UNSW Backdoor alpha 1.0 (5 negative victims, AUC 0.60).",
      "- **T3 size from E:** better than the median in 8 of 9 non-IID settings (miss: Edge alpha 0.5, p = 0.17).",
      "- **Size alone (n) leaks almost nothing**: T1 0.6 to 12.1% reduction, 0 of 21 primary T2 targets.",
      "- **Public reference set (Eref) is not a defense:** it still cuts the T1 prior error by 19.2 to 58.6% and gives 19 of 21",
      "  primary T2 targets.",
      "- **E vs sanitised model (Ms):** E leaks more in 5 of 9 non-IID T1 settings (CIC alpha 0.5/1.0, all Edge), Ms more in 3",
      "  (all UNSW); adding E to Ms lowers the error in 6 of 9.",
      "- **Full model (M) is near exact** (T1 92 to 99% reduction in non-IID settings; size exact), as H4 predicted.", "",
      "## 2. T1 class proportions", "",
      "Draft Table 1a: channel E vs prior mean (err = mean absolute error per class share; diff CI = bootstrap 95% CI of the",
      "per-victim error difference).", "",
      mdt(t1E, {"err": f4, "err_base": f4, "wilcoxon_p": g2, "diff_ci_lo": f4, "diff_ci_hi": f4}), "",
      "Draft Table 1b: relative error reduction vs the prior mean, all channels.", "",
      mdt(t1all), "",
      "Alpha 100 victims hold almost the pool mix, so the prior error is tiny and relative reductions are unstable. Absolute",
      "errors for alpha 100:", "", mdt(t1abs100, {c: f4 for c in t1abs100.columns if c != "dataset"}), "",
      "On Edge IID victims the learned channels (E, Eref, Ms, E+Ms) are worse than the prior mean (E 0.0115 vs 0.0052): the",
      "meta-model, trained mostly on non-IID shadows, over-predicts skew. CIC and UNSW IID victims still gain.", "",
      "Paired per-victim comparisons between channels, 9 non-IID settings, verdict at p < 0.01 (`t1_channel_comparisons_paired.csv`):", "",
      f"- E vs n: {vc('E','n')}",
      f"- E vs Ms: {vc('E','Ms')} (a = E). E better: CIC alpha 0.5/1.0, Edge all; Ms better: UNSW all; CIC alpha 0.1 n.s.",
      f"- E+Ms vs Ms: {vc('E+Ms','Ms')}",
      f"- E+Ms vs E: {vc('E+Ms','E')}",
      f"- Eref vs E: {vc('Eref','E')} (a = Eref). Eref leaks as much on CIC, somewhat less on Edge and UNSW (4.7 to 26.5% higher error).",
      f"- E+n vs E: {vc('E+n','E')}: n adds at most 7.9% (CIC alpha 0.1).", "",
      "## 3. T2 rare-class presence", "",
      "Primary targets (pre-registered before this run): \">= 20 records\" of each rare class with >= 100 client-pool records,",
      "alpha 0.1/0.5/1.0, 21 tests per channel, Holm per dataset and channel (`p_holm_primary`, computed in the notebook).", "",
      "Summary by channel:", "", mdt(cnt, {"tests": lambda v: f"{v:.0f}", "holm_lt_05": lambda v: f"{v:.0f}", "holm_lt_01": lambda v: f"{v:.0f}", "ci_lo_gt_05": lambda v: f"{v:.0f}"}), "",
      "Draft Table 2: channel E, primary targets.", "",
      mdt(primE, {"auc_p": g2, "p_holm_primary": g2, "pool_count": lambda v: f"{v:.0f}", "n_pos": lambda v: f"{v:.0f}", "n_neg": lambda v: f"{v:.0f}"}), "",
      "Caveats: CIC Spoofing alpha 1.0 has only 2 negative victims and CIC Recon alpha 1.0 has 9, so their AUCs are",
      "imprecise (wide CIs). At alpha 1.0 most clients hold >= 20 records of these classes.", "",
      "AUC by channel (primary targets):", "", mdt(aucpiv), "",
      "MITM is the clearest case where the explanation leaks more than the sanitised model (E 0.86 to 0.90 vs Ms 0.54 to 0.85).",
      "For the other classes Ms is higher, because `classes_` and the probe outputs carry presence directly.", "",
      f"Secondary targets, channel E (`t2_secondary_E_holm.csv`): {len(SECT)} testable (>= 5 positive and 5 negative victims),",
      f"{int((SECT.p_holm_sec < 0.05).sum())} significant after Holm over this set. Rarest classes (CIC BruteForce 39, Web 75, UNSW",
      "Worms 69 pool records): \">= 20\" never significant; \">= 1\" significant for Web and Worms at alpha 0.1 (AUC 0.69) and",
      "BruteForce at alpha 1.0 (AUC 0.92, only 7 negatives). So presence of the rarest classes is weakly detectable at best.", "",
      "## 4. T3 client size", "",
      "Draft Table 3: channel E (median APE = median absolute % error of n; rel_reduction is on |log n| error vs the shadow median).", "",
      mdt(t3E, {"wilcoxon_p": g2}), "", "Median APE of n by channel:", "", mdt(t3ape), "",
      "Size leaks from E in 8 of 9 non-IID settings (pilot: 4 of 6). Ms leaks size more than E on UNSW (tree count tracks n there,",
      "as seen in notebook 02). Alpha 100 clients all have about the same size, so there is nothing to infer.", "",
      "## 5. Ablations", "",
      "Known alpha (attacker trains only on the 250 shadows of the victims' alpha) vs unknown alpha, channel E, T1 error",
      "(`ablation_known_alpha.csv`; mean errors, no paired test because ablation predictions are not saved):", "",
      mdt(KAF, {c: f4 for c in KAF.columns if c not in ("dataset", "group", "rel_reduction")}), "",
      "At equal budget (250 shadows) knowing alpha lowers the non-IID error in 9 of 9 settings by 1.0 to 18.9%, and roughly",
      "matches the unknown-alpha attacker with 1,000 shadows. For IID victims knowing alpha matters most (the attacker then",
      "predicts the pool mix).", "",
      "Attacker budget, T1 relative error reduction for non-IID victims:", "", mdt(bud), "",
      "Primary T2 targets, channel E, by budget (mean AUC; count with raw p < 0.05):", "",
      mdt(bT2, {"n_shadows": lambda v: f"{v:.0f}", "raw_p_lt_05": lambda v: f"{v:.0f}", "targets": lambda v: f"{v:.0f}"}), "",
      "Leakage rises with the number of shadows and has not flattened at 1,000, so the reported numbers are a lower bound for a",
      "better-resourced attacker. Even 125 shadows give 24.9 to 31.5% T1 reduction from E.", "",
      "Per-seed spread (5 seeds x 20 victims, `t1_E_per_seed.csv`), channel E T1 relative reduction:", "",
      mdt(SS_), "",
      "## 6. Pilot vs main (replication on fresh victims)", "",
      mdt(REP1), "",
      "Channel E effects replicate on new victims (differences of 3 to 6 points, both directions).", "",
      "## 7. Runtime", "", mdt(TIM, {"clients": lambda v: f"{v:.0f}", "n_median": lambda v: f"{v:.0f}", "sec_total": lambda v: f"{v:.0f}"}), "",
      "Total 500.2 min (8.3 h) on Kaggle CPU; 1.6 to 2.3 h per 1,000 clients per dataset.", ""]
open(f"{OUTD}/NB04_real_run_analysis.md", "w").write("\n".join(L))
print("\n".join(L)[:6000])

# %% Correct wording and two ranges in the nb04 analysis markdown; clarify ablation column name
print("CIC shadow clients in 21 blocks:", len(SS["cic"]["n"]), "| victims per dataset:", {d: len(VV[d]["n"]) for d in VV})
KAF2 = KAF.rename(columns={"rel_reduction": "rel_reduction_unknown250"})
KAF2.to_csv(f"{OUTD}/ablation_known_alpha.csv", index=False, float_format="%.6g")
s = open(f"{OUTD}/NB04_real_run_analysis.md").read()
rep = {
 "(CIC needed one extra block because some partitions had\nsingle-class clients; the attack used the first 1,000)":
 "(CIC: 2 shadow clients were skipped by the client code, so a 21st block\nwas trained; the attack used the first 1,000)",
 "- **Full model (M) is near exact** (T1 92 to 99% reduction in non-IID settings; size exact), as H4 predicted.":
 "- **Full model (M) is near exact** (T1 89.6 to 99.4% reduction in non-IID settings; size exact), as H4 predicted.",
 "- E vs n: {'a better': 9}": "- E vs n: E lower error in 9 of 9.",
 "- E vs Ms: {'a better': 5, 'b better': 3, 'n.s.': 1} (a = E). E better: CIC alpha 0.5/1.0, Edge all; Ms better: UNSW all; CIC alpha 0.1 n.s.":
 "- E vs Ms: E lower in 5 (CIC alpha 0.5/1.0, Edge all three), Ms lower in 3 (UNSW all three), no difference in 1 (CIC alpha 0.1).",
 "- E+Ms vs Ms: {'a better': 6, 'n.s.': 3}": "- E+Ms vs Ms: adding E to the sanitised model lowers the error in 6 of 9; no difference in 3 (CIC alpha 0.1, UNSW alpha 0.5/1.0).",
 "- E+Ms vs E: {'a better': 7, 'n.s.': 2}": "- E+Ms vs E: lower in 7 of 9; no difference in 2 (CIC alpha 0.5/1.0).",
 "- Eref vs E: {'b better': 6, 'n.s.': 2, 'a better': 1} (a = Eref). Eref leaks as much on CIC, somewhat less on Edge and UNSW (4.7 to 26.5% higher error).":
 "- Eref vs E: on CIC Eref leaks as much (alpha 0.1/0.5, n.s.) or more (alpha 1.0); on Edge and UNSW somewhat less (4.7 to 26.5% higher error, 6 of 9).",
 "meta-model, trained mostly on non-IID shadows, over-predicts skew.": "meta-model, trained mostly on non-IID shadows, likely over-predicts skew (not tested).",
 "Channel E effects replicate on new victims (differences of 3 to 6 points, both directions).":
 "Channel E effects replicate on new victims (differences of 3.5 to 6.1 percentage points, both directions; the main run also\nhas 4 times the shadows and alpha 100 shadows).",
 "| dataset | group | err_known250 | err_unknown250 | rel_reduction |": "| dataset | group | err_known250 | err_unknown250 | rel_reduction_unknown250 |",
}
for a, b in rep.items():
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
m = [l for l in s.splitlines() if l.startswith("- E+n vs E")]
print(m)
s = s.replace(m[0], "- E+n vs E: no difference in 7 of 9; n adds at most 7.9% (CIC alpha 0.1) and 4.2% (UNSW alpha 0.1).")
open(f"{OUTD}/NB04_real_run_analysis.md", "w").write(s)
print(s[s.find("Paired per-victim"):s.find("## 3.")])
print(s[s.find("## 5."):s.find("Attacker budget")][:1500])
