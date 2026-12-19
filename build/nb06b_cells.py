CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r"""# Paper 2, notebook 06b: Step 6 ablation, attacker knowledge

How much does the attack depend on what the attacker has? Two questions, both at K = 5 on notebook 05's 350 victims:

- **Shadow budget**: notebook 04 found the attack still improving at 1,000 shadows. This notebook adds 1,000 more shadow
  clients (the same generating rule as notebook 05, continued: partition j uses seed 8,000,000 + j and alpha
  0.1, 0.5, 1.0, 100 in turn) and runs the attack (no defense) with the first 125, 250, 500, 1,000, 1,500 and 2,000.
  At 2,000 shadows it also attacks 7 defenses of notebook 05 (secure aggregation, top-5 indices, 1-bit quantisation,
  record-level DP at epsilon 0.1 and 1, upload-level DP at epsilon 10 and 100), to see whether a stronger attacker breaks
  a defense that held at 1,000. Paired tests (same victims) compare 2,000 with 1,000 shadows.
- **Auxiliary-data mismatch**: the attacker's data under-represents the rare attacks. In the auxiliary pool every class
  with fewer than 1,500 client-pool rows (all rare classes, the rarest included) keeps only 50% or 25% of its rows;
  500 shadows are drawn from each shifted pool and compared with 500 shadows from the full pool (paired tests).

The first 1,000 shadows with no defense repeat notebook 05 exactly (same clients, seeds and attack code): a built-in
check. Victims, clip bounds and noise seeds are notebook 05's.

**Kaggle setup.** CPU, Internet not needed. Inputs: notebook 01's output and notebook 05's output (both required). Run time
about 8 h. If a run stops early, run this notebook again in a new Kaggle notebook with the earlier output added as an
extra input: finished clients are copied in and skipped. Download `/kaggle/working/step6b_nb06b_report.zip` and upload it.""")

code(r"""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_ablation_attacker"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "main")                  # "main" (Step 6) or "smoke" (quick code check)
DATASETS   = os.environ.get("FEDLEAK_DATASETS", "cic,edge,unsw").split(",")
K              = 5
VICTIM_ALPHAS  = [0.1, 0.5, 1.0, 100.0]                                  # notebook 05's victims
SHADOW_ALPHAS  = [0.1, 0.5, 1.0, 100.0]
SHADOW_SEED0   = 8_000_000            # as notebook 05 (partition j: seed 8,000,000 + j)
if RUN_MODE == "main":
    N_SHADOW_NB05, N_SHADOW_TOTAL, N_SHADOW_MM, CV_FOLDS, SHADOW_BLOCK = 1000, 2000, 500, 5, 10
    BUDGETS = [125, 250, 500, 1000, 1500, 2000]
else:                                 # smoke: tiny run to test the code path (needs notebook 05's smoke output)
    N_SHADOW_NB05, N_SHADOW_TOTAL, N_SHADOW_MM, CV_FOLDS, SHADOW_BLOCK = 40, 80, 40, 3, 2
    BUDGETS = [20, 40, 80]
DEFS_BIG       = ["none", "secagg", "topk_idx_k5", "quant_b1", "dp_rec_q50_eps0.1", "dp_rec_q50_eps1", "dp_up_eps10", "dp_up_eps100"]
MM_FRACS       = [0.5, 0.25]          # share of rows each shifted class keeps in the attacker's auxiliary pool
MM_SEED        = 9_500_000
RARE_MAX, PRIMARY_MIN_POOL = 1500, 100   # attacked classes: the pre-registered primary rare classes of Step 4
THRESHOLDS     = (1, 20)
TIME_BUDGET_H  = 10.0                 # stop starting new client batches after this many hours (attacks and report still run)
os.makedirs(OUT, exist_ok=True)""")

code("%%CORE%%")

code(r"""# ===== 1. Load notebook-01 pools and notebook-05 output; pick up files of an earlier run of this notebook =====
import glob, json, shutil, datetime, platform, sklearn, scipy
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, lightgbm=lgb.__version__,
                shap=shap.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, core=CORE_VERSION)
print(VERSIONS, "| run mode", RUN_MODE)
T_START = time.time()

def find_data_dir():
    if DATA_DIR:
        return DATA_DIR
    for root in (INPUT_ROOT, WORK):
        hits = sorted(glob.glob(os.path.join(root, "**", "fedleak_data", "*", "meta.json"), recursive=True))
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    raise FileNotFoundError("No fedleak_data/<dataset>/meta.json found. Add notebook 01's output as input.")

DD = find_data_dir(); print("data from", DD)
hits05 = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_defense", "calib_*.json"), recursive=True))
if not hits05:
    raise FileNotFoundError("No fedleak_defense/calib_*.json found. Add notebook 05's output (p2-05-defenses) as input.")
NB05 = os.path.dirname(hits05[0]); print("notebook 05 output from", NB05)
MM_TAGS = {f: f"mm{int(round(100 * f))}" for f in MM_FRACS}
copied = 0
for pat in ["*_shadow2_b*.npz"] + [f"*_{t}_shadow_b*.npz" for t in MM_TAGS.values()]:
    for f in glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_ablation_attacker", pat), recursive=True):
        dst = os.path.join(OUT, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst); copied += 1
print("files copied from an earlier run of this notebook:", copied)

META, POOLS, RARE, SHIFT, CALIB, CENTRAL = {}, {}, {}, {}, {}, {}
for ds in DATASETS:
    mp = f"{DD}/{ds}/meta.json"
    if not os.path.exists(mp) or not os.path.exists(f"{NB05}/calib_{ds}.json"):
        print(ds, "not found in notebook 01 or 05 output, skipped"); continue
    m = json.load(open(mp)); META[ds] = m; POOLS[ds] = {}
    for p in ("client", "aux"):
        df = pd.read_parquet(f"{DD}/{ds}/{p}.parquet")
        POOLS[ds][p] = (df[m["features"]].values.astype(np.float32), df["y"].values.astype(np.int64))
    yc = POOLS[ds]["client"][1]
    RARE[ds] = [c for c in range(len(m["classes"])) if PRIMARY_MIN_POOL <= (yc == c).sum() < RARE_MAX]
    SHIFT[ds] = [c for c in range(len(m["classes"])) if 0 < (yc == c).sum() < RARE_MAX]
    CALIB[ds] = json.load(open(f"{NB05}/calib_{ds}.json")); CENTRAL[ds] = np.load(f"{NB05}/central_{ds}.npz")["phi"]
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} aux={len(POOLS[ds]['aux'][1]):,} | attacked rare classes "
          f"{[m['classes'][c] for c in RARE[ds]]} | shifted in the mismatched pools {[m['classes'][c] for c in SHIFT[ds]]}")
print(f"planned: {len(META) * (N_SHADOW_TOTAL - N_SHADOW_NB05)} extra shadows, {len(META) * len(MM_FRACS) * N_SHADOW_MM} "
      f"shadows from shifted pools; budgets {BUDGETS}; defenses at {N_SHADOW_TOTAL} shadows {DEFS_BIG}")""")

code(r"""# ===== 2. Shadow clients: extra shadows (notebook 05's rule, continued), then shifted auxiliary pools (resumable) =====
def over_budget():
    return (time.time() - T_START) / 3600 > TIME_BUDGET_H

def shadow_blocks(X, y, C, clips, prefix, j0, n_have, n_target, label):
    # blocks of SHADOW_BLOCK partitions; partition j uses seed SHADOW_SEED0 + j and alpha SHADOW_ALPHAS[j % 4]
    global STOP
    have = n_have + sum(len(np.load(f)["n"]) for f in glob.glob(f"{OUT}/{prefix}_b*.npz")); b = 0; t0 = time.time()
    while have < n_target:
        if os.path.exists(f"{OUT}/{prefix}_b{b:03d}.npz"):
            b += 1; continue              # block already done (counted in have)
        if over_budget():
            STOP = True; return
        recs, meta_rows = [], dict(alpha=[], part=[], client=[])
        for j in range(j0 + b * SHADOW_BLOCK, j0 + (b + 1) * SHADOW_BLOCK):
            a = SHADOW_ALPHAS[j % len(SHADOW_ALPHAS)]
            rr, used, _, _ = run_split_eval(dirichlet_split(X, y, K, a, SHADOW_SEED0 + j), C, clips)
            recs += rr; meta_rows["alpha"] += [a] * len(rr); meta_rows["part"] += [j] * len(rr); meta_rows["client"] += used
        if recs:
            np.savez_compressed(f"{OUT}/{prefix}_b{b:03d}.npz", **stack_records(recs, meta_rows))
        have += len(recs); b += 1
        if b % 5 == 0 or have >= n_target:
            print(f"{label}: {have}/{n_target} ({(time.time() - t0) / 60:.1f} min)")

STOP = False; MM_COUNTS = []
for ds, m in META.items():
    if STOP: break
    Xa, ya = POOLS[ds]["aux"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
    f05 = glob.glob(f"{NB05}/{ds}_shadow_b*.npz")
    n05 = sum(len(np.load(f)["n"]) for f in f05); j0 = max(int(np.load(f)["part"].max()) for f in f05) + 1
    shadow_blocks(Xa, ya, C, clips, f"{ds}_shadow2", j0, n05, N_SHADOW_TOTAL, f"{ds} shadows (notebook 05 + extra)")
for f, tg in MM_TAGS.items():
    for ds, m in META.items():
        Xa, ya = POOLS[ds]["aux"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
        idx = downsample_classes(ya, SHIFT[ds], f, MM_SEED)
        for c in range(C):
            MM_COUNTS.append(dict(dataset=ds, pool=tg, cls=c, cls_name=m["classes"][c], shifted=c in SHIFT[ds],
                                  rows_full=int((ya == c).sum()), rows_shifted=int((ya[idx] == c).sum())))
        if not STOP:
            shadow_blocks(Xa[idx], ya[idx], C, clips, f"{ds}_{tg}_shadow", 0, 0, N_SHADOW_MM, f"{ds} shadows from pool {tg}")
MM_COUNTS = pd.DataFrame(MM_COUNTS); MM_COUNTS.to_csv(f"{OUT}/mm_pool_counts.csv", index=False)
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 3. Attacks: shadow budget curve, 7 defenses at the largest budget, shifted auxiliary pools =====
def tag(res, ds, setting, S, V):
    for key in ("R1", "R2", "R3", "SEL", "FID"):
        df = res[key]
        if len(df):
            df.insert(0, "victims", len(V["n"])); df.insert(0, "shadows", len(S["n"]))
            df.insert(0, "setting", setting); df.insert(0, "dataset", ds)
    return res

def t1_err(pred, truth):
    return np.abs(np.asarray(pred, float) - truth).mean(1)

ACC = {k: [] for k in ("R1", "R2", "R3", "SEL", "FID")}; TIMING, PAIR, CHECK = [], [], []
for ds, m in META.items():
    S = load_chunks(glob.glob(f"{NB05}/{ds}_shadow_b*.npz") + glob.glob(f"{OUT}/{ds}_shadow2_b*.npz"))
    V = load_chunks(glob.glob(f"{NB05}/{ds}_victim_*.npz"))
    if S is None or V is None:
        print(ds, "no clients, attacks skipped"); continue
    V["_pid"] = victim_pid(V)
    groups = {f"alpha{a}": V["alpha"] == a for a in VICTIM_ALPHAS}; groups["noniid"] = V["alpha"] < 100
    TV1 = targets(V, RARE[ds], THRESHOLDS)["T1"]
    preds_all = {}
    def run(setting, Ssub, defs):
        t0 = time.time(); Ssub["_pid"] = Ssub["part"].astype(np.int64)
        res = tag(defense_suite(Ssub, V, defs, CALIB[ds], RARE[ds], groups, THRESHOLDS, CV_FOLDS, noise_key=(ds,),
                                central=CENTRAL[ds]), ds, setting, Ssub, V)
        for k in ACC:
            ACC[k].append(res[k])
        for k, v in res["preds"].items():
            preds_all[f"{setting}__{k}"] = v
        TIMING.append(dict(dataset=ds, role=f"attacks {setting}", clients=len(defs), sec_median=np.nan,
                           sec_total=time.time() - t0, hours_per_1000=np.nan))
        print(f"{ds} {setting}: {len(Ssub['n'])} shadows, {len(V['n'])} victims, {len(defs)} defenses, {(time.time() - t0) / 60:.1f} min")
    def paired(kind, ds_, defense, a_set, b_set, ea, eb):
        for g, mask in groups.items():
            if mask.sum() >= 3:
                PAIR.append(dict(dataset=ds_, comparison=kind, defense=defense, setting_a=a_set, setting_b=b_set, group=g,
                                 **paired_report(ea[mask], eb[mask])))
    # 3a) budget curve (no defense); the largest budget also runs the defenses
    nS = len(S["n"])
    for B in BUDGETS:
        if B > nS:
            print(ds, f"only {nS} shadows: budget {B} skipped (run again to finish the clients)"); continue
        run(f"shadows{B}", first_clients(S, B), DEFS_BIG if B == N_SHADOW_TOTAL else ["none"])
    # 3b) largest budget vs notebook 05's budget, same victims (notebook 05's predictions for the defenses)
    big, ref = f"shadows{N_SHADOW_TOTAL}", f"shadows{N_SHADOW_NB05}"
    p05 = np.load(f"{NB05}/preds_def_{ds}.npz") if os.path.exists(f"{NB05}/preds_def_{ds}.npz") else None
    for d in DEFS_BIG:
        ka = f"{big}__{d}__adaptive__T1"
        if ka not in preds_all:
            continue
        if d == "none" and f"{ref}__none__adaptive__T1" in preds_all:
            eb = t1_err(preds_all[f"{ref}__none__adaptive__T1"], TV1)
        elif p05 is not None and f"{d}__adaptive__T1" in p05.files and len(p05[f"{d}__adaptive__T1"]) == len(TV1):
            eb = t1_err(p05[f"{d}__adaptive__T1"], TV1)
        else:
            continue
        paired("budget", ds, d, big, f"{ref} (notebook 05)" if d != "none" else ref, t1_err(preds_all[ka], TV1), eb)
    # 3c) built-in check: no defense at notebook 05's budget must equal notebook 05's row
    if os.path.exists(f"{NB05}/def_t1_proportions.csv") and f"{ref}__none__adaptive__T1" in preds_all:
        t05 = pd.read_csv(f"{NB05}/def_t1_proportions.csv")
        t05 = t05[(t05.dataset == ds) & (t05.defense == "none") & (t05.attacker == "adaptive")].set_index("group")
        e = t1_err(preds_all[f"{ref}__none__adaptive__T1"], TV1)
        for g, mask in groups.items():
            if g in t05.index:
                CHECK.append(dict(dataset=ds, group=g, err_here=float(e[mask].mean()), err_nb05=float(t05.loc[g, "err"]),
                                  abs_diff=abs(float(e[mask].mean()) - float(t05.loc[g, "err"]))))
        if p05 is not None and "none__adaptive__T1" in p05.files:
            CHECK.append(dict(dataset=ds, group="all predictions (T1)", err_here=np.nan, err_nb05=np.nan,
                              abs_diff=float(np.abs(preds_all[f"{ref}__none__adaptive__T1"] - p05["none__adaptive__T1"]).max())))
    # 3d) shifted auxiliary pools vs the same number of shadows from the full pool
    for f, tg in MM_TAGS.items():
        Smm = load_chunks(glob.glob(f"{OUT}/{ds}_{tg}_shadow_b*.npz"))
        if Smm is None or len(Smm["n"]) < N_SHADOW_MM:
            print(ds, f"pool {tg}: shadows incomplete, skipped"); continue
        n_mm = N_SHADOW_MM
        run(f"aux_{tg}", first_clients(Smm, n_mm), ["none"])
        if f"shadows{n_mm}__none__adaptive__T1" not in preds_all:
            run(f"shadows{n_mm}", first_clients(S, n_mm), ["none"])
        paired("aux_mismatch", ds, "none", f"aux_{tg}", f"shadows{n_mm}", t1_err(preds_all[f"aux_{tg}__none__adaptive__T1"], TV1),
               t1_err(preds_all[f"shadows{n_mm}__none__adaptive__T1"], TV1))
    np.savez_compressed(f"{OUT}/preds_abl_att_{ds}.npz", **preds_all)
    for role, pats in (("shadow extra", [f"{OUT}/{ds}_shadow2_b*.npz"]),
                       *[(f"shadow {tg}", [f"{OUT}/{ds}_{tg}_shadow_b*.npz"]) for tg in MM_TAGS.values()]):
        D = load_chunks(sum((glob.glob(p) for p in pats), []))
        if D is not None:
            tt = D["t_train"] + D["t_shap_own"]
            TIMING.append(dict(dataset=ds, role=role, clients=len(tt), sec_median=float(np.median(tt)), sec_total=float(tt.sum()),
                               hours_per_1000=1000 * float(np.median(tt)) / 3600))

cat = lambda x: pd.concat([d for d in x if len(d)], ignore_index=True) if any(len(d) for d in x) else pd.DataFrame()
R1, R2, R3, SEL, FID = (cat(ACC[k]) for k in ("R1", "R2", "R3", "SEL", "FID"))
TIMING, PAIR, CHECK = pd.DataFrame(TIMING), pd.DataFrame(PAIR), pd.DataFrame(CHECK)
if len(R2):
    R2["cls_name"] = [META[d]["classes"][c] for d, c in zip(R2.dataset, R2.cls)]
    R2["primary"] = (R2["ge"] == 20) & R2.group.isin([f"alpha{a}" for a in VICTIM_ALPHAS if a < 100])
    R2["p_holm_primary"] = np.nan          # Holm over the primary targets, per dataset, setting, defense and attacker
    for _, g in R2[R2.primary & R2.auc_p.notna()].groupby(["dataset", "setting", "defense", "attacker"]):
        R2.loc[g.index, "p_holm_primary"] = holm(g.auc_p.values)
# primary T2 at the largest budget next to notebook 05 (1,000 shadows), same targets
T2CMP = pd.DataFrame()
if len(R2) and os.path.exists(f"{NB05}/def_t2_presence.csv"):
    t05 = pd.read_csv(f"{NB05}/def_t2_presence.csv")
    t05 = t05[(t05.attacker == "adaptive") & t05.defense.isin(DEFS_BIG) & (t05["ge"] == 20) &
              t05.group.isin([f"alpha{a}" for a in VICTIM_ALPHAS if a < 100]) & t05.auc_p.notna()].copy()
    for _, g in t05.groupby(["dataset", "defense"]):         # same primary set and Holm family as notebook 05
        t05.loc[g.index, "p_holm_primary"] = holm(g.auc_p.values)
    mine = R2[(R2.setting == f"shadows{N_SHADOW_TOTAL}") & R2.primary]
    T2CMP = mine[["dataset", "defense", "group", "cls_name", "auc", "tpr_at_1fpr", "p_holm_primary"]].merge(
        t05[["dataset", "defense", "group", "cls_name", "auc", "tpr_at_1fpr", "p_holm_primary"]],
        on=["dataset", "defense", "group", "cls_name"], suffixes=("", "_nb05"))
if len(CHECK):
    print("built-in check vs notebook 05 (no defense, same budget): max |difference|", CHECK.abs_diff.max())
for name, df in (("abl_att_t1_proportions", R1), ("abl_att_t2_presence", R2), ("abl_att_t3_size", R3),
                 ("abl_att_cv_model_selection", SEL), ("abl_att_fidelity_per_federation", FID), ("abl_att_paired_t1", PAIR),
                 ("abl_att_t2_primary_vs_nb05", T2CMP), ("check_vs_nb05", CHECK), ("timing", TIMING)):
    df.to_csv(f"{OUT}/{name}.csv", index=False)""")

code(r"""# ===== 4. Summary, report and zip =====
def md_table(df):
    if df is None or len(df) == 0:
        return "(none)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v).replace("|", "/") for v in r.values) + " |")
    return "\n".join(out)

KEYS = ["dataset", "setting", "defense", "attacker"]
SUM = pd.DataFrame()
if len(R1):
    a1 = R1[R1.group == "noniid"][KEYS + ["shadows", "rel_reduction", "wilcoxon_p", "jsd"]].rename(
        columns={"rel_reduction": "T1_rel_red", "wilcoxon_p": "T1_p"})
    a2 = R2[R2.primary].groupby(KEYS).agg(T2_mean_auc=("auc", "mean"), T2_holm_sig=("p_holm_primary", lambda p: int((p < 0.05).sum())),
                                          T2_targets=("auc", "size")).reset_index()
    tp = R2[(R2.group == "noniid") & (R2["ge"] == 20)].groupby(KEYS).tpr_at_1fpr.mean().rename("T2_tpr_1fpr").reset_index()
    a3 = R3[R3.group == "noniid"][KEYS + ["rel_reduction"]].rename(columns={"rel_reduction": "T3_rel_red"})
    fd = FID[FID.alpha < 100].groupby(["dataset", "setting", "defense"]).agg(fid_clean_spearman=("clean_spearman", "mean")).reset_index()
    SUM = a1.merge(a2, on=KEYS, how="left").merge(tp, on=KEYS, how="left").merge(a3, on=KEYS, how="left") \
            .merge(fd, on=["dataset", "setting", "defense"], how="left")
    SUM["order"] = SUM.defense.map({d: i for i, d in enumerate(DEFS_BIG)})
    SUM["kind"] = (~SUM.setting.str.startswith("shadows")).astype(int)          # budget rows first, then shifted pools
    SUM = SUM.sort_values(["dataset", "order", "kind", "shadows", "setting"]).drop(columns=["order", "kind"])
    SUM.to_csv(f"{OUT}/abl_att_summary_noniid.csv", index=False)

lines = ["# Notebook 06b report (Step 6 ablation: attacker knowledge)", "",
         f"Run mode {RUN_MODE}; created {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}; total {(time.time() - T_START) / 60:.1f} min",
         f"Versions {VERSIONS}", f"K={K}; notebook 05 victims; budgets {BUDGETS}; defenses at {N_SHADOW_TOTAL}: {DEFS_BIG}; "
         f"shifted pools {MM_TAGS} ({N_SHADOW_MM} shadows each, seed {MM_SEED}); CV folds {CV_FOLDS}", ""]
if len(CHECK):
    lines += ["## Built-in check: no defense at notebook 05's budget", "", md_table(CHECK), ""]
if len(MM_COUNTS):
    lines += ["## Shifted auxiliary pools (rows per shifted class)", "", md_table(MM_COUNTS[MM_COUNTS.shifted]), ""]
if len(SUM):
    show = ["setting", "shadows", "T1_rel_red", "T1_p", "T2_mean_auc", "T2_holm_sig", "T2_targets", "T2_tpr_1fpr", "T3_rel_red",
            "fid_clean_spearman"]
    for ds in SUM.dataset.unique():
        lines += [f"## {ds}: non-IID victims (alpha 0.1, 0.5, 1.0), adaptive attacker", "",
                  md_table(SUM[SUM.dataset == ds][["defense"] + show].round(4)), ""]
if len(PAIR):
    lines += ["## Paired T1 tests (same victims; err = attack a, err_base = attack b; rel_reduction > 0: a is better)", "",
              md_table(PAIR[PAIR.group == "noniid"][["dataset", "comparison", "defense", "setting_a", "setting_b", "err", "err_base",
                                                       "rel_reduction", "wilcoxon_p", "n_victims"]].round(5)), ""]
lines += ["## Timing", "", md_table(TIMING.round(3)), ""]
open(f"{OUT}/nb06b_report.md", "w").write("\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step6b_nb06b_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("\n".join(lines[:80]))
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
