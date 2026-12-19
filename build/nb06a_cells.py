CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r"""# Paper 2, notebook 06a: Step 6 ablation, number of clients K

Does explanation leakage, and the cost of each defense, change with the size of the federation? Notebooks 04 and 05 used
K = 5 clients per federation. This notebook repeats the attack and the 28 defenses of notebook 05 at K = 10 and K = 20,
measures the federation's detection utility (accuracy, macro-F1) at K = 5, 10 and 20, and adds more top-k sizes.

- **Victims**: client pool, non-IID only (alpha 0.1, 0.5, 1.0), seeds 42, 1, 2, 3, 4, fresh partitions from 2 (as in
  notebooks 04 and 05). K = 10: 2 partitions per seed and alpha; K = 20: 1. About 300 victim clients per K and dataset.
- **Shadows**: auxiliary pool, 500 per K, alpha cycling 0.1, 0.5, 1.0, 100 (alpha unknown to the attacker), K known.
- **K = 5 reference**: notebook 05's first 500 shadows and its 300 non-IID victims (read from notebook 05's output, not
  trained again), so all three K use 500 shadows and the same attack code.
- **Defenses**: the 28 settings of notebook 05 with the same clip bounds (notebook 05's calibration), adaptive attacker.
  Noise is seeded per dataset, K, defense and role.
- **Transfer**: K = 5 shadows attacking K = 10 and K = 20 victims (attacker who assumes the wrong K), no defense.
- **Top-k sizes**: k = 1, 3, 5, 10, 20 (indices only and index-value pairs) at K = 5 with notebook 05's 1,000 shadows and
  350 victims. The k = 5 and k = 10 rows must equal notebook 05's (built-in check).
- **Utility**: each victim federation's detector (the n_k-weighted mean of its local models' probabilities, as in
  FedSHAP-IDS) on the test pool; K = 5 from 15 extra federations (partition 2, the same clients as notebook 05's) and a
  centralized model on all client-pool rows as reference. Explanation defenses never change the detector.

**Kaggle setup.** CPU, Internet not needed. Inputs: notebook 01's output and notebook 05's output (both required). Run time
about 7 h. If a run stops early, run this notebook again in a new Kaggle notebook with the earlier output added as an
extra input: finished clients are copied in and skipped. Download `/kaggle/working/step6a_nb06a_report.zip` and upload it.""")

code(r"""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_ablation_k"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "main")                  # "main" (Step 6) or "smoke" (quick code check)
DATASETS   = os.environ.get("FEDLEAK_DATASETS", "cic,edge,unsw").split(",")
K_BASE         = 5                    # notebooks 04 and 05
K_LIST         = [10, 20]             # new federation sizes
VICTIM_ALPHAS  = [0.1, 0.5, 1.0]      # non-IID (the alpha 100 control is in notebooks 04 and 05)
SHADOW_ALPHAS  = [0.1, 0.5, 1.0, 100.0]
PART_OFFSET    = 2                    # fresh partitions, as in notebooks 04 and 05
SHADOW_SEED0   = {10: 8_100_000, 20: 8_200_000}                          # notebook 05 (K = 5) used 8,000,000 + j
SHADOW_BLOCK_CLIENTS = 50             # about this many shadow clients per file
if RUN_MODE == "main":
    SEEDS, N_PART, N_SHADOW, CV_FOLDS = [42, 1, 2, 3, 4], {10: 2, 20: 1}, 500, 5
    N_SHADOW_TOPK, TEST_EVAL_N, CENTRAL_UTIL = 1000, 40_000, True       # 40,000 = the whole test pool of all 3 datasets
else:                                 # smoke: tiny run to test the code path (needs notebook 05's smoke output)
    SEEDS, N_PART, N_SHADOW, CV_FOLDS = [42], {10: 1, 20: 1}, 40, 3
    N_SHADOW_TOPK, TEST_EVAL_N, CENTRAL_UTIL = 40, 2000, True
TOPK_SET       = ["none"] + [f"topk_{t}_k{k}" for t in ("idx", "val") for k in (1, 3, 5, 10, 20)]
RARE_MAX, PRIMARY_MIN_POOL = 1500, 100   # attacked classes: the pre-registered primary rare classes of Step 4
THRESHOLDS     = (1, 20)
TIME_BUDGET_H  = 9.0                  # stop starting new client batches after this many hours (attacks, about 2 h, and report still run)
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
copied = 0
pats = ["*_K5util_*.npz", "central_util_*.json"] + [f"*_K{k}_victim_*.npz" for k in K_LIST] + [f"*_K{k}_shadow_b*.npz" for k in K_LIST]
for pat in pats:
    for f in glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_ablation_k", pat), recursive=True):
        dst = os.path.join(OUT, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst); copied += 1
print("files copied from an earlier run of this notebook:", copied)

META, POOLS, RARE, CALIB, CENTRAL, TEST = {}, {}, {}, {}, {}, {}
for ds in DATASETS:
    mp = f"{DD}/{ds}/meta.json"
    if not os.path.exists(mp) or not os.path.exists(f"{NB05}/calib_{ds}.json"):
        print(ds, "not found in notebook 01 or 05 output, skipped"); continue
    m = json.load(open(mp)); META[ds] = m; POOLS[ds] = {}
    for p in ("client", "aux", "test"):
        df = pd.read_parquet(f"{DD}/{ds}/{p}.parquet")
        POOLS[ds][p] = (df[m["features"]].values.astype(np.float32), df["y"].values.astype(np.int64))
    Xt, yt = POOLS[ds]["test"]
    if len(yt) > TEST_EVAL_N:
        idx = np.sort(np.random.RandomState(0).choice(len(yt), TEST_EVAL_N, replace=False)); Xt, yt = Xt[idx], yt[idx]
    TEST[ds] = (Xt, yt)
    yc = POOLS[ds]["client"][1]
    RARE[ds] = [c for c in range(len(m["classes"])) if PRIMARY_MIN_POOL <= (yc == c).sum() < RARE_MAX]
    CALIB[ds] = json.load(open(f"{NB05}/calib_{ds}.json")); CENTRAL[ds] = np.load(f"{NB05}/central_{ds}.npz")["phi"]
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} client={len(yc):,} aux={len(POOLS[ds]['aux'][1]):,} "
          f"test rows for utility={len(yt):,} | attacked rare classes {[m['classes'][c] for c in RARE[ds]]} | "
          f"clip bounds from notebook 05 { {k: round(v, 3) for k, v in CALIB[ds]['C_rec'].items()} }")
DEFS = defense_names()
n_vict = {k: len(META) * len(SEEDS) * k * N_PART[k] * len(VICTIM_ALPHAS) for k in K_LIST}
print(f"planned: victims {n_vict}, shadows {len(META) * N_SHADOW} per K, K=5 utility federations "
      f"{len(META) * len(SEEDS) * len(VICTIM_ALPHAS)}, {len(DEFS)} defense settings")""")

code(r"""# ===== 2. Victim federations: K = 5 utility check, then K = 10 and 20 (client pool; resumable) =====
def over_budget():
    return (time.time() - T_START) / 3600 > TIME_BUDGET_H

def run_federation(X, y, K, a, seed, C, clips, ds, path, extra):
    recs, used, skipped, ev = run_split_eval(dirichlet_split(X, y, K, a, seed), C, clips, *TEST[ds])
    if recs:
        n = len(recs)
        meta = dict(alpha=[a] * n, seed=[extra["seed"]] * n, part=[extra["part"]] * n, client=used, K=[K] * n,
                    clients_used=[n] * n, **{f"u_{k}": [float(v)] * n for k, v in ev.items()})
        np.savez_compressed(path, **stack_records(recs, meta))
    return skipped

STOP = False
plan = [(K_BASE, a, s, PART_OFFSET) for a in VICTIM_ALPHAS for s in SEEDS] + \
       [(K, a, s, r) for K in K_LIST for a in VICTIM_ALPHAS for s in SEEDS for r in range(PART_OFFSET, PART_OFFSET + N_PART[K])]
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
    t_ds = time.time(); done = 0
    for K, a, s, r in plan:
        tag = "K5util" if K == K_BASE else f"K{K}_victim"
        f = f"{OUT}/{ds}_{tag}_a{a}_s{s}_p{r}.npz"
        if os.path.exists(f):
            continue
        if over_budget():
            STOP = True; break
        skipped = run_federation(Xc, yc, K, a, s + 1_000_003 * r, C, clips, ds, f, dict(seed=s, part=r))
        done += 1
        if skipped:
            print(f"{ds} K={K} alpha={a} seed={s} part={r}: skipped {skipped}")
    print(f"{ds} victim federations: {done} new ({(time.time() - t_ds) / 60:.1f} min)")
    if STOP: break
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 3. Shadow clients for K = 10 and 20 (aux pool; resumable, about 50 clients per file) =====
for K in K_LIST:
    for ds, m in META.items():
        if STOP: break
        Xa, ya = POOLS[ds]["aux"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
        files = sorted(glob.glob(f"{OUT}/{ds}_K{K}_shadow_b*.npz"))
        have = sum(len(np.load(f)["n"]) for f in files); b = 0; t_ds = time.time()
        per_block = max(1, SHADOW_BLOCK_CLIENTS // K)
        while have < N_SHADOW:
            if os.path.exists(f"{OUT}/{ds}_K{K}_shadow_b{b:03d}.npz"):
                b += 1; continue          # block already done (counted in have)
            if over_budget():
                STOP = True; break
            recs, meta_rows = [], dict(alpha=[], part=[], client=[])
            for j in range(b * per_block, (b + 1) * per_block):
                a = SHADOW_ALPHAS[j % len(SHADOW_ALPHAS)]
                rr, used, _, _ = run_split_eval(dirichlet_split(Xa, ya, K, a, SHADOW_SEED0[K] + j), C, clips)
                recs += rr; meta_rows["alpha"] += [a] * len(rr); meta_rows["part"] += [j] * len(rr); meta_rows["client"] += used
            if recs:
                meta_rows["K"] = [K] * len(recs)
                np.savez_compressed(f"{OUT}/{ds}_K{K}_shadow_b{b:03d}.npz", **stack_records(recs, meta_rows))
            have += len(recs); b += 1
            if b % 4 == 0 or have >= N_SHADOW:
                print(f"{ds} K={K} shadows: {have}/{N_SHADOW} ({(time.time() - t_ds) / 60:.1f} min)")
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 4. Checks against notebook 05; centralized utility reference =====
CHECK = []
for ds in META:
    for f in sorted(glob.glob(f"{OUT}/{ds}_K5util_*.npz")):
        g = f"{NB05}/{os.path.basename(f).replace('_K5util_', '_victim_')}"
        if os.path.exists(g):
            a, b = np.load(f), np.load(g)
            same_n = len(a["n"]) == len(b["n"]) and np.array_equal(a["n"], b["n"])
            CHECK.append(dict(dataset=ds, file=os.path.basename(f), clients=len(a["n"]), same_n=bool(same_n),
                              max_abs_phi_diff=float(np.abs(a["phi_own"] - b["phi_own"]).max()) if same_n else np.nan))
CHECK = pd.DataFrame(CHECK)
if len(CHECK):
    print("K=5 utility federations vs notebook 05 victims:", len(CHECK), "files,", int(CHECK.clients.sum()), "clients | "
          "all sizes equal:", bool(CHECK.same_n.all()), "| max |phi diff|:", CHECK.max_abs_phi_diff.max())
UTIL_CEN = {}
for ds, m in META.items():
    f = f"{OUT}/central_util_{ds}.json"
    if not os.path.exists(f) and CENTRAL_UTIL and not STOP:
        t0 = time.time(); Xc, yc = POOLS[ds]["client"]
        Xa_, Xv_, ya_, yv_ = local_split(Xc, yc, seed=42)
        mdl = train_lgb(Xa_, ya_, Xv_, yv_, class_weight=CW)
        ev = evaluate(TEST[ds][1], safe_proba(mdl, TEST[ds][0], len(m["classes"])))
        json.dump(dict({k: float(v) for k, v in ev.items()}, minutes=(time.time() - t0) / 60), open(f, "w"), indent=1)
    if os.path.exists(f):
        UTIL_CEN[ds] = json.load(open(f))
        print(ds, "centralized detector on the test pool:", {k: round(v, 4) for k, v in UTIL_CEN[ds].items()})""")

code(r"""# ===== 5. Attacks: 28 defenses at K = 5, 10, 20 (500 shadows each); transfer; top-k sizes =====
def subset(D, mask):
    return {k: v[mask] for k, v in D.items()}

def tag(res, ds, setting, S, V):
    for key in ("R1", "R2", "R3", "SEL", "FID"):
        df = res[key]
        if len(df):
            df.insert(0, "victims", len(V["n"])); df.insert(0, "shadows", len(S["n"]))
            df.insert(0, "setting", setting); df.insert(0, "dataset", ds)
    return res

ACC = {k: [] for k in ("R1", "R2", "R3", "SEL", "FID")}; TIMING = []
for ds, m in META.items():
    S5all = load_chunks(glob.glob(f"{NB05}/{ds}_shadow_b*.npz")); V5all = load_chunks(glob.glob(f"{NB05}/{ds}_victim_*.npz"))
    if S5all is None or V5all is None or len(S5all["n"]) < max(N_SHADOW, N_SHADOW_TOPK):
        print(ds, "notebook 05 clients incomplete, attacks skipped"); continue
    SH, VI = {}, {}
    SH[K_BASE] = first_clients(S5all, N_SHADOW); VI[K_BASE] = subset(V5all, V5all["alpha"] < 100)
    for K in K_LIST:
        S = load_chunks(glob.glob(f"{OUT}/{ds}_K{K}_shadow_b*.npz")); V = load_chunks(glob.glob(f"{OUT}/{ds}_K{K}_victim_*.npz"))
        n_plan = len(SEEDS) * K * N_PART[K] * len(VICTIM_ALPHAS)
        if S is None or V is None or len(S["n"]) < N_SHADOW or len(V["n"]) < 0.9 * n_plan:
            print(ds, f"K={K} clients incomplete, its attacks skipped (run again to finish the clients)"); continue
        SH[K], VI[K] = first_clients(S, N_SHADOW), V
    for K in SH:
        SH[K]["_pid"] = SH[K]["part"].astype(np.int64); VI[K]["_pid"] = victim_pid(VI[K])
    preds_all = {}
    def run(setting, S, V, defs, noise_key, alphas):
        t0 = time.time()
        groups = {f"alpha{a}": V["alpha"] == a for a in alphas}; groups["noniid"] = V["alpha"] < 100
        res = tag(defense_suite(S, V, defs, CALIB[ds], RARE[ds], groups, THRESHOLDS, CV_FOLDS, noise_key=noise_key,
                                central=CENTRAL[ds]), ds, setting, S, V)
        for k in ACC:
            ACC[k].append(res[k])
        for k, v in res["preds"].items():
            preds_all[f"{setting}__{k}"] = v
        for k in ("alpha", "seed", "part", "client"):
            preds_all[f"{setting}__victim_{k}"] = np.asarray(V[k])
        TIMING.append(dict(dataset=ds, role=f"attacks {setting}", clients=len(defs), sec_median=np.nan,
                           sec_total=time.time() - t0, hours_per_1000=np.nan))
        print(f"{ds} {setting}: {len(S['n'])} shadows, {len(V['n'])} victims, {len(defs)} defenses, {(time.time() - t0) / 60:.1f} min")
    for K in sorted(SH):
        run(f"K{K}", SH[K], VI[K], DEFS, (ds, f"K{K}"), VICTIM_ALPHAS)
    for K in K_LIST:
        if K in VI:
            run(f"K{K}_shadowsK5", SH[K_BASE], VI[K], ["none"], (ds, f"K{K}_shadowsK5"), VICTIM_ALPHAS)
    S1000 = first_clients(S5all, N_SHADOW_TOPK); S1000["_pid"] = S1000["part"].astype(np.int64)
    V5all["_pid"] = victim_pid(V5all)
    run("K5_topk", S1000, V5all, TOPK_SET, (ds,), sorted(set(V5all["alpha"].tolist())))
    np.savez_compressed(f"{OUT}/preds_abl_k_{ds}.npz", **preds_all)
    for K in K_LIST:
        for role, pat in (("victim", f"{ds}_K{K}_victim_*.npz"), ("shadow", f"{ds}_K{K}_shadow_b*.npz")):
            D = load_chunks(glob.glob(f"{OUT}/{pat}"))
            if D is not None:
                tt = D["t_train"] + D["t_shap_own"]
                TIMING.append(dict(dataset=ds, role=f"K{K} {role}", clients=len(tt), sec_median=float(np.median(tt)),
                                   sec_total=float(tt.sum()), hours_per_1000=1000 * float(np.median(tt)) / 3600))

cat = lambda x: pd.concat([d for d in x if len(d)], ignore_index=True) if any(len(d) for d in x) else pd.DataFrame()
R1, R2, R3, SEL, FID = (cat(ACC[k]) for k in ("R1", "R2", "R3", "SEL", "FID"))
TIMING = pd.DataFrame(TIMING)
if len(R2):
    R2["cls_name"] = [META[d]["classes"][c] for d, c in zip(R2.dataset, R2.cls)]
    R2["primary"] = (R2["ge"] == 20) & R2.group.isin([f"alpha{a}" for a in VICTIM_ALPHAS])
    R2["p_holm_primary"] = np.nan          # Holm over the primary targets, per dataset, setting, defense and attacker
    for _, g in R2[R2.primary & R2.auc_p.notna()].groupby(["dataset", "setting", "defense", "attacker"]):
        R2.loc[g.index, "p_holm_primary"] = holm(g.auc_p.values)

# utility per victim federation (one row per federation)
UT = []
for ds in META:
    for f in sorted(glob.glob(f"{OUT}/{ds}_K5util_*.npz")) + sorted(glob.glob(f"{OUT}/{ds}_K*_victim_*.npz")):
        D = np.load(f)
        UT.append(dict(dataset=ds, K=int(D["K"][0]), alpha=float(D["alpha"][0]), seed=int(D["seed"][0]), part=int(D["part"][0]),
                       clients_used=int(D["clients_used"][0]), **{k[2:]: float(D[k][0]) for k in D.files if k.startswith("u_")}))
UT = pd.DataFrame(UT)

# top-k: the k = 5 and 10 rows (and none) use notebook 05's shadows, victims, seeds and noise key, so they must equal its rows
TOPK_CHECK = pd.DataFrame()
if len(R1) and os.path.exists(f"{NB05}/def_t1_proportions.csv"):
    t05 = pd.read_csv(f"{NB05}/def_t1_proportions.csv")
    t05 = t05[t05.attacker == "adaptive"][["dataset", "defense", "group", "err", "rel_reduction"]]
    mine = R1[R1.setting == "K5_topk"][["dataset", "defense", "group", "err", "rel_reduction"]]
    TOPK_CHECK = mine.merge(t05, on=["dataset", "defense", "group"], suffixes=("", "_nb05"))
    TOPK_CHECK["abs_diff_err"] = (TOPK_CHECK.err - TOPK_CHECK.err_nb05).abs()
    print("top-k rows also in notebook 05:", len(TOPK_CHECK), "| max |err difference|:",
          TOPK_CHECK.abs_diff_err.max() if len(TOPK_CHECK) else "n/a")
for name, df in (("abl_k_t1_proportions", R1), ("abl_k_t2_presence", R2), ("abl_k_t3_size", R3), ("abl_k_cv_model_selection", SEL),
                 ("abl_k_fidelity_per_federation", FID), ("abl_k_utility_per_federation", UT), ("timing", TIMING),
                 ("check_vs_nb05", CHECK), ("topk_check_vs_nb05", TOPK_CHECK)):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
json.dump(dict(utility_central=UTIL_CEN, calib_from_nb05=CALIB), open(f"{OUT}/refs.json", "w"), indent=1)""")

code(r"""# ===== 6. Summary, report and zip =====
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
    a1 = R1[R1.group == "noniid"][KEYS + ["rel_reduction", "wilcoxon_p", "jsd", "jsd_base", "shadows", "victims"]].rename(
        columns={"rel_reduction": "T1_rel_red", "wilcoxon_p": "T1_p"})
    a2 = R2[R2.primary].groupby(KEYS).agg(T2_mean_auc=("auc", "mean"), T2_holm_sig=("p_holm_primary", lambda p: int((p < 0.05).sum())),
                                          T2_targets=("auc", "size")).reset_index()
    tp = R2[(R2.group == "noniid") & (R2["ge"] == 20)].groupby(KEYS).tpr_at_1fpr.mean().rename("T2_tpr_1fpr").reset_index()
    a3 = R3[R3.group == "noniid"][KEYS + ["rel_reduction", "median_ape_n"]].rename(columns={"rel_reduction": "T3_rel_red", "median_ape_n": "T3_mape"})
    fd = FID[FID.alpha < 100].groupby(["dataset", "setting", "defense"]).agg(fid_clean_spearman=("clean_spearman", "mean"),
                                                                             fid_cen_spearman=("cen_spearman", "mean")).reset_index()
    SUM = a1.merge(a2, on=KEYS, how="left").merge(tp, on=KEYS, how="left").merge(a3, on=KEYS, how="left") \
            .merge(fd, on=["dataset", "setting", "defense"], how="left")
    order = {d: i for i, d in enumerate(DEFS + [t for t in TOPK_SET if t not in DEFS])}
    SUM["order"] = SUM.defense.map(order)
    st_order = {s: i for i, s in enumerate([f"K{k}" for k in [K_BASE] + K_LIST] + [f"K{k}_shadowsK5" for k in K_LIST] + ["K5_topk"])}
    SUM["st_order"] = SUM.setting.map(st_order)
    SUM = SUM.sort_values(["dataset", "st_order", "order"]).drop(columns=["order", "st_order"])
    SUM.to_csv(f"{OUT}/abl_k_summary_noniid.csv", index=False)
USUM = pd.DataFrame()
if len(UT):
    USUM = UT.groupby(["dataset", "K", "alpha"]).agg(federations=("acc", "size"), clients_used=("clients_used", "mean"),
                                                     acc=("acc", "mean"), acc_sd=("acc", "std"), f1_macro=("f1_macro", "mean"),
                                                     f1_macro_sd=("f1_macro", "std"), auc_macro=("auc_macro", "mean")).reset_index()
    USUM.to_csv(f"{OUT}/abl_k_utility_summary.csv", index=False)

lines = ["# Notebook 06a report (Step 6 ablation: number of clients K)", "",
         f"Run mode {RUN_MODE}; created {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}; total {(time.time() - T_START) / 60:.1f} min",
         f"Versions {VERSIONS}", f"K {K_BASE} (notebook 05 clients) and {K_LIST}; victim alphas {VICTIM_ALPHAS}, partitions {N_PART}, "
         f"offset {PART_OFFSET}, seeds {SEEDS}; shadows {N_SHADOW} per K; CV folds {CV_FOLDS}; top-k run with {N_SHADOW_TOPK} shadows", ""]
if len(CHECK):
    lines += ["## K = 5 utility federations vs notebook 05 victims", "", f"{len(CHECK)} files, {int(CHECK.clients.sum())} clients; all sizes "
              f"equal: {bool(CHECK.same_n.all())}; max abs phi difference: {CHECK.max_abs_phi_diff.max()}", ""]
if len(TOPK_CHECK):
    lines += ["## Top-k rows that repeat notebook 05", "", f"{len(TOPK_CHECK)} rows; max abs T1 error difference: {TOPK_CHECK.abs_diff_err.max()}", ""]
if len(USUM):
    lines += ["## Detection utility of the federated detector (test pool)", "", md_table(USUM.round(4)), "",
              "Centralized detector (all client-pool rows): " + "; ".join(f"{d} acc {v['acc']:.4f}, macro-F1 {v['f1_macro']:.4f}"
                                                                         for d, v in UTIL_CEN.items()), ""]
if len(SUM):
    show = ["defense", "T1_rel_red", "T1_p", "T2_mean_auc", "T2_holm_sig", "T2_targets", "T2_tpr_1fpr", "T3_rel_red",
            "fid_clean_spearman", "fid_cen_spearman"]
    for ds in SUM.dataset.unique():
        for st in SUM[SUM.dataset == ds].setting.unique():
            sub = SUM[(SUM.dataset == ds) & (SUM.setting == st)]
            lines += [f"## {ds}, {st}: {int(sub.shadows.iloc[0])} shadows, {int(sub.victims.iloc[0])} victims (rows: non-IID victims)", "",
                      md_table(sub[show].round(4)), ""]
lines += ["## Timing", "", md_table(TIMING.round(3)), ""]
open(f"{OUT}/nb06a_report.md", "w").write("\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step6a_nb06a_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("\n".join(lines[:80]))
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
