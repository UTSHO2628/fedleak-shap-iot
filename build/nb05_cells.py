CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r"""# Paper 2, notebook 05: Step 5 defenses

Explanation-only sharing (S2): each client uploads a **transformed** phi_k, and an **adaptive attacker** that knows the
defense and its parameters trains its meta-models on shadow clients that went through the same defense.

- **Clients**: the same 350 victims and 1,000 shadows per dataset as notebook 04 (same partitions and seeds; the client
  code is the same, so phi_k is identical). They are trained again because record-level DP needs the per-record SHAP
  vectors, which notebook 04 did not keep. Each client also stores its per-record clipped means.
- **Defenses (28 settings)**: scale withheld (`shape`); rank only; top-k indices (k = 5, 10); top-k values (k = 5, 10);
  quantisation to 8, 4, 2, 1 bits; secure aggregation (`secagg`, the server sees only each federation's mean);
  record-level DP of the averaging step (`dp_rec`, clip bound at the 50th or 90th percentile of per-record norms, clip
  only and epsilon 0.1, 0.3, 1, 3, 10); upload-level DP (`dp_up`, epsilon 1, 10, 100, 1000). Clip bounds come from
  calibration clients on the auxiliary pool. Noise is Laplace.
- **Attacks**: T1 class mix, T2 presence of the pre-registered rare classes (at least 1 and at least 20 records), T3
  size, meta-models chosen by 5-fold CV on the defended shadows. For the DP settings the non-adaptive attacker (models
  trained on clean shadows) is also reported.
- **Fidelity**: per victim federation, the server's global explanation from the defended uploads vs the undefended one
  and vs a centralized reference (one model on all client data). Spearman, Kendall, Jaccard@5/10, top-1.
- The detector itself is never changed by these defenses, so detection accuracy is unchanged.

**Kaggle setup.** CPU, Internet not needed. Input: notebook 01's output (required) and notebook 04's output (optional:
then this notebook checks that its clients match notebook 04 exactly). Run time about 7 h. If a run stops early, run this
notebook again in a new Kaggle notebook with the earlier output added as an extra input: finished clients are copied in
and skipped. Download `/kaggle/working/step5_nb05_report.zip` and upload it.""")

code(r"""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_defense"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "main")                  # "main" (Step 5) or "smoke" (quick code check)
DATASETS   = os.environ.get("FEDLEAK_DATASETS", "cic,edge,unsw").split(",")
K              = 5
VICTIM_ALPHAS  = [0.1, 0.5, 1.0, 100.0]
SHADOW_ALPHAS  = [0.1, 0.5, 1.0, 100.0]
PART_OFFSET    = 2                    # same victims as notebook 04 (partitions 2, 3, ...)
if RUN_MODE == "main":
    SEEDS, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42, 1, 2, 3, 4], 1000, 10, 5
    N_PART = {0.1: 4, 0.5: 4, 1.0: 4, 100.0: 2}
    N_CALIB_PARTS, CENTRAL_ROWS = 5, 2000
else:                                 # smoke: tiny run to test the code path
    SEEDS, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42], 40, 2, 3
    N_PART = {0.1: 1, 0.5: 1, 1.0: 1, 100.0: 1}
    N_CALIB_PARTS, CENTRAL_ROWS = 2, 300
RARE_MAX, PRIMARY_MIN_POOL = 1500, 100   # attacked classes: the pre-registered primary rare classes of Step 4
THRESHOLDS     = (1, 20)
CLIP_QS        = (0.5, 0.9)           # record-level clip bounds: these quantiles of per-record L1 norms (calibration clients)
EPS_REC        = (0.1, 0.3, 1, 3, 10)
EPS_UP         = (1, 10, 100, 1000)
TIME_BUDGET_H  = 10.0                 # stop starting new client batches after this many hours (attacks and report still run)
os.makedirs(OUT, exist_ok=True)""")

code("%%CORE%%")

code(r"""# ===== 1. Load notebook-01 pools; pick up files of an earlier run of this notebook =====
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
copied = 0
for pat in ("*_victim_*.npz", "*_shadow_b*.npz", "calib_*.json", "central_*.npz"):
    for f in glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_defense", pat), recursive=True):
        dst = os.path.join(OUT, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst); copied += 1
print("files copied from an earlier run of this notebook:", copied)
NB04_DIRS = sorted({os.path.dirname(f) for f in glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_main", "*_victim_*.npz"), recursive=True)})
print("notebook 04 output found:", NB04_DIRS[0] if NB04_DIRS else "no (consistency check skipped)")

META, POOLS, RARE = {}, {}, {}
for ds in DATASETS:
    mp = f"{DD}/{ds}/meta.json"
    if not os.path.exists(mp):
        print(ds, "not found, skipped"); continue
    m = json.load(open(mp)); META[ds] = m; POOLS[ds] = {}
    for p in ("client", "aux"):
        df = pd.read_parquet(f"{DD}/{ds}/{p}.parquet")
        POOLS[ds][p] = (df[m["features"]].values.astype(np.float32), df["y"].values.astype(np.int64))
    yc = POOLS[ds]["client"][1]
    RARE[ds] = [c for c in range(len(m["classes"])) if PRIMARY_MIN_POOL <= (yc == c).sum() < RARE_MAX]
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} client={len(yc):,} aux={len(POOLS[ds]['aux'][1]):,} | "
          f"attacked rare classes {[m['classes'][c] for c in RARE[ds]]}")
DEFS = defense_names(EPS_REC, EPS_UP, tuple(f"q{int(round(100 * q))}" for q in CLIP_QS))
n_vict = len(META) * len(SEEDS) * K * sum(N_PART[a] for a in VICTIM_ALPHAS)
print(f"planned: {n_vict} victims and {len(META) * N_SHADOW} shadows, {len(DEFS)} defense settings")""")

code(r"""# ===== 2. Public clip bounds from calibration clients (auxiliary pool) =====
CALIB = {}
for ds, m in META.items():
    f = f"{OUT}/calib_{ds}.json"
    if os.path.exists(f):
        CALIB[ds] = json.load(open(f))
    else:
        t0 = time.time(); Xa, ya = POOLS[ds]["aux"]
        CALIB[ds] = calibrate_clips(Xa, ya, len(m["classes"]), K, SHADOW_ALPHAS, N_CALIB_PARTS, 9_000_000, CLIP_QS)
        CALIB[ds]["minutes"] = (time.time() - t0) / 60
        json.dump(CALIB[ds], open(f, "w"), indent=1)
    print(ds, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in CALIB[ds].items() if k != "C_rec"},
          "| C_rec", {k: round(v, 4) for k, v in CALIB[ds]["C_rec"].items()})""")

code(r"""# ===== 3. Victim clients (client pool; same partitions as notebook 04; resumable) =====
def over_budget():
    return (time.time() - T_START) / 3600 > TIME_BUDGET_H

STOP = False
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
    t_ds = time.time(); done = 0
    for a in VICTIM_ALPHAS:
        for s in SEEDS:
            for r in range(PART_OFFSET, PART_OFFSET + N_PART[a]):
                f = f"{OUT}/{ds}_victim_a{a}_s{s}_p{r}.npz"
                if os.path.exists(f):
                    continue
                if over_budget():
                    STOP = True; break
                recs, used, skipped = run_split_dp(dirichlet_split(Xc, yc, K, a, s + 1_000_003 * r), C, clips)
                if recs:
                    np.savez_compressed(f, **stack_records(recs, dict(alpha=[a] * len(recs), seed=[s] * len(recs),
                                                                     part=[r] * len(recs), client=used)))
                done += 1
                if skipped:
                    print(f"{ds} alpha={a} seed={s} part={r}: skipped {skipped}")
            if STOP: break
        if STOP: break
    print(f"{ds} victims: {done} new partitions ({(time.time() - t_ds) / 60:.1f} min)")
    if STOP: break
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 4. Shadow clients (aux pool; same partitions as notebook 04; resumable, one file per 10 partitions) =====
for ds, m in META.items():
    if STOP: break
    Xa, ya = POOLS[ds]["aux"]; C = len(m["classes"]); clips = list(CALIB[ds]["C_rec"].values())
    files = sorted(glob.glob(f"{OUT}/{ds}_shadow_b*.npz"))
    have = sum(len(np.load(f)["n"]) for f in files); b = 0; t_ds = time.time()
    while have < N_SHADOW:
        if os.path.exists(f"{OUT}/{ds}_shadow_b{b:03d}.npz"):
            b += 1; continue              # block already done (counted in have)
        if over_budget():
            STOP = True; break
        recs, meta_rows = [], dict(alpha=[], part=[], client=[])
        for j in range(b * SHADOW_BLOCK, (b + 1) * SHADOW_BLOCK):
            a = SHADOW_ALPHAS[j % len(SHADOW_ALPHAS)]
            rr, used, _ = run_split_dp(dirichlet_split(Xa, ya, K, a, 8_000_000 + j), C, clips)
            recs += rr; meta_rows["alpha"] += [a] * len(rr); meta_rows["part"] += [j] * len(rr); meta_rows["client"] += used
        if recs:
            np.savez_compressed(f"{OUT}/{ds}_shadow_b{b:03d}.npz", **stack_records(recs, meta_rows))
        have += len(recs); b += 1
        if b % 5 == 0 or have >= N_SHADOW:
            print(f"{ds} shadows: {have}/{N_SHADOW} ({(time.time() - t_ds) / 60:.1f} min)")
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 5. Checks: same clients as notebook 04; centralized reference explanation =====
CHECK = []
for ds in META:
    for f in sorted(glob.glob(f"{OUT}/{ds}_victim_*.npz")) + sorted(glob.glob(f"{OUT}/{ds}_shadow_b*.npz")):
        for d4 in NB04_DIRS:
            g = os.path.join(d4, os.path.basename(f))
            if os.path.exists(g):
                a, b = np.load(f), np.load(g)
                same_n = len(a["n"]) == len(b["n"]) and np.array_equal(a["n"], b["n"])
                CHECK.append(dict(dataset=ds, file=os.path.basename(f), clients=len(a["n"]), same_n=bool(same_n),
                                  max_abs_phi_diff=float(np.abs(a["phi_own"] - b["phi_own"]).max()) if same_n else np.nan))
                break
CHECK = pd.DataFrame(CHECK)
if len(CHECK):
    print("compared with notebook 04:", len(CHECK), "files,", int(CHECK.clients.sum()), "clients | all sizes equal:",
          bool(CHECK.same_n.all()), "| max |phi diff|:", CHECK.max_abs_phi_diff.max())
CENTRAL = {}
for ds, m in META.items():
    f = f"{OUT}/central_{ds}.npz"
    if not os.path.exists(f):
        t0 = time.time(); Xc, yc = POOLS[ds]["client"]
        np.savez_compressed(f, phi=central_phi(Xc, yc, len(m["classes"]), CENTRAL_ROWS), minutes=(time.time() - t0) / 60)
    CENTRAL[ds] = np.load(f)["phi"]
    print(ds, "centralized reference ready; top-5 features:", [m["features"][i] for i in np.argsort(-CENTRAL[ds])[:5]])""")

code(r"""# ===== 6. Defenses: adaptive attacker (and non-adaptive for DP), fidelity =====
def subset(D, mask):
    return {k: v[mask] for k, v in D.items()}

R1, R2, R3, SEL, FID, TIMING = [], [], [], [], [], []
for ds, m in META.items():
    S = load_chunks(glob.glob(f"{OUT}/{ds}_shadow_b*.npz")); V = load_chunks(glob.glob(f"{OUT}/{ds}_victim_*.npz"))
    n_v_plan = len(SEEDS) * K * sum(N_PART[a] for a in VICTIM_ALPHAS)
    if S is None or V is None or len(S["n"]) < N_SHADOW or len(V["n"]) < 0.9 * n_v_plan:
        print(ds, "incomplete, attacks skipped (run again to finish the clients)"); continue
    S = subset(S, np.arange(len(S["n"])) < N_SHADOW)
    S["_pid"] = S["part"].astype(np.int64)
    V["_pid"] = np.round(V["alpha"] * 1000).astype(np.int64) * 10**6 + V["seed"].astype(np.int64) * 100 + V["part"].astype(np.int64)
    groups = {f"alpha{a}": V["alpha"] == a for a in VICTIM_ALPHAS}; groups["noniid"] = V["alpha"] < 100
    t0 = time.time(); preds_all = {}; clean_models = None
    for name in DEFS:
        PS = defend(S, name, CALIB[ds], noise_rng(ds, name, "shadow"))
        PV = defend(V, name, CALIB[ds], noise_rng(ds, name, "victim"))
        runs = [("adaptive", attack_matrix(defended_features(PS, name), defended_features(PV, name), S, V, RARE[ds], groups,
                                           THRESHOLDS, CV_FOLDS, seed=0))]
        if name == "none":
            clean_models = runs[0][1][5]
        if name.startswith("dp_"):
            runs.append(("non-adaptive", attack_matrix(None, _shape_scale(PV), S, V, RARE[ds], groups, THRESHOLDS,
                                                       CV_FOLDS, seed=0, models=clean_models)))
        for attacker, (r1, r2, r3, sel, preds, fitted, prior) in runs:
            for df in (r1, r2, r3, sel):
                if len(df):
                    df.insert(0, "attacker", attacker); df.insert(0, "defense", name); df.insert(0, "dataset", ds)
            R1.append(r1); R2.append(r2); R3.append(r3); SEL.append(sel)
            for t, v in preds.items():
                preds_all[f"{name}__{attacker}__{t}"] = v
        for t, v in prior.items():
            preds_all[f"prior__{t}"] = v
        # fidelity: one global explanation per victim federation, from the defended uploads
        for pid in np.unique(V["_pid"]):
            sel_v = V["_pid"] == pid
            agg = aggregate_release(PV[sel_v], name)
            clean = aggregate_release(np.asarray(V["phi_own"], float)[sel_v], "none")
            FID.append(dict(dataset=ds, defense=name, alpha=float(V["alpha"][sel_v][0]), pid=int(pid), clients=int(sel_v.sum()),
                            **fidelity(agg, clean, "clean_"), **fidelity(agg, CENTRAL[ds], "cen_")))
    np.savez_compressed(f"{OUT}/preds_def_{ds}.npz", **{k.replace("|", "_"): v for k, v in preds_all.items()})
    for name_, D in (("victim", V), ("shadow", S)):
        tt = D["t_train"] + D["t_shap_own"]
        TIMING.append(dict(dataset=ds, role=name_, clients=len(tt), sec_median=float(np.median(tt)), sec_total=float(tt.sum()),
                           hours_per_1000=1000 * float(np.median(tt)) / 3600))
    TIMING.append(dict(dataset=ds, role="attacks_and_fidelity", clients=len(DEFS), sec_median=np.nan,
                       sec_total=time.time() - t0, hours_per_1000=np.nan))
    print(f"===== {ds}: {len(V['n'])} victims, {len(S['n'])} shadows, {len(DEFS)} defenses, {(time.time() - t0) / 60:.1f} min")

R1, R2, R3, SEL = (pd.concat([d for d in x if len(d)], ignore_index=True) if any(len(d) for d in x) else pd.DataFrame()
                   for x in (R1, R2, R3, SEL))
FID, TIMING = pd.DataFrame(FID), pd.DataFrame(TIMING)
if len(R2):
    R2["cls_name"] = [META[d]["classes"][c] for d, c in zip(R2.dataset, R2.cls)]
    R2["primary"] = (R2["ge"] == 20) & R2.group.isin([f"alpha{a}" for a in VICTIM_ALPHAS if a < 100])
    R2["p_holm_primary"] = np.nan          # Holm over the primary targets, per dataset, defense and attacker
    for _, g in R2[R2.primary & R2.auc_p.notna()].groupby(["dataset", "defense", "attacker"]):
        p = g.auc_p.values; order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
        R2.loc[g.index, "p_holm_primary"] = adj
for name, df in (("def_t1_proportions", R1), ("def_t2_presence", R2), ("def_t3_size", R3), ("def_cv_model_selection", SEL),
                 ("def_fidelity_per_federation", FID), ("timing", TIMING), ("check_vs_nb04", CHECK)):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
json.dump(CALIB, open(f"{OUT}/calib_all.json", "w"), indent=1)""")

code(r"""# ===== 7. Summary, report and zip =====
def md_table(df):
    if df is None or len(df) == 0:
        return "(none)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v).replace("|", "/") for v in r.values) + " |")
    return "\n".join(out)

SUM = pd.DataFrame()
if len(R1):
    a1 = R1[R1.group == "noniid"][["dataset", "defense", "attacker", "rel_reduction", "wilcoxon_p", "jsd", "jsd_base"]].rename(
        columns={"rel_reduction": "T1_rel_red", "wilcoxon_p": "T1_p"})
    pr = R2[R2.primary]
    a2 = pr.groupby(["dataset", "defense", "attacker"]).agg(T2_mean_auc=("auc", "mean"), T2_holm_sig=("p_holm_primary", lambda p: int((p < 0.05).sum())),
                                                            T2_targets=("auc", "size")).reset_index()
    tp = R2[(R2.group == "noniid") & (R2["ge"] == 20)].groupby(["dataset", "defense", "attacker"]).tpr_at_1fpr.mean().rename("T2_tpr_1fpr").reset_index()
    a3 = R3[R3.group == "noniid"][["dataset", "defense", "attacker", "rel_reduction", "median_ape_n"]].rename(
        columns={"rel_reduction": "T3_rel_red", "median_ape_n": "T3_mape"})
    fd = FID[FID.alpha < 100].groupby(["dataset", "defense"]).agg(fid_clean_spearman=("clean_spearman", "mean"),
                                                                  fid_cen_spearman=("cen_spearman", "mean"),
                                                                  fid_cen_jaccard10=("cen_jaccard10", "mean")).reset_index()
    SUM = a1.merge(a2, on=["dataset", "defense", "attacker"], how="left").merge(tp, on=["dataset", "defense", "attacker"], how="left") \
            .merge(a3, on=["dataset", "defense", "attacker"], how="left").merge(fd, on=["dataset", "defense"], how="left")
    SUM["order"] = SUM.defense.map({d: i for i, d in enumerate(DEFS)})
    SUM = SUM.sort_values(["dataset", "attacker", "order"]).drop(columns="order")
    SUM.to_csv(f"{OUT}/def_summary_noniid.csv", index=False)

lines = ["# Notebook 05 report (Step 5 defenses)", "",
         f"Run mode {RUN_MODE}; created {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}; total {(time.time() - T_START) / 60:.1f} min",
         f"Versions {VERSIONS}", f"K={K}, victim alphas {VICTIM_ALPHAS} (partitions {N_PART}, offset {PART_OFFSET}), seeds {SEEDS}, "
         f"shadows {N_SHADOW}, CV folds {CV_FOLDS}, clip quantiles {CLIP_QS}, eps record {EPS_REC}, eps upload {EPS_UP}", "",
         "## Clip bounds (calibration clients, auxiliary pool)", "", md_table(pd.DataFrame(
             [dict(dataset=d, **{f"C_rec_{k}": round(v, 5) for k, v in c["C_rec"].items()}, C_up=round(c["C_up"], 5),
                   clients=c["n_clients"], rows=c["n_rows"]) for d, c in CALIB.items()])), ""]
if len(CHECK):
    lines += ["## Same clients as notebook 04", "", f"{len(CHECK)} files, {int(CHECK.clients.sum())} clients; all sizes equal: "
              f"{bool(CHECK.same_n.all())}; max abs phi difference: {CHECK.max_abs_phi_diff.max()}", ""]
if len(SUM):
    show = ["defense", "T1_rel_red", "jsd", "T2_mean_auc", "T2_holm_sig", "T2_targets", "T2_tpr_1fpr", "T3_rel_red",
            "fid_clean_spearman", "fid_cen_spearman", "fid_cen_jaccard10"]
    for ds in SUM.dataset.unique():
        lines += [f"## {ds}: adaptive attacker, non-IID victims (alpha 0.1, 0.5, 1.0)", "",
                  md_table(SUM[(SUM.dataset == ds) & (SUM.attacker == "adaptive")][show].round(3)), ""]
        na = SUM[(SUM.dataset == ds) & (SUM.attacker == "non-adaptive")]
        if len(na):
            lines += [f"## {ds}: non-adaptive attacker (clean-trained models) on DP releases", "", md_table(na[show[:8]].round(3)), ""]
lines += ["## Timing", "", md_table(TIMING.round(3)), ""]
open(f"{OUT}/nb05_report.md", "w").write("\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step5_nb05_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("\n".join(lines[:60]))
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
