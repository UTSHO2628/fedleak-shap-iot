CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r"""# Paper 2, notebook 04: Step 4 main attack

Same code as the pilot (core 0.3.0, `client_upload` for victims and shadows alike), at full size and with fresh victims.

- **Victims** (client pool), K = 5: alpha 0.1, 0.5 and 1.0 with 5 seeds x 4 partitions (100 victims each) and alpha 100
  (near IID, negative control) with 5 seeds x 2 partitions (50 victims). Partitions 2 to 5 of each seed, so **no victim
  overlaps the pilot** (the pilot used partitions 0 and 1 and fixed the T2 targets below).
- **Shadows** (aux pool): 1,000 per dataset, alpha cycling through 0.1, 0.5, 1.0 and 100 (250 each).
- **Main attack**: all channels (n, E, Eref, E+n, Ms, E+Ms, closed-form M) and targets (T1 class mix, T2 rare-class
  presence, T3 size), meta-models chosen by 5-fold CV on the shadows only.
- **Pre-registered primary T2 targets** (fixed from the pilot, before this run): "holds at least 20 records" of each rare
  class with at least 100 client-pool records (CIC Recon, Spoofing; Edge MITM, Fingerprinting; UNSW Shellcode, Backdoor,
  Analysis) at alpha 0.1, 0.5, 1.0. All other rare-class targets are reported as secondary.
- **Ablations**: known alpha (shadows of the victims' alpha only, 250) vs unknown alpha (all 1,000); attacker budget
  (125, 250, 500, 1,000 shadows).

**Kaggle setup.** CPU, Internet not needed. Input: notebook 01's output. Run time about 8 h for all three datasets
(below Kaggle's 12 h limit). If a run stops early, run this notebook again in a new Kaggle notebook with the earlier
output added as a second input: finished clients are copied in and skipped. Download `/kaggle/working/step4_nb04_report.zip` and upload it.""")

code(r"""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_main"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "main")                  # "main" (Step 4) or "smoke" (quick code check)
DATASETS   = os.environ.get("FEDLEAK_DATASETS", "cic,edge,unsw").split(",")
K              = 5
VICTIM_ALPHAS  = [0.1, 0.5, 1.0, 100.0]
SHADOW_ALPHAS  = [0.1, 0.5, 1.0, 100.0]  # unknown alpha: shadow partitions cycle through these
PART_OFFSET    = 2                    # victims use partitions 2, 3, ... (the pilot used 0 and 1)
if RUN_MODE == "main":
    SEEDS, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42, 1, 2, 3, 4], 1000, 10, 5
    N_PART = {0.1: 4, 0.5: 4, 1.0: 4, 100.0: 2}
    CURVE  = [125, 250, 500, 1000]
else:                                 # smoke: tiny run to test the code path
    SEEDS, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42], 40, 2, 3
    N_PART = {0.1: 1, 0.5: 1, 1.0: 1, 100.0: 1}
    CURVE  = [20, 40]
RARE_MAX         = 1500               # T2 classes: fewer client-pool records than this
PRIMARY_MIN_POOL = 100                # primary T2 targets: rare classes with at least this many client-pool records
THRESHOLDS       = (1, 20)
TIME_BUDGET_H    = 11.0               # stop starting new client batches after this many hours (the report is still written)
os.makedirs(OUT, exist_ok=True)""")

code("%%CORE%%")

code(r"""# ===== 1. Load notebook-01 pools; pick up clients finished by an earlier run =====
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
copied = 0                            # resume across sessions: earlier output of this notebook added as input
for f in glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_main", "*_victim_*.npz"), recursive=True) + \
         glob.glob(os.path.join(INPUT_ROOT, "**", "fedleak_main", "*_shadow_b*.npz"), recursive=True):
    dst = os.path.join(OUT, os.path.basename(f))
    if not os.path.exists(dst):
        shutil.copy(f, dst); copied += 1
print("client files copied from an earlier run:", copied)

META, POOLS = {}, {}
for ds in DATASETS:
    mp = f"{DD}/{ds}/meta.json"
    if not os.path.exists(mp):
        print(ds, "not found, skipped"); continue
    m = json.load(open(mp)); META[ds] = m; POOLS[ds] = {}
    for p in ("client", "aux", "ref"):
        df = pd.read_parquet(f"{DD}/{ds}/{p}.parquet")
        POOLS[ds][p] = (df[m["features"]].values.astype(np.float32), df["y"].values.astype(np.int64))
    yc = POOLS[ds]["client"][1]
    cnt = {m["classes"][c]: int((yc == c).sum()) for c in range(len(m["classes"])) if (yc == c).sum() < RARE_MAX}
    prim = [k for k, v in cnt.items() if v >= PRIMARY_MIN_POOL]
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} client={len(yc):,} aux={len(POOLS[ds]['aux'][1]):,} | "
          f"T2 classes {cnt} | primary {prim}")
n_vict = len(META) * len(SEEDS) * K * sum(N_PART[a] for a in VICTIM_ALPHAS)
print(f"planned: {n_vict} victims and {len(META) * N_SHADOW} shadows")""")

code(r"""# ===== 2. Victim clients (client pool; resumable) =====
def over_budget():
    return (time.time() - T_START) / 3600 > TIME_BUDGET_H

STOP = False
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; Xr = POOLS[ds]["ref"][0]; C = len(m["classes"])
    t_ds = time.time(); done = 0
    for a in VICTIM_ALPHAS:
        for s in SEEDS:
            for r in range(PART_OFFSET, PART_OFFSET + N_PART[a]):
                f = f"{OUT}/{ds}_victim_a{a}_s{s}_p{r}.npz"
                if os.path.exists(f):
                    continue
                if over_budget():
                    STOP = True; break
                recs, used, skipped = run_split(dirichlet_split(Xc, yc, K, a, s + 1_000_003 * r), C, Xr, Xr, with_h4=True)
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

code(r"""# ===== 3. Shadow clients (aux pool; resumable, one file per 10 partitions = 50 clients) =====
for ds, m in META.items():
    if STOP: break
    Xa, ya = POOLS[ds]["aux"]; Xr = POOLS[ds]["ref"][0]; C = len(m["classes"])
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
            rr, used, _ = run_split(dirichlet_split(Xa, ya, K, a, 8_000_000 + j), C, Xr, Xr, with_h4=False)
            recs += rr; meta_rows["alpha"] += [a] * len(rr); meta_rows["part"] += [j] * len(rr); meta_rows["client"] += used
        if recs:
            np.savez_compressed(f"{OUT}/{ds}_shadow_b{b:03d}.npz", **stack_records(recs, meta_rows))
        have += len(recs); b += 1
        if b % 5 == 0 or have >= N_SHADOW:
            print(f"{ds} shadows: {have}/{N_SHADOW} ({(time.time() - t_ds) / 60:.1f} min)")
if STOP:
    print("Time budget reached: run again with this notebook's output as an extra input to continue.")""")

code(r"""# ===== 4. Attacks: main (unknown alpha), known-alpha ablation, attacker-budget curve =====
def subset(D, mask):
    return {k: v[mask] for k, v in D.items()}

R1, R2, R3, SEL, TIMING = [], [], [], [], []
for ds, m in META.items():
    S = load_chunks(glob.glob(f"{OUT}/{ds}_shadow_b*.npz")); V = load_chunks(glob.glob(f"{OUT}/{ds}_victim_*.npz"))
    n_v_plan = len(SEEDS) * K * sum(N_PART[a] for a in VICTIM_ALPHAS)
    if S is None or V is None or len(S["n"]) < N_SHADOW or len(V["n"]) < 0.9 * n_v_plan:
        print(ds, "incomplete, attacks skipped (run again to finish the clients)"); continue
    S = subset(S, np.arange(len(S["n"])) < N_SHADOW)
    C = len(m["classes"]); yc = POOLS[ds]["client"][1]
    pool = {c: int((yc == c).sum()) for c in range(C)}
    rare = [c for c in range(C) if pool[c] < RARE_MAX]
    groups = {f"alpha{a}": V["alpha"] == a for a in VICTIM_ALPHAS}
    groups["noniid"] = V["alpha"] < 100
    t0 = time.time(); res = []
    # (a) main attack: all 1,000 shadows (alpha unknown), all channels
    r1, r2, r3, sel, preds = run_attacks(S, V, rare, groups, THRESHOLDS, CV_FOLDS, seed=0)
    res.append(("main", N_SHADOW, r1, r2, r3, sel))
    np.savez_compressed(f"{OUT}/preds_{ds}.npz", **{k.replace("|", "__"): v for k, v in preds.items()})
    # (b) known alpha: shadows of the victims' alpha only, channel E
    for a in VICTIM_ALPHAS:
        Sa, Va = subset(S, S["alpha"] == a), subset(V, V["alpha"] == a)
        x = run_attacks(Sa, Va, rare, {f"alpha{a}": np.ones(len(Va["n"]), bool)}, THRESHOLDS, CV_FOLDS, seed=0,
                        chan_T1=("E",), chan_T2=("E",), chan_T3=("E",))
        res.append(("known_alpha", int(len(Sa["n"])), *x[:4]))
    # (c) attacker budget: the first n shadows (alpha still cycles evenly), channels E and E+Ms
    for ns in CURVE[:-1]:
        x = run_attacks(subset(S, np.arange(N_SHADOW) < ns), V, rare, groups, THRESHOLDS, CV_FOLDS, seed=0,
                        chan_T1=("E", "E+Ms"), chan_T2=("E",), chan_T3=("E",))
        res.append(("budget", ns, *x[:4]))
    for setting, ns, r1, r2, r3, sel in res:
        for df in (r1, r2, r3, sel):
            if len(df):
                df.insert(0, "n_shadows", ns); df.insert(0, "setting", setting); df.insert(0, "dataset", ds)
        if len(r2):
            r2["cls_name"] = [m["classes"][c] for c in r2["cls"]]
            r2["pool_count"] = [pool[c] for c in r2["cls"]]
            r2["primary"] = ((r2["ge"] == 20) & (r2["pool_count"] >= PRIMARY_MIN_POOL)
                             & r2["group"].isin([f"alpha{a}" for a in VICTIM_ALPHAS if a < 100]))
        R1.append(r1); R2.append(r2); R3.append(r3); SEL.append(sel)
    for name, D in (("victim", V), ("shadow", S)):
        tt = D["t_train"] + D["t_shap_own"] + D["t_shap_ref"] + D["t_probe"]
        TIMING.append(dict(dataset=ds, role=name, clients=len(tt), n_median=int(np.median(D["n"])),
                           sec_median=float(np.median(tt)), sec_total=float(tt.sum()), hours_per_1000=1000 * float(np.median(tt)) / 3600))
    print(f"===== {ds}: {len(V['n'])} victims, {len(S['n'])} shadows, attacks {(time.time() - t0) / 60:.1f} min")
    pd.set_option("display.width", 220)
    main1 = res[0][2]
    print("T1 relative error reduction vs prior mean (main):")
    print(main1.pivot_table(index="channel", columns="group", values="rel_reduction").round(3).to_string())
    main2 = res[0][3]
    print("Primary T2 targets, AUC (main):")
    print(main2[main2.primary].pivot_table(index=["cls_name", "group"], columns="channel", values="auc").round(3).to_string())

R1, R2, R3, SEL = (pd.concat(x, ignore_index=True) if x else pd.DataFrame() for x in (R1, R2, R3, SEL))
TIMING = pd.DataFrame(TIMING)
if len(R2):                            # Holm correction over the pre-registered primary targets, per dataset and channel (main)
    R2["p_holm_primary"] = np.nan
    for (ds, ch), g in R2[(R2.setting == "main") & R2.primary & R2.auc_p.notna()].groupby(["dataset", "channel"]):
        p = g.auc_p.values; order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
        R2.loc[g.index, "p_holm_primary"] = adj
for name, df in (("t1_proportions", R1), ("t2_presence", R2), ("t3_size", R3), ("cv_model_selection", SEL), ("timing", TIMING)):
    df.to_csv(f"{OUT}/{name}.csv", index=False)""")

code(r"""# ===== 5. Report and zip =====
def md_table(df):
    if df is None or len(df) == 0:
        return "(none)"
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v).replace("|", "/") for v in r.values) + " |")
    return "\n".join(out)

lines = ["# Notebook 04 report (Step 4 main attack)", "",
         f"Run mode {RUN_MODE}; created {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}; total {(time.time() - T_START) / 60:.1f} min",
         f"Versions {VERSIONS}", f"K={K}, victim alphas {VICTIM_ALPHAS} (partitions {N_PART}, offset {PART_OFFSET}), "
         f"shadow alphas {SHADOW_ALPHAS}, seeds {SEEDS}, shadows {N_SHADOW}, CV folds {CV_FOLDS}", ""]
if len(R1):
    M1 = R1[R1.setting == "main"]; M2 = R2[R2.setting == "main"]; M3 = R3[R3.setting == "main"]
    lines += ["## T1 relative error reduction vs prior mean (main)", "",
              md_table(M1.pivot_table(index=["dataset", "channel"], columns="group", values="rel_reduction").round(3).reset_index()), "",
              "## Primary T2 targets: AUC (main)", "",
              md_table(M2[M2.primary].pivot_table(index=["dataset", "cls_name", "group"], columns="channel", values="auc").round(3).reset_index()), "",
              "## T3 client size: median abs % error of n (main)", "",
              md_table(M3.pivot_table(index=["dataset", "channel"], columns="group", values="median_ape_n").round(3).reset_index()), "",
              "## Known vs unknown alpha, channel E, T1 relative error reduction", "",
              md_table(pd.concat([R1[(R1.setting == "known_alpha") & (R1.channel == "E")].assign(shadows="known alpha"),
                                  M1[(M1.channel == "E") & M1.group.str.startswith("alpha")].assign(shadows="unknown alpha")])
                       .pivot_table(index=["dataset", "group"], columns="shadows", values="rel_reduction").round(3).reset_index()), "",
              "## Attacker budget, channel E, T1 relative error reduction (non-IID victims)", "",
              md_table(R1[(R1.channel == "E") & (R1.group == "noniid") & R1.setting.isin(["main", "budget"])]
                       .pivot_table(index="dataset", columns="n_shadows", values="rel_reduction").round(3).reset_index()), ""]
lines += ["## Timing", "", md_table(TIMING.round(3)), ""]
open(f"{OUT}/nb04_report.md", "w").write("\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step4_nb04_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("\n".join(lines[:40]))
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
