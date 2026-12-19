CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md(r"""# Paper 2, notebook 03: Step 3 pilot (shadow clients, first attacks, go/no-go)

Uses only the pools from notebook 01. Victims come from the **client** pool, shadow clients from the disjoint
**aux** pool, and both run exactly the same FedSHAP-IDS client code (`client_upload`), so the attacker's training
data and the victims differ only in their records.

- **Victims**: Dirichlet partitions of the client pool, K = 5, alpha 0.1 and 0.5, 5 seeds x 2 partitions
  (about 50 clients per alpha and dataset; the alpha 0.5 victims are the same clients as notebook 02).
- **Shadows**: 250 per dataset from Dirichlet partitions of the aux pool; alpha cycles through 0.1, 0.5 and 1.0
  because the server does not know the clients' alpha.
- **What the server sees (channels)**: `E` phi_k only (explanation-only protocol, S2); `Eref` phi on the public ref
  set; `n` the client size only; `E+n` (FedSHAP-IDS without the model); `Ms` a sanitised model (outputs on 300 probe
  rows, `classes_`, tree count); `E+Ms`; `M` closed-form read-out of the full model (H4, no learning).
- **Targets**: T1 class proportions, T2 rare-class presence (holds at least 1, or at least 20 records), T3 client size.
- **Meta-models**: ridge / logistic regression / extra trees, chosen by 5-fold cross-validation on the shadows only.
  Baselines: prior mean (T1), median size (T3), AUC 0.5 (T2). Victims are the test unit (paired Wilcoxon, bootstrap CIs).
- **Go/no-go** (brief, Step 3), decided on channel E: GO if T1 error drops by at least 20% vs the prior mean at
  alpha 0.5 (Wilcoxon p < 0.01), or some rare class reaches presence AUC >= 0.70 with the 95% CI above 0.5.

**Kaggle setup.** CPU session, Internet not needed. Add notebook 01's output as input (Add Input > Notebooks).
Run time about 1.5 h for all three datasets (CIC first). It resumes after a restart. Download
`/kaggle/working/step3_nb03_report.zip` and upload it to the project chat.""")

code(r"""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_pilot"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "pilot")                 # "pilot" (Step 3) or "smoke" (quick code check)
DATASETS   = os.environ.get("FEDLEAK_DATASETS", "cic,edge,unsw").split(",")   # run order; CIC decides go/no-go
K              = 5
VICTIM_ALPHAS  = [0.1, 0.5]
SHADOW_ALPHAS  = [0.1, 0.5, 1.0]      # unknown alpha: shadow partitions cycle through these
if RUN_MODE == "pilot":
    SEEDS, N_PART, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42, 1, 2, 3, 4], 2, 250, 10, 5
else:                                 # smoke: tiny run to test the code path
    SEEDS, N_PART, N_SHADOW, SHADOW_BLOCK, CV_FOLDS = [42, 1], 1, 30, 2, 3
RARE_MAX       = 1500                 # T2 candidates: classes with fewer client-pool records than this
THRESHOLDS     = (1, 20)              # T2: holds >= 1 record / holds >= 20 records (min_child_samples)
GO_T1_REL, GO_P, GO_T2_AUC = 0.20, 0.01, 0.70
TIME_BUDGET_H  = 11.0                 # stop starting new client batches after this many hours
os.makedirs(OUT, exist_ok=True)""")

code("%%CORE%%")

code(r"""# ===== 1. Load notebook-01 pools =====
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
    rare = [m["classes"][c] for c in range(len(m["classes"])) if (yc == c).sum() < RARE_MAX]
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} client={len(yc):,} aux={len(POOLS[ds]['aux'][1]):,} "
          f"ref={len(POOLS[ds]['ref'][1])} | T2 classes: {rare}")
n_vict = len(META) * len(VICTIM_ALPHAS) * len(SEEDS) * N_PART * K
print(f"planned: about {n_vict} victims and {len(META) * N_SHADOW} shadows")""")

code(r"""# ===== 2. Victim clients (client pool; resumable) =====
def over_budget():
    return (time.time() - T_START) / 3600 > TIME_BUDGET_H

STOP = False
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; Xr = POOLS[ds]["ref"][0]; C = len(m["classes"])
    for a in VICTIM_ALPHAS:
        for s in SEEDS:
            for r in range(N_PART):
                f = f"{OUT}/{ds}_victim_a{a}_s{s}_p{r}.npz"
                if os.path.exists(f):
                    continue
                if over_budget():
                    STOP = True; break
                t0 = time.time()
                recs, used, skipped = run_split(dirichlet_split(Xc, yc, K, a, s + 1_000_003 * r), C, Xr, Xr, with_h4=True)
                if not recs:
                    print(f, "no usable client"); continue
                np.savez_compressed(f, **stack_records(recs, dict(alpha=[a] * len(recs), seed=[s] * len(recs),
                                                                 part=[r] * len(recs), client=used)))
                print(f"{ds} victims alpha={a} seed={s} part={r}: {len(recs)}/{K} clients, skipped {skipped} ({time.time() - t0:.0f}s)")
            if STOP: break
        if STOP: break
    if STOP: break
if STOP:
    print("Time budget reached: run the notebook again to continue (finished batches are kept).")""")

code(r"""# ===== 3. Shadow clients (aux pool; resumable, one file per block of partitions) =====
for ds, m in META.items():
    if STOP: break
    Xa, ya = POOLS[ds]["aux"]; Xr = POOLS[ds]["ref"][0]; C = len(m["classes"])
    files = sorted(glob.glob(f"{OUT}/{ds}_shadow_b*.npz"))
    have = sum(len(np.load(f)["n"]) for f in files); b = len(files)
    while have < N_SHADOW:
        if over_budget():
            STOP = True; break
        t0 = time.time(); recs, meta_rows = [], dict(alpha=[], part=[], client=[])
        for j in range(b * SHADOW_BLOCK, (b + 1) * SHADOW_BLOCK):
            a = SHADOW_ALPHAS[j % len(SHADOW_ALPHAS)]
            # same Dirichlet procedure as the victims, applied to the aux pool (seeds disjoint from the victims')
            rr, used, _ = run_split(dirichlet_split(Xa, ya, K, a, 7_000_000 + j), C, Xr, Xr, with_h4=False)
            recs += rr; meta_rows["alpha"] += [a] * len(rr); meta_rows["part"] += [j] * len(rr); meta_rows["client"] += used
        if recs:
            np.savez_compressed(f"{OUT}/{ds}_shadow_b{b:03d}.npz", **stack_records(recs, meta_rows))
        have += len(recs); b += 1
        print(f"{ds} shadows: {have}/{N_SHADOW} ({time.time() - t0:.0f}s for this block)")
if STOP:
    print("Time budget reached: run the notebook again to continue (finished blocks are kept).")""")

code(r"""# ===== 4. Attacks: meta-models trained on shadows, tested on victims =====
R1, R2, R3, SEL, GNG, TIMING = [], [], [], [], [], []
for ds, m in META.items():
    S = load_chunks(glob.glob(f"{OUT}/{ds}_shadow_b*.npz")); V = load_chunks(glob.glob(f"{OUT}/{ds}_victim_*.npz"))
    if S is None or V is None or len(S["n"]) < N_SHADOW:
        print(ds, "incomplete, attacks skipped (run again to finish the clients)"); continue
    S = {k: v[:N_SHADOW] for k, v in S.items()}
    C = len(m["classes"]); yc = POOLS[ds]["client"][1]
    rare = [c for c in range(C) if (yc == c).sum() < RARE_MAX]
    groups = {f"alpha{a}": V["alpha"] == a for a in VICTIM_ALPHAS}
    groups["all"] = np.ones(len(V["n"]), bool)
    t0 = time.time()
    r1, r2, r3, sel, preds = run_attacks(S, V, rare, groups, THRESHOLDS, CV_FOLDS, seed=0)
    for df in (r1, r2, r3, sel):
        df.insert(0, "dataset", ds)
    r2["cls_name"] = [m["classes"][c] for c in r2.cls]
    R1.append(r1); R2.append(r2); R3.append(r3); SEL.append(sel)
    np.savez_compressed(f"{OUT}/preds_{ds}.npz", **{k.replace("|", "__"): v for k, v in preds.items()})
    verdict, info = go_no_go(r1, r2, "alpha0.5", "E", GO_T1_REL, GO_P, GO_T2_AUC)
    GNG.append(dict(dataset=ds, **info))
    for name, D in (("victim", V), ("shadow", S)):
        tt = D["t_train"] + D["t_shap_own"] + D["t_shap_ref"] + D["t_probe"]
        TIMING.append(dict(dataset=ds, role=name, clients=len(tt), n_median=int(np.median(D["n"])),
                           sec_median=float(np.median(tt)), sec_total=float(tt.sum()),
                           hours_per_1000=1000 * float(np.median(tt)) / 3600))
    print(f"===== {ds}: {len(V['n'])} victims, {len(S['n'])} shadows, attacks {time.time() - t0:.0f}s | GO/NO-GO (channel E): {verdict}")
    pd.set_option("display.width", 220)
    print("T1 class proportions (mean abs error per class; lower is better):")
    print(r1.pivot_table(index="channel", columns="group", values="err").round(4).to_string())
    print("T2 presence AUC (alpha 0.1 / 0.5):")
    print(r2[r2.group != "all"].pivot_table(index=["cls_name", "ge", "group"], columns="channel", values="auc").round(3).to_string())
    print("T3 client size (median abs % error of n):")
    print(r3.pivot_table(index="channel", columns="group", values="median_ape_n").round(3).to_string())
R1, R2, R3, SEL = (pd.concat(x) if x else pd.DataFrame() for x in (R1, R2, R3, SEL))
GNG, TIMING = pd.DataFrame(GNG), pd.DataFrame(TIMING)
for name, df in (("t1_proportions", R1), ("t2_presence", R2), ("t3_size", R3), ("cv_model_selection", SEL),
                 ("go_no_go", GNG), ("timing", TIMING)):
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

lines = ["# Notebook 03 report (Step 3 pilot)", "",
         f"Run mode {RUN_MODE}; created {datetime.datetime.utcnow().isoformat()}Z; total {(time.time() - T_START) / 60:.1f} min",
         f"Versions {VERSIONS}", f"K={K}, victim alphas {VICTIM_ALPHAS}, shadow alphas {SHADOW_ALPHAS}, seeds {SEEDS}, "
         f"partitions {N_PART}, shadows {N_SHADOW}, CV folds {CV_FOLDS}", "", "## Go/no-go (channel E)", "",
         md_table(GNG.round(4).assign(t1_wilcoxon_p=GNG.t1_wilcoxon_p.map(lambda x: f"{x:.2g}")) if len(GNG) else GNG), ""]
if len(R1):
    lines += ["## T1 class proportions: mean abs error per class", "",
              md_table(R1.pivot_table(index=["dataset", "channel"], columns="group", values="err").round(4).reset_index()), "",
              "## T1 relative error reduction vs prior mean (Wilcoxon p in t1_proportions.csv)", "",
              md_table(R1.pivot_table(index=["dataset", "channel"], columns="group", values="rel_reduction").round(3).reset_index()), "",
              "## T2 presence AUC", "",
              md_table(R2[R2.group != "all"].pivot_table(index=["dataset", "cls_name", "ge", "group"], columns="channel",
                                                         values="auc").round(3).reset_index()), "",
              "## T3 client size: median abs % error of n", "",
              md_table(R3.pivot_table(index=["dataset", "channel"], columns="group", values="median_ape_n").round(3).reset_index()), ""]
lines += ["## Timing", "", md_table(TIMING.round(3)), ""]
open(f"{OUT}/nb03_report.md", "w").write("\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step3_nb03_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("\n".join(lines[:12]))
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
