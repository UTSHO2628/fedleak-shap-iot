CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md("""# Paper 2, notebook 02: victim clients, phi_k, what the server receives, and H4

Uses the pools from notebook 01. For every configuration it partitions the **client** pool with the FedSHAP-IDS
Dirichlet procedure and runs each client exactly as in FedSHAP-IDS (80/20 local split, class-balanced LightGBM with
early stopping, mean |TreeSHAP| over S_k = min(300, n_k) own rows). Each client also explains the fixed public
**ref** set (design note 4). Everything a client would upload is stored, together with the ground truth
(n_k, class counts, Y_k) that the attacks in Step 3 must predict.

Then it answers two Step 2 questions on real data:
1. **What exactly does the server receive?** Field-by-field inventory of the upload (`server_view_audit_*.csv`).
2. **H4: does the shared model reveal n_k (and the class mix) directly?** Closed-form estimates read from the model
   string, compared with the truth for every client (`h4_*.csv`). Also checks that stripping the counts
   (model sanitisation) leaves predictions unchanged.

**Kaggle setup.** CPU session. Add notebook 01's output as input (Add Input > Notebooks > your notebook 01).
`RUN_MODE = "audit"` (default) is the Step 2 check: alpha = 0.5, K = 5, 5 seeds x 2 partitions = 50 clients per dataset
(about 15 to 30 min in total). `RUN_MODE = "full"` builds the Step 4 victim set (4 alphas x 5 seeds x 10 partitions x K = 5, about 1,000 clients
per dataset; set `DATASETS` to run one dataset per session) and resumes after a restart.
Download `/kaggle/working/step2_nb02_report.zip` and upload it to the project chat.""")

code("""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
DATA_DIR   = None                     # folder holding <dataset>/meta.json; None = search INPUT_ROOT, then WORK
OUT        = f"{WORK}/fedleak_clients"

RUN_MODE   = os.environ.get("FEDLEAK_RUN_MODE", "audit")     # "audit" (Step 2) or "full" (Step 4 victim set)
DATASETS   = None                     # None = every dataset found; or e.g. ["cic"]
SEEDS      = [42, 1, 2, 3, 4]
if RUN_MODE == "audit":
    ALPHAS, KS, N_PART = [0.5], [5], 2
else:
    ALPHAS, KS, N_PART = [0.1, 0.5, 1.0, 100.0], [5], 10        # 1,000 clients per dataset; K ablation is a later run
TEST_EVAL_N      = 20_000             # test rows used for ensemble accuracy / macro-F1
SHAP_N_CENTRAL   = 1500               # rows for the centralized reference phi (as FedSHAP-IDS)
SAVE_MODELS      = True               # keep every victim's model string (gzip) for channel-M features later
UNWEIGHTED_CHECK = 5                  # clients per dataset retrained WITHOUT class weights (H4, unweighted path)
FEAS_PARTITIONS  = 200                # label-only partitions per setting for the presence-feasibility table
TIME_BUDGET_H    = 11.0               # stop starting new partitions after this many hours
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/models", exist_ok=True)""")

code("%%CORE%%")

code("""# ===== 1. Load notebook-01 pools =====
import glob, json, shutil, datetime, platform, sklearn, scipy
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, lightgbm=lgb.__version__,
                shap=shap.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, core=CORE_VERSION)
print(VERSIONS)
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
for mp in sorted(glob.glob(f"{DD}/*/meta.json")):
    m = json.load(open(mp)); ds = m["dataset"]
    if DATASETS and ds not in DATASETS:
        continue
    META[ds] = m; POOLS[ds] = {}
    for p in ("client", "ref", "test"):
        df = pd.read_parquet(f"{DD}/{ds}/{p}.parquet")
        POOLS[ds][p] = (df[m["features"]].values.astype(np.float32), df["y"].values.astype(np.int64))
    print(f"{ds}: F={m['n_features']} C={len(m['classes'])} client={len(POOLS[ds]['client'][1]):,} "
          f"ref={len(POOLS[ds]['ref'][1])} test={len(POOLS[ds]['test'][1]):,}")""")

code("""# ===== 2. Which classes can be a presence target (T2)? Label-only simulation =====
# Fraction of victim clients that hold >= 1 (and >= 20) records of each class under the FedSHAP-IDS partition.
# A class held by (almost) every client gives no presence signal to evaluate.
rows = []
for ds, m in META.items():
    yc = POOLS[ds]["client"][1]
    for a in [0.1, 0.5, 1.0, 100.0]:
        for K in [5, 10, 20]:
            hold1 = np.zeros(len(m["classes"])); hold20 = np.zeros(len(m["classes"])); tot = 0
            for r in range(FEAS_PARTITIONS):
                for cl in shadow_partition(yc, K, a, 10_000 + r):
                    cnt = np.bincount(cl["y"], minlength=len(m["classes"]))
                    hold1 += cnt >= 1; hold20 += cnt >= 20; tot += 1
            for c, name in enumerate(m["classes"]):
                rows.append(dict(dataset=ds, alpha=a, K=K, cls=name, pool_count=int((yc == c).sum()),
                                 p_hold_ge1=hold1[c] / tot, p_hold_ge20=hold20[c] / tot))
FEAS = pd.DataFrame(rows); FEAS.to_csv(f"{OUT}/presence_feasibility.csv", index=False)
show = FEAS[(FEAS.alpha == 0.5) & (FEAS.K == 5)]
print(show.round(3).to_string(index=False))""")

code("""# ===== 3. Centralized reference (class-balanced, pooled client data), as FedSHAP-IDS A3 =====
ORACLE = {}
for ds, m in META.items():
    f = f"{OUT}/oracle_{ds}.npz"
    Xc, yc = POOLS[ds]["client"]; Xt, yt = POOLS[ds]["test"]
    C = len(m["classes"])
    if os.path.exists(f):
        ORACLE[ds] = dict(np.load(f)); continue
    t = time.time()
    Xa, Xv, ya, yv = local_split(Xc, yc, seed=42)
    mod = train_lgb(Xa, ya, Xv, yv, class_weight=CW)
    rows = np.random.RandomState(42).choice(len(yc), min(SHAP_N_CENTRAL, len(yc)), replace=False)
    R = shap_rows(mod, Xc[rows], C)
    te = np.random.RandomState(0).choice(len(yt), min(TEST_EVAL_N, len(yt)), replace=False)
    ev = evaluate(yt[te], safe_proba(mod, Xt[te], C))
    ORACLE[ds] = dict(phi=phi_from_rows(R).astype(np.float32), pc=per_class_phi(R).astype(np.float32),
                      acc=ev["acc"], f1_macro=ev["f1_macro"], auc_macro=ev["auc_macro"], best_iter=mod.best_iteration_)
    np.savez(f, **ORACLE[ds])
    print(f"{ds} oracle: acc={ev['acc']:.4f} macroF1={ev['f1_macro']:.4f} best_iter={mod.best_iteration_} ({time.time() - t:.0f}s)")""")

code("""# ===== 4. Victim clients (resumable) =====
def key_of(ds, a, K, s, r):
    return f"{ds}_a{a}_K{K}_s{s}_p{r}"

def append_csv(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

AUDIT_MODEL = {}                      # first trained client per dataset, kept for the inventory in section 5
stop = False
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; Xr, _ = POOLS[ds]["ref"]; Xt, yt = POOLS[ds]["test"]
    C = len(m["classes"]); F = m["n_features"]
    te = np.random.RandomState(0).choice(len(yt), min(TEST_EVAL_N, len(yt)), replace=False)
    for a in ALPHAS:
        for K in KS:
            for s in SEEDS:
                for r in range(N_PART):
                    key = key_of(ds, a, K, s, r)
                    if os.path.exists(f"{OUT}/{key}.npz"):          # done in an earlier run
                        continue
                    if (time.time() - T_START) / 3600 > TIME_BUDGET_H:
                        stop = True; break
                    t0 = time.time()
                    clients = dirichlet_split(Xc, yc, K, a, s + 1_000_003 * r)
                    recs, models, used, skipped, vrows = [], [], [], [], []
                    for k, cl in enumerate(clients):
                        if cl["n"] == 0 or len(np.unique(cl["y"])) < 2:
                            skipped.append((k, "single class or empty")); continue
                        try:
                            rec, mod = client_upload(cl["X"], cl["y"], C, X_ref=Xr)
                        except ValueError as e:                     # e.g. one class left after the local split
                            skipped.append((k, str(e))); continue
                        h = h4_estimates(rec["model_str"], rec["classes"], C)
                        rec["h4"] = h; rec["idx"] = cl["idx"]
                        recs.append(rec); models.append(mod); used.append(k)
                        if ds not in AUDIT_MODEL:
                            AUDIT_MODEL[ds] = (mod, rec)
                        Yk_data = set(np.where(rec["counts"] > 0)[0]); Yk_model = set(rec["classes"].tolist())
                        vrows.append(dict(dataset=ds, alpha=a, K=K, seed=s, part=r, client=k, n=rec["n"], n_train=rec["n_train"],
                                          C_k=len(rec["classes"]), best_iter=rec["best_iter"], n_trees=rec["n_trees"],
                                          pickle_kb=rec["pickle_bytes"] / 1024, t_train=rec["t_train"], t_shap_own=rec["t_shap_own"],
                                          t_shap_ref=rec["t_shap_ref"], n_train_hat=h["n_train_hat"], n_hat=h["n_hat"],
                                          n_cands=h["n_cands"], Yk_model_equals_data=Yk_model == Yk_data,
                                          classes_only_in_val=len(Yk_data - Yk_model),
                                          counts=json.dumps(rec["counts"].tolist()), counts_train=json.dumps(rec["counts_train"].tolist()),
                                          h4_pure=json.dumps(np.round(h["counts_train_pure"], 1).tolist()),
                                          h4_ls=json.dumps(np.round(h["counts_train_ls"], 1).tolist())))
                    if not recs:
                        print(key, "no usable client"); continue
                    ws = [rc["n"] for rc in recs]
                    ev = evaluate(yt[te], ensemble_proba(models, ws, Xt[te], C))
                    w = np.asarray(ws, float) / sum(ws)
                    fo = fidelity(sum(wk * rc["phi_own"] for wk, rc in zip(w, recs)), ORACLE[ds]["phi"], "own_")
                    fr = fidelity(sum(wk * rc["phi_ref"] for wk, rc in zip(w, recs)), ORACLE[ds]["phi"], "ref_")
                    stack = lambda f: np.stack([rc[f] for rc in recs])
                    idx_all = np.concatenate([rc["idx"] for rc in recs]); offs = np.cumsum([0] + [len(rc["idx"]) for rc in recs])
                    np.savez_compressed(f"{OUT}/{key}.npz", client=np.array(used), phi_own=stack("phi_own"), phi_ref=stack("phi_ref"),
                             pc_own=stack("pc_own"), pc_ref=stack("pc_ref"), n=stack("n"), n_train=stack("n_train"),
                             counts=stack("counts"), counts_train=stack("counts_train"),
                             classes_mask=np.stack([np.isin(np.arange(C), rc["classes"]) for rc in recs]),
                             best_iter=stack("best_iter"), n_trees=stack("n_trees"), pickle_bytes=stack("pickle_bytes"),
                             h4_n_train=np.array([rc["h4"]["n_train_hat"] for rc in recs]),
                             h4_pure=np.stack([rc["h4"]["counts_train_pure"] for rc in recs]),
                             h4_ls=np.stack([rc["h4"]["counts_train_ls"] for rc in recs]),
                             idx=idx_all, idx_offsets=offs)
                    if SAVE_MODELS:
                        with gzip.open(f"{OUT}/models/{key}.json.gz", "wt") as fh:
                            json.dump(dict(client=used, classes=[rc["classes"].tolist() for rc in recs],
                                           model_str=[rc["model_str"] for rc in recs]), fh)
                    append_csv(f"{OUT}/victims.csv", vrows)
                    append_csv(f"{OUT}/partitions.csv", [dict(dataset=ds, alpha=a, K=K, seed=s, part=r, clients_used=len(recs),
                                                              skipped=json.dumps(skipped), **ev, **fo, **fr,
                                                              seconds=time.time() - t0)])
                    print(f"{key}: {len(recs)}/{K} clients | acc={ev['acc']:.4f} F1={ev['f1_macro']:.4f} "
                          f"SCS own={fo['own_spearman']:.3f} ref={fr['ref_spearman']:.3f} | {time.time() - t0:.0f}s")
                if stop: break
            if stop: break
        if stop: break
    if stop: break
if stop:
    print("Time budget reached: re-run the notebook (with this output as input or in the same session) to continue.")""")

code("""# ===== 5. What exactly does the server receive? =====
for ds, m in META.items():                            # after a resume: rebuild one client for the inventory
    if ds not in AUDIT_MODEL:
        Xc, yc = POOLS[ds]["client"]
        cl = [c for c in dirichlet_split(Xc, yc, KS[0], ALPHAS[0], SEEDS[0]) if len(np.unique(c["y"])) >= 2][0]
        rec, mod = client_upload(cl["X"], cl["y"], len(m["classes"]), X_ref=POOLS[ds]["ref"][0])
        rec["h4"] = h4_estimates(rec["model_str"], rec["classes"], len(m["classes"])); AUDIT_MODEL[ds] = (mod, rec)
inv_all, san_rows = [], []
for ds, (mod, rec) in AUDIT_MODEL.items():
    C = len(META[ds]["classes"])
    inv = model_leak_inventory(mod, rec); inv.insert(0, "dataset", ds); inv_all.append(inv)
    # sanitisation: zero counts/weights/gains/internal values, blank feature ranges and importances
    s2 = sanitise_model_string(rec["model_str"])
    b2 = lgb.Booster(model_str=s2)
    Xt = POOLS[ds]["test"][0][:5000]
    d = float(np.abs(b2.predict(Xt) - mod.booster_.predict(Xt)).max())
    h2 = h4_estimates(s2, rec["classes"], C)
    try:
        sv = np.asarray(shap.TreeExplainer(b2).shap_values(Xt[:50])); shap_finite = float(np.isfinite(sv).mean())
    except Exception as e:
        shap_finite = f"error: {type(e).__name__}"
    san_rows.append(dict(dataset=ds, max_abs_pred_diff=d, bytes_before=len(rec["model_str"]), bytes_after=len(s2),
                         pickle_bytes=rec["pickle_bytes"], phi_bytes=int(rec["phi_own"].nbytes),
                         n_train_true=rec["n_train"], n_train_hat_original=rec["h4"]["n_train_hat"], n_train_hat_sanitised=h2["n_train_hat"],
                         shap_on_sanitised_finite_share=shap_finite))
INV = pd.concat(inv_all); INV.to_csv(f"{OUT}/server_view_audit.csv", index=False)
SAN = pd.DataFrame(san_rows); SAN.to_csv(f"{OUT}/sanitisation_check.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 90)
print(INV[INV.dataset == list(AUDIT_MODEL)[0]].drop(columns="dataset").to_string(index=False))
print(SAN.to_string(index=False))""")

code("""# ===== 6. H4: closed-form read-out of n_k and the class mix from the model =====
V = pd.read_csv(f"{OUT}/victims.csv").drop_duplicates(["dataset", "alpha", "K", "seed", "part", "client"], keep="last")
def prop_err(row, col):
    t = np.array(json.loads(row["counts_train"]), float); e = np.array(json.loads(row[col]), float)
    tp, ep = t / t.sum(), e / max(e.sum(), 1e-12)
    big, small = t >= 20, (t > 0) & (t < 20)                  # 20 = min_child_samples: a class can fill a leaf
    return pd.Series({f"{col}_prop_mae": np.abs(tp - ep).mean(),
                      f"{col}_count_ape_ge20": float(np.mean(np.abs(e[big] - t[big]) / t[big])) if big.any() else np.nan,
                      f"{col}_count_ae_lt20": float(np.mean(np.abs(e[small] - t[small]))) if small.any() else np.nan,
                      f"{col}_absent_called_present": int(((e >= 0.5) & (t == 0)).sum())})
E = pd.concat([V, V.apply(prop_err, axis=1, col="h4_pure"), V.apply(prop_err, axis=1, col="h4_ls")], axis=1)
E["n_train_exact"] = E.n_train_hat == E.n_train
E["n_abs_err"] = (E.n_hat - E.n).abs()
E["n_ape"] = E.n_abs_err / E.n
E.to_csv(f"{OUT}/h4_per_client.csv", index=False)
H4 = E.groupby("dataset").agg(clients=("n", "size"), n_train_exact_rate=("n_train_exact", "mean"),
                              n_abs_err_max=("n_abs_err", "max"), n_mape=("n_ape", "mean"),
                              Yk_model_equals_data_rate=("Yk_model_equals_data", "mean"),
                              pure_prop_mae=("h4_pure_prop_mae", "mean"), ls_prop_mae=("h4_ls_prop_mae", "mean"),
                              pure_count_mape_ge20=("h4_pure_count_ape_ge20", "mean"), ls_count_mape_ge20=("h4_ls_count_ape_ge20", "mean"),
                              pure_count_mae_lt20=("h4_pure_count_ae_lt20", "mean"), ls_count_mae_lt20=("h4_ls_count_ae_lt20", "mean"),
                              pure_absent_called_present=("h4_pure_absent_called_present", "sum"))
# unweighted path (FedSHAP-IDS "unweighted federation" ablation): log class prior sits at the tree-0 roots
uw = []
for ds, m in META.items():
    Xc, yc = POOLS[ds]["client"]; C = len(m["classes"])
    for k, cl in enumerate(dirichlet_split(Xc, yc, 5, 0.5, 42)[:UNWEIGHTED_CHECK]):
        if len(np.unique(cl["y"])) < 3:
            continue
        rec, mod = client_upload(cl["X"], cl["y"], C, class_weight=None)
        h = h4_estimates(rec["model_str"], rec["classes"], C, weighting="none")
        t = rec["counts_train"]; uw.append(dict(dataset=ds, client=k, max_abs_count_err=float(np.abs(h["counts_train_pure"] - t).max()),
                                                n_train=rec["n_train"]))
UW = pd.DataFrame(uw); UW.to_csv(f"{OUT}/h4_unweighted_check.csv", index=False)
if len(UW):
    H4 = H4.join(UW.groupby("dataset").max_abs_count_err.max().rename("unweighted_max_abs_count_err"))
H4.to_csv(f"{OUT}/h4_summary.csv")
print(H4.round(4).to_string())""")

code("""# ===== 7. Runtime per client and what Step 3 will cost =====
T = V.copy(); T["t_total"] = T.t_train + T.t_shap_own + T.t_shap_ref
rows = []
for ds, g in T.groupby("dataset"):
    slope, icpt = np.polyfit(g.n, g.t_total, 1) if len(g) > 2 else (np.nan, g.t_total.mean())
    med = float(g.t_total.median())
    rows.append(dict(dataset=ds, clients=len(g), n_median=int(g.n.median()), t_train_median=g.t_train.median(),
                     t_shap_own_median=g.t_shap_own.median(), t_shap_ref_median=g.t_shap_ref.median(), t_total_median=med,
                     sec_per_1000_rows=slope * 1000, model_kb_median=g.pickle_kb.median(),
                     hours_250_shadows=250 * med / 3600, hours_1000_shadows=1000 * med / 3600, hours_2000_shadows=2000 * med / 3600))
TS = pd.DataFrame(rows); TS.to_csv(f"{OUT}/timing_summary.csv", index=False)
print(TS.round(2).to_string(index=False))""")

code("""# ===== 8. Report and zip (small files only; models stay in /kaggle/working) =====
P = pd.read_csv(f"{OUT}/partitions.csv").drop_duplicates(["dataset", "alpha", "K", "seed", "part"], keep="last")
summ = P.groupby(["dataset", "alpha", "K"])[["acc", "f1_macro", "own_spearman", "ref_spearman", "seconds"]].agg(["mean", "std", "count"])
summ.to_csv(f"{OUT}/partitions_summary.csv")
print(summ.round(4).to_string())
lines = ["# Notebook 02 report", "", f"Run mode {RUN_MODE}; created {datetime.datetime.utcnow().isoformat()}Z; versions {VERSIONS}",
         f"Total time {(time.time() - T_START) / 60:.1f} min", "", "## H4 summary", "", H4.round(4).to_string(), "",
         "## Sanitisation check", "", SAN.to_string(index=False), "", "## Timing", "", TS.round(2).to_string(index=False), "",
         "## Partitions", "", summ.round(4).to_string()]
open(f"{OUT}/nb02_report.md", "w").write("\\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)
rep = f"{WORK}/step2_nb02_report"; os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json") + glob.glob(f"{OUT}/*.npz"):
    shutil.copy(f, rep)
shutil.make_archive(rep, "zip", rep)
print("Download", rep + ".zip", f"({os.path.getsize(rep + '.zip') / 1e6:.1f} MB)")""")
