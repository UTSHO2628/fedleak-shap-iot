CELLS = []
md = lambda s: CELLS.append(("markdown", s))
code = lambda s: CELLS.append(("code", s))

md("""# Paper 2, notebook 01: data preparation (CICIoT2023, UNSW-NB15, Edge-IIoTset)

Builds, for every dataset, four disjoint stratified pools and saves them as parquet:

| pool | share | used for |
|---|---|---|
| `test` | 20% | utility of the federated ensemble (accuracy, macro-F1) |
| `ref` | 300 rows | fixed public reference set (phi on common rows, design note 4) |
| `client` | half of the rest | victim clients (Dirichlet partitions, notebook 02) |
| `aux` | other half | the server's auxiliary data for shadow clients (Step 3) |

Same steps for all three datasets: drop identifier/label columns, canonicalise text placeholders, integer-encode text
columns, cast to float32, replace +-inf by NaN, drop constant columns, drop exact duplicate rows, audit single-column
separators, stratified subsample to `N_MAX` rows, stratified split.

**Kaggle setup.** CPU session, internet not needed. Add as inputs: the CICIoT2023 10% file used in FedSHAP-IDS
(`0.1percent_8classes.csv`), the UNSW-NB15 dataset (`mrwellsdavid/unsw-nb15`) and Edge-IIoTset
(`mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot`). Files are found automatically under
`/kaggle/input`; a dataset whose file is missing is skipped with a message. Run all, then download
`/kaggle/working/step2_nb01_report.zip` and upload it to the project chat. Notebook 02 takes this notebook's output as its input.""")

code("""# ===== 0. Configuration =====
import os
INPUT_ROOT = os.environ.get("FEDLEAK_INPUT_ROOT", "/kaggle/input")
WORK       = os.environ.get("FEDLEAK_WORK", "/kaggle/working")
OUT        = f"{WORK}/fedleak_data"

# Explicit paths override auto-discovery (leave None to search INPUT_ROOT)
PATHS = dict(cic=None, unsw_train=None, unsw_test=None, edge=None)

N_MAX      = 200_000                        # rows kept per dataset after cleaning (stratified); None keeps all
SPLIT      = dict(test=0.20, client=0.40, aux=0.40)
N_REF      = 300                            # fixed public reference set, drawn from the non-test rows
DATA_SEED  = 2027
DEDUP      = True
SEP_THRESHOLD   = 0.999                     # single-column benign-vs-attack accuracy that counts as a label leak
DROP_SEPARATORS = dict(cic=False, unsw=False, edge=True)   # Edge-IIoTset: Galala (arXiv 2608.15761) protocol

CIC_DROP  = ["label", "magnitude"]          # as in FedSHAP-IDS (F = 45)
UNSW_DROP = ["id", "label", "attack_cat"]
EDGE_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
             "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",   # dataset authors' list
             "Attack_label", "Attack_type"]
os.makedirs(OUT, exist_ok=True)""")

code("%%CORE%%")

code("""# ===== 1. Versions and input discovery =====
import glob, json, shutil, datetime, platform, sklearn, scipy, pyarrow
VERSIONS = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, lightgbm=lgb.__version__,
                shap=shap.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__, pyarrow=pyarrow.__version__,
                core=CORE_VERSION)
print(VERSIONS)

def find(pattern):
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))
    return hits[0] if hits else None

def find_ci(substr, ext=".csv"):
    for p in sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "*" + ext), recursive=True)):
        if substr in os.path.basename(p).lower():
            return p
    return None

SRC = dict(cic=PATHS["cic"] or find("0.1percent_8classes.csv"),
           unsw_train=PATHS["unsw_train"] or find_ci("training-set"),
           unsw_test=PATHS["unsw_test"] or find_ci("testing-set"),
           edge=PATHS["edge"] or find("ML-EdgeIIoT-dataset.csv"))
for k, v in SRC.items():
    print(f"{k:11s} {v if v else 'NOT FOUND'}")""")

code("""# ===== 2. Loaders: each returns (feature DataFrame, label strings, info) =====
def to_float_frame(df, info):
    # every non-numeric, non-bool column is text (object in pandas 2, "str" in pandas 3)
    obj = [c for c in df.columns if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))]
    info["text_columns"] = encode_object_columns(df, obj)
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype("int8")
    df = df.astype("float32")
    arr = df.values
    n_inf = int(np.isinf(arr).sum())
    if n_inf:
        arr[np.isinf(arr)] = np.nan
        df = pd.DataFrame(arr, columns=df.columns)
    info["inf_replaced_by_nan"] = n_inf
    info["nan_cells"] = int(np.isnan(df.values).sum())
    return df

def load_cic(path):
    info = dict(source=[path])
    df = pd.read_csv(path, low_memory=False)
    info["rows_read"] = len(df); info["columns_read"] = list(df.columns)
    y = df["label"].astype(str).str.strip().values
    drop = [c for c in CIC_DROP if c in df.columns]
    info["dropped_columns"] = {c: "FedSHAP-IDS feature set" for c in drop}
    df = df.drop(columns=drop)
    return to_float_frame(df, info), y, info

def load_unsw(p_train, p_test):
    info = dict(source=[p_train, p_test])
    parts = []
    for p in (p_train, p_test):
        d = pd.read_csv(p, low_memory=False); d["_file"] = os.path.basename(p); parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    info["rows_read"] = len(df); info["rows_per_file"] = df["_file"].value_counts().to_dict()
    info["columns_read"] = [c for c in df.columns if c != "_file"]
    lab = df["attack_cat"].astype(str).str.strip()
    if "label" in df.columns:
        lab = lab.where(~(lab.isin(["", "nan", "None"]) & (df["label"] == 0)), "Normal")
    y = lab.values
    drop = [c for c in UNSW_DROP if c in df.columns] + ["_file"]
    info["dropped_columns"] = {c: "identifier or label" for c in drop if c != "_file"}
    info["note"] = "training-set and testing-set files pooled, then re-split (one protocol for all datasets)"
    df = df.drop(columns=drop)
    return to_float_frame(df, info), y, info

def load_edge(path):
    info = dict(source=[path])
    df = pd.read_csv(path, low_memory=False, dtype=str)       # read as text so "0" and "0.0" stay visible
    info["rows_read"] = len(df); info["columns_read"] = list(df.columns)
    y = df["Attack_type"].astype(str).str.strip().values
    # artifact check BEFORE canonicalisation: benign-vs-attack purity of the raw spellings "0" vs "0.0"
    is_attack = ~pd.Series(y).str.lower().isin(["normal", "benign"])
    art = {}
    for c in df.columns:
        if c in ("Attack_type", "Attack_label"):
            continue
        s = df[c].astype(str).str.strip()
        z0, z1 = (s == "0").values, (s == "0.0").values
        if z0.sum() and z1.sum():
            art[c] = dict(rows_0=int(z0.sum()), rows_0p0=int(z1.sum()),
                          attack_share_0=float(is_attack[z0].mean()), attack_share_0p0=float(is_attack[z1].mean()))
    info["raw_zero_spellings"] = art
    drop = [c for c in EDGE_DROP if c in df.columns]
    info["dropped_columns"] = {c: ("label" if c.startswith("Attack_") else "identifier/payload (dataset authors' list)") for c in drop}
    df = df.drop(columns=drop)
    # every column is text here: numeric-looking columns become numbers after canonicalisation
    return to_float_frame(df, info), y, info
print("loaders ready")""")

code("""# ===== 3. Common pipeline =====
def prepare(ds, Xdf, y_str, info):
    t0 = time.time()
    classes = sorted(pd.unique(y_str))
    y = pd.Categorical(y_str, categories=classes).codes.astype(np.int16)
    feats = list(Xdf.columns)
    X = Xdf.values.astype(np.float32); del Xdf; gc.collect()
    # constant columns
    const = [f for j, f in enumerate(feats) if np.nanmin(X[:, j]) == np.nanmax(X[:, j]) or np.all(np.isnan(X[:, j]))]
    if const:
        keep = [j for j, f in enumerate(feats) if f not in const]
        X = X[:, keep]; feats = [feats[j] for j in keep]
    info["dropped_columns"].update({c: "constant" for c in const})
    # exact duplicates (features + label)
    if DEDUP:
        d = pd.DataFrame(X); d["_y"] = y
        dup = d.duplicated(keep="first").values; del d
        info["duplicates_removed"] = int(dup.sum())
        info["duplicates_removed_per_class"] = {classes[c]: int(dup[y == c].sum()) for c in range(len(classes))}
        X, y = X[~dup], y[~dup]
    info["rows_after_cleaning"] = int(len(y))
    benign = [i for i, c in enumerate(classes) if re.match(r"^(benign|normal)", c, re.I)]
    benign_idx = benign[0] if benign else None
    # single-column separator audit
    audit = separator_audit(X, y, feats, benign_idx)
    audit.insert(0, "dataset", ds)
    audit.to_csv(f"{OUT}/separator_audit_{ds}.csv", index=False)
    flagged = audit.loc[audit["acc_binary_1col"] >= SEP_THRESHOLD, "feature"].tolist() if benign_idx is not None else []
    info["separators_flagged"] = flagged
    if DROP_SEPARATORS.get(ds) and flagged:
        keep = [j for j, f in enumerate(feats) if f not in flagged]
        X = X[:, keep]; feats = [feats[j] for j in keep]
        info["dropped_columns"].update({c: f"single-column benign/attack accuracy >= {SEP_THRESHOLD}" for c in flagged})
    # stratified subsample
    if N_MAX is not None and len(y) > N_MAX:
        sel = stratified_take(y, N_MAX, DATA_SEED)
        X, y = X[sel], y[sel]
    # pools: test | rest -> ref | client | aux
    test_idx, rest_idx = stratified_parts(y, [SPLIT["test"], 1 - SPLIT["test"]], DATA_SEED)
    ref_local = stratified_take(y[rest_idx], N_REF, DATA_SEED + 1)
    ref_idx = rest_idx[ref_local]
    rest2 = np.setdiff1d(rest_idx, ref_idx)
    c_share = SPLIT["client"] / (SPLIT["client"] + SPLIT["aux"])
    cl_local, aux_local = stratified_parts(y[rest2], [c_share, 1 - c_share], DATA_SEED + 2)
    pools = dict(test=test_idx, ref=ref_idx, client=rest2[cl_local], aux=rest2[aux_local])
    allidx = np.concatenate(list(pools.values()))
    assert len(allidx) == len(np.unique(allidx)) == len(y), "pools overlap or miss rows"
    os.makedirs(f"{OUT}/{ds}", exist_ok=True)
    counts = {}
    for name, idx in pools.items():
        rng = np.random.RandomState(DATA_SEED + 10); idx = idx.copy(); rng.shuffle(idx)   # store shuffled
        df = pd.DataFrame(X[idx], columns=feats); df["y"] = y[idx]
        df.to_parquet(f"{OUT}/{ds}/{name}.parquet", index=False)
        counts[name] = np.bincount(y[idx], minlength=len(classes)).tolist()
    meta = dict(dataset=ds, classes=classes, benign_idx=benign_idx, features=feats, n_features=len(feats),
                counts=counts, n_rows={k: int(len(v)) for k, v in pools.items()}, n_max=N_MAX, split=SPLIT, n_ref=N_REF,
                data_seed=DATA_SEED, dedup=DEDUP, versions=VERSIONS, created=datetime.datetime.utcnow().isoformat() + "Z",
                seconds=round(time.time() - t0, 1), **info)
    json.dump(meta, open(f"{OUT}/{ds}/meta.json", "w"), indent=1, default=str)
    print(f"[{ds}] rows read {info['rows_read']:,} | after cleaning {info['rows_after_cleaning']:,} | kept {len(y):,} | "
          f"F={len(feats)} | C={len(classes)} | {meta['seconds']}s")
    return meta
print("pipeline ready")""")

code("""# ===== 4. Run =====
METAS = {}
if SRC["cic"]:
    t = time.time(); METAS["cic"] = prepare("cic", *load_cic(SRC["cic"])); gc.collect()
else:
    print("CICIoT2023 file not found: skipped")
if SRC["unsw_train"] and SRC["unsw_test"]:
    METAS["unsw"] = prepare("unsw", *load_unsw(SRC["unsw_train"], SRC["unsw_test"])); gc.collect()
else:
    print("UNSW-NB15 files not found: skipped")
if SRC["edge"]:
    METAS["edge"] = prepare("edge", *load_edge(SRC["edge"])); gc.collect()
else:
    print("Edge-IIoTset file not found: skipped (add mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot)")""")

code("""# ===== 5. Report =====
rows = []
for ds, m in METAS.items():
    for i, c in enumerate(m["classes"]):
        r = dict(dataset=ds, cls=c, **{p: m["counts"][p][i] for p in ("test", "ref", "client", "aux")})
        r["share_kept_%"] = round(100 * sum(m["counts"][p][i] for p in m["counts"]) / sum(m["n_rows"].values()), 3)
        r["dups_removed"] = m.get("duplicates_removed_per_class", {}).get(c, 0)
        rows.append(r)
cc = pd.DataFrame(rows); cc.to_csv(f"{OUT}/class_counts.csv", index=False)
pd.set_option("display.width", 200)
print(cc.to_string(index=False))

lines = ["# Notebook 01 data report", "", f"Created {datetime.datetime.utcnow().isoformat()}Z. Versions: {VERSIONS}", ""]
for ds, m in METAS.items():
    lines += [f"## {ds}", "", f"- source: {m['source']}", f"- rows read {m['rows_read']:,}; duplicates removed {m.get('duplicates_removed', 0):,}; "
              f"rows after cleaning {m['rows_after_cleaning']:,}; kept {sum(m['n_rows'].values()):,}",
              f"- pools: {m['n_rows']}", f"- features F = {m['n_features']}; classes C = {len(m['classes'])}; benign = "
              f"{m['classes'][m['benign_idx']] if m['benign_idx'] is not None else 'none'}",
              f"- dropped columns: {m['dropped_columns']}", f"- text columns: {m['text_columns']}",
              f"- inf replaced by NaN: {m['inf_replaced_by_nan']}; NaN cells: {m['nan_cells']}",
              f"- single-column separators (benign/attack acc >= {SEP_THRESHOLD}): {m['separators_flagged']}"]
    if "raw_zero_spellings" in m:
        lines.append(f"- raw '0' vs '0.0' spellings (before canonicalisation): {json.dumps(m['raw_zero_spellings'])}")
    lines.append("")
def md_table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    return "\\n".join([head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])
lines += ["## Class counts per pool", "", md_table(cc)]
open(f"{OUT}/data_report.md", "w").write("\\n".join(lines))
json.dump(VERSIONS, open(f"{OUT}/versions.json", "w"), indent=1)

rep = f"{WORK}/step2_nb01_report"
os.makedirs(rep, exist_ok=True)
for f in glob.glob(f"{OUT}/*.csv") + glob.glob(f"{OUT}/*.md") + glob.glob(f"{OUT}/*.json"):
    shutil.copy(f, rep)
for ds in METAS:
    shutil.copy(f"{OUT}/{ds}/meta.json", f"{rep}/meta_{ds}.json")
shutil.make_archive(rep, "zip", rep)
print("Download", rep + ".zip")""")
