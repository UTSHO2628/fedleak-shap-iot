# ===== fedleak_core.py: shared code for the Paper 2 notebooks =====
# Single source of truth. Notebooks 01 and 02 (and later 03+) embed this file verbatim,
# so victims and shadow clients always run exactly the same protocol code.
#   Part A  FedSHAP-IDS client protocol (from fedshap_ids_revision_part3.ipynb; one bug fix, see train_lgb)
#   Part B  data preparation helpers (cleaning, placeholder canonicalisation, stratified splits, separator audit)
#   Part C  one client upload: model, phi_k (own rows and fixed reference rows), ground truth
#   Part D  server view: parse the LightGBM model string, audit what it carries, H4 estimators, sanitisation
#   Part E  shadow-client sampler (used from Step 3 on)
#   Part F  attack: compact client records, channel features, meta-models, metrics (Step 3 on)
#   0.3.0 = 0.2.1 + Part F; h4_estimates now skips single-leaf trees (it crashed on them; no other change to A to E).
#   Part G  defenses on the uploaded explanation, adaptive attacker, fidelity (Step 5)
#   0.4.0 = 0.3.0 + Part G (Parts A to F unchanged).
#   Part H  ablations: detector utility per federation, shifted auxiliary pool, defense suite, Holm (Step 6)
#   0.5.0 = 0.4.0 + Part H (Parts A to G unchanged).
CORE_VERSION = "0.5.0"

import os, re, gc, io, json, math, time, pickle, gzip, hashlib, warnings
import numpy as np, pandas as pd
import lightgbm as lgb, shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from scipy.optimize import nnls
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- Part A: FedSHAP-IDS protocol
LGB_PARAMS = dict(objective="multiclass", boosting_type="gbdt", n_estimators=200, learning_rate=0.1,
                  num_leaves=63, min_child_samples=20, n_jobs=-1, random_state=42, verbosity=-1)
EARLY_STOP = 20
SHAP_N_CLIENT = 300          # S_k = min(300, n_k) rows per client, as in FedSHAP-IDS
VAL_FRAC = 0.2               # local 80/20 train/validation split
CW = "balanced"              # class weights w_i = n_tr / (C_k * n_tr_{k,y_i})


def dirichlet_split(X, y, n_clients=5, alpha=0.5, seed=42, min_frac=0.0):
    # identical to FedSHAP-IDS (same RNG call order); alpha="iid" is handled by iid_split
    np.random.seed(seed)
    n_classes = int(y.max()) + 1
    client_indices = [[] for _ in range(n_clients)]
    for cls in range(n_classes):
        cls_idx = np.where(y == cls)[0]
        np.random.shuffle(cls_idx)
        p = np.random.dirichlet(alpha * np.ones(n_clients))
        if min_frac > 0:
            p = (1 - n_clients * min_frac) * p + min_frac
        splits = np.concatenate([[0], (np.cumsum(p) * len(cls_idx)).astype(int)])
        for cid in range(n_clients):
            client_indices[cid].extend(cls_idx[splits[cid]:splits[cid + 1]].tolist())
    clients = []
    for cid in range(n_clients):
        idx = np.array(client_indices[cid], dtype=int)
        np.random.shuffle(idx)
        clients.append({"X": X[idx], "y": y[idx], "n": len(idx), "idx": idx})
    return clients


def iid_split(X, y, n_clients=5, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    return [{"X": X[p], "y": y[p], "n": len(p), "idx": p} for p in np.array_split(idx, n_clients)]


def local_split(Xc, yc, seed=42):
    # stratify when every present class has >= 2 rows; drop validation rows of classes absent from training
    counts = np.bincount(yc)
    strat = yc if np.all(counts[counts > 0] >= 2) else None
    Xtr, Xval, ytr, yval = train_test_split(Xc, yc, test_size=VAL_FRAC, random_state=seed, stratify=strat)
    keep = np.isin(yval, np.unique(ytr))
    return Xtr, Xval[keep], ytr, yval[keep]


def train_lgb(Xtr, ytr, Xval=None, yval=None, params=None, class_weight=None, early_stop=True):
    # FIX vs FedSHAP-IDS: the objective is switched to "binary" BEFORE the model is built.
    # In the Paper 1 code the switch came after LGBMClassifier(**p), so a 2-class client crashed
    # with LightGBM 4.6.0 ("Number of classes should be specified ... for multiclass training").
    # Clients with >= 3 classes are unaffected, so Paper 1 results do not change.
    p = dict(LGB_PARAMS if params is None else params)
    if class_weight is not None:
        p["class_weight"] = class_weight
    n_cls = len(np.unique(ytr))
    if n_cls < 2:
        raise ValueError("client has a single class")
    if n_cls == 2:
        p["objective"] = "binary"
    m = lgb.LGBMClassifier(**p)
    if early_stop and Xval is not None and len(yval) > 10 and len(np.unique(yval)) >= 1:
        m.fit(Xtr, ytr, eval_set=[(Xval, yval)],
              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(-1)])
    else:
        m.fit(Xtr, ytr, callbacks=[lgb.log_evaluation(-1)])
    return m


def safe_proba(model, X, n_classes):
    raw = model.predict_proba(X)
    full = np.zeros((len(X), n_classes))
    for ci, cls in enumerate(model.classes_):
        full[:, cls] = raw[:, ci]
    return full


def evaluate(y_true, proba):
    # as FedSHAP-IDS; AUC is NaN (not an error) if a class is missing from y_true
    y_pred = proba.argmax(1)
    out = dict(acc=accuracy_score(y_true, y_pred),
               f1_macro=f1_score(y_true, y_pred, average="macro", zero_division=0),
               f1_weighted=f1_score(y_true, y_pred, average="weighted", zero_division=0))
    try:
        out["auc_macro"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    except ValueError:
        out["auc_macro"] = np.nan
    return out


def ensemble_proba(models, ws, X, n_classes):
    w = np.asarray(ws, float) / np.sum(ws)
    return sum(wk * safe_proba(m, X, n_classes) for wk, m in zip(w, models))


def fidelity(fed, cen, prefix=""):
    # FedSHAP-IDS fidelity measures: SCS (Spearman), Kendall tau, Jaccard@5/10, top-1 match
    from scipy.stats import spearmanr, kendalltau
    fed, cen = np.asarray(fed), np.asarray(cen)
    rho, p = spearmanr(fed, cen); tau, _ = kendalltau(fed, cen)
    top = lambda v, k: set(np.argsort(v)[::-1][:k])
    out = dict(spearman=rho, kendall=tau,
               jaccard5=len(top(fed, 5) & top(cen, 5)) / len(top(fed, 5) | top(cen, 5)),
               jaccard10=len(top(fed, 10) & top(cen, 10)) / len(top(fed, 10) | top(cen, 10)),
               top1_match=int(np.argmax(fed) == np.argmax(cen)))
    return {prefix + k: v for k, v in out.items()}


def shap_rows(model, Xs, n_classes):
    # per-row |SHAP| for every global class: (rows, F, n_classes), NaN for classes the model lacks
    sv = shap.TreeExplainer(model).shap_values(Xs)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:                                   # binary model: one output, same |SHAP| for both classes
        sv = np.repeat(sv[:, :, None], 2, axis=2)
    if sv.shape[0] != len(Xs):
        sv = np.moveaxis(sv, 0, -1)
    a = np.abs(sv)
    out = np.full((len(Xs), a.shape[1], n_classes), np.nan, dtype=np.float32)
    for ci, cls in enumerate(model.classes_):
        out[:, :, cls] = a[:, :, ci]
    return out


def phi_from_rows(R):
    # FedSHAP-IDS phi_k, eq. (3): mean over rows and over the classes the local model has
    return np.nanmean(R, axis=(0, 2))


def per_class_phi(R):
    with np.errstate(all="ignore"):
        return np.nanmean(R, axis=0)                   # (F, C), NaN for absent classes


# ---------------------------------------------------------------- Part B: data preparation helpers
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F]+$")


def canonical_text(v):
    # one spelling per value: "0", "0.0", "0.00", "" and "0x00000000" all become "0".
    # Removes the Edge-IIoTset serialisation artifact (absent field written "0" in the normal
    # branch and "0.0" in the attack branch; Galala, arXiv 2608.15761).
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return "0"
    if _HEX_RE.match(s):
        return str(int(s, 16))
    if _NUM_RE.match(s):
        x = float(s)
        if math.isfinite(x):
            return repr(int(x)) if x == int(x) and abs(x) < 1e15 else repr(x)
    return s


def encode_object_columns(df, cols, max_card=5000):
    # canonicalise, then numeric if every value is numeric, else integer codes (sorted, deterministic)
    report = {}
    for c in cols:
        col = df[c].astype(object)
        lut = {v: canonical_text(v) for v in pd.unique(col)}          # canonicalise each distinct value once
        canon = col.map(lut).astype(object)
        num = pd.to_numeric(canon, errors="coerce")
        if num.notna().all():
            df[c] = num.astype("float32"); report[c] = "numeric_after_canonicalisation"
            continue
        card = canon.nunique()
        if card > max_card:
            df.drop(columns=c, inplace=True); report[c] = f"dropped_high_cardinality_{card}"
            continue
        cats = np.sort(canon.unique())
        df[c] = pd.Categorical(canon, categories=cats).codes.astype("float32")
        report[c] = f"integer_codes_{card}"
    return report


def largest_remainder(total, fracs):
    raw = np.asarray(fracs, float) * total
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base


def stratified_parts(y, sizes, seed):
    # split row indices into parts; sizes are fractions (sum 1) applied per class (exact, robust to tiny classes)
    rng = np.random.RandomState(seed)
    parts = [[] for _ in sizes]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        cuts = np.concatenate([[0], np.cumsum(largest_remainder(len(idx), sizes))])
        for i in range(len(sizes)):
            parts[i].extend(idx[cuts[i]:cuts[i + 1]].tolist())
    return [np.sort(np.array(p, dtype=int)) for p in parts]


def stratified_take(y, n_take, seed):
    # n_take rows with class shares as in y (largest remainder), returns sorted indices
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    want = largest_remainder(n_take, counts / counts.sum())
    take = []
    for c, k in zip(classes, want):
        idx = np.where(y == c)[0]
        take.extend(rng.choice(idx, min(k, len(idx)), replace=False).tolist())
    return np.sort(np.array(take, dtype=int))


def separator_audit(X, y, feat_names, benign_idx, n_max=100_000, seed=0):
    # held-out accuracy of a one-column tree (64 leaves) for benign-vs-attack and for the full label
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y), min(n_max, len(y)), replace=False)
    Xs, ys = X[idx], y[idx]
    yb = (ys != benign_idx).astype(int) if benign_idx is not None else None
    tr, te = stratified_parts(ys, [0.7, 0.3], seed)
    rows = []
    for j, f in enumerate(feat_names):
        col = np.nan_to_num(Xs[:, j:j + 1], nan=-1e30)
        r = dict(feature=f, n_unique=int(len(np.unique(col))))
        t = DecisionTreeClassifier(max_leaf_nodes=64, random_state=0).fit(col[tr], ys[tr])
        r["acc_multiclass_1col"] = float((t.predict(col[te]) == ys[te]).mean())
        if yb is not None:
            t = DecisionTreeClassifier(max_leaf_nodes=64, random_state=0).fit(col[tr], yb[tr])
            r["acc_binary_1col"] = float((t.predict(col[te]) == yb[te]).mean())
            r["binary_majority_baseline"] = float(max(yb[te].mean(), 1 - yb[te].mean()))
        rows.append(r)
    return pd.DataFrame(rows).sort_values("acc_binary_1col" if yb is not None else "acc_multiclass_1col", ascending=False)


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- Part C: one client upload
def client_upload(X, y, n_classes, X_ref=None, class_weight=CW, params=None, shap_n=SHAP_N_CLIENT):
    # Runs the FedSHAP-IDS client exactly (local split, class-balanced LightGBM, phi_k on own rows)
    # and also phi on a fixed public reference set (design note 4). Returns (record, model).
    t0 = time.time()
    Xa, Xv, ya, yv = local_split(X, y, seed=42)
    m = train_lgb(Xa, ya, Xv, yv, params=params, class_weight=class_weight)
    t1 = time.time()
    R_own = shap_rows(m, X[:min(shap_n, len(y))], n_classes)        # client data are already shuffled
    t2 = time.time()
    rec = dict(n=int(len(y)), counts=np.bincount(y, minlength=n_classes).astype(np.int32),
               n_train=int(len(ya)), counts_train=np.bincount(ya, minlength=n_classes).astype(np.int32),
               classes=np.asarray(m.classes_, dtype=np.int16),
               best_iter=int(m.best_iteration_ or m.n_estimators),
               n_trees=int(m.booster_.num_trees()),
               phi_own=phi_from_rows(R_own).astype(np.float32),
               pc_own=per_class_phi(R_own).astype(np.float32))
    if X_ref is not None:
        R_ref = shap_rows(m, X_ref, n_classes)
        rec.update(phi_ref=phi_from_rows(R_ref).astype(np.float32), pc_ref=per_class_phi(R_ref).astype(np.float32))
    t3 = time.time()
    rec["model_str"] = m.booster_.model_to_string()
    rec["pickle_bytes"] = len(pickle.dumps(m))
    rec.update(t_train=t1 - t0, t_shap_own=t2 - t1, t_shap_ref=t3 - t2)
    return rec, m


# ---------------------------------------------------------------- Part D: server view, H4, sanitisation
def parse_model_string(s):
    header, trees, fi, params = {}, [], {}, {}
    section, cur = "header", None
    for line in s.split("\n"):
        if line.startswith("Tree="):
            cur = {"Tree": int(line[5:])}; trees.append(cur); section = "tree"; continue
        if line.strip() == "end of trees":
            section = "after"; continue
        if line.startswith("feature_importances:"):
            section = "fi"; continue
        if line.startswith("parameters:"):
            section = "params"; continue
        if line.startswith("end of parameters"):
            section = "tail"; continue
        if section == "header" and "=" in line:
            k, v = line.split("=", 1); header[k] = v
        elif section == "tree" and "=" in line:
            k, v = line.split("=", 1); cur[k] = v
        elif section == "fi" and "=" in line:
            k, v = line.rsplit("=", 1); fi[k] = float(v)
        elif section == "params" and line.startswith("["):
            k, _, v = line[1:-1].partition(": "); params[k] = v
    return header, trees, fi, params


def _arr(t, key, dt=float):
    v = t.get(key, "").strip()
    return np.array(v.split(), dtype=dt) if v else np.array([], dtype=dt)


def n_candidates(n_train, val_frac=VAL_FRAC):
    # all n with n - ceil(val_frac * n) == n_train (sklearn train_test_split rounding)
    c = int(round(n_train / (1 - val_frac)))
    return [n for n in range(max(1, c - 5), c + 6) if n - math.ceil(val_frac * n) == n_train]


def h4_estimates(model_str, classes, n_classes, lr=None, weighting="balanced"):
    # What the server can read from one uploaded model, without any learning:
    #   C_k and Y_k (num_class, wrapper classes_), n_train (root internal_count of tree 0),
    #   n_k (inverting the 80/20 split), per-class training counts from iteration-0 trees.
    header, trees, fi, params = parse_model_string(model_str)
    ntpi = int(header["num_tree_per_iteration"])
    C = len(classes)
    if lr is None:
        lr = float(params.get("learning_rate", LGB_PARAMS["learning_rate"]))
    t0 = trees[0]
    ic = _arr(t0, "internal_count", int)
    n_train_hat = int(ic[0]) if len(ic) else int(_arr(t0, "leaf_count", int).sum())
    cands = n_candidates(n_train_hat)
    out = dict(C_hat=C, n_train_hat=n_train_hat, n_hat=float(np.mean(cands)) if cands else n_train_hat / (1 - VAL_FRAC),
               n_cands=len(cands))
    est_pure = np.zeros(n_classes); est_ls = np.zeros(n_classes)
    if ntpi > 1:                                                   # multiclass softmax, one tree per class
        b = math.log(1.0 / C) if weighting == "balanced" else None
        for ci in range(ntpi):
            t = trees[ci]
            m = _arr(t, "leaf_count"); H = _arr(t, "leaf_weight"); v = _arr(t, "leaf_value")
            if weighting == "balanced" and not (len(m) == len(H) == len(v) > 0):
                est_pure[classes[ci]] = est_ls[classes[ci]] = np.nan   # single-leaf tree: no counts written, no information
            elif weighting == "balanced":
                f = np.clip(((v - b) / lr + 1.0) / C, 0, 1)           # class-ci share of the weight in each leaf
                W = C * H                                              # total sample weight in each leaf
                j = int(np.argmax(f))
                est_pure[classes[ci]] = n_train_hat * m[j] / (C * W[j] * max(f[j], 1e-12)) if W[j] > 0 else np.nan
                u, _ = nnls(np.stack([f * W, (1 - f) * W], 1), m)
                est_ls[classes[ci]] = u[0] * n_train_hat / C
            else:                                                       # unweighted: boost_from_average puts log(prior) at the root
                iv = _arr(t, "internal_value")
                p = math.exp(iv[0]) if len(iv) else np.nan
                est_pure[classes[ci]] = est_ls[classes[ci]] = p * n_train_hat
    else:                                                          # binary objective (2-class client)
        m = _arr(t0, "leaf_count"); H = _arr(t0, "leaf_weight"); v = _arr(t0, "leaf_value")
        if weighting == "balanced" and len(m) == len(H) == len(v) > 0:
            W = 4 * H
            fpos = np.clip((v / (2 * lr) + 1) / 2, 0, 1)
            for cls_i, f in ((1, fpos), (0, 1 - fpos)):
                j = int(np.argmax(f))
                est_pure[classes[cls_i]] = n_train_hat * m[j] / (2 * W[j] * max(f[j], 1e-12)) if W[j] > 0 else np.nan
                u, _ = nnls(np.stack([f * W, (1 - f) * W], 1), m)
                est_ls[classes[cls_i]] = u[0] * n_train_hat / 2
    for name, e in (("pure", est_pure), ("ls", est_ls)):
        e = np.where(np.isfinite(e), e, 0)
        if e.sum() > 0:
            e = e / e.sum() * n_train_hat                           # counts sum to n_train
        out[f"counts_train_{name}"] = e
    out["feature_importance_split"] = fi
    out["feature_infos"] = header.get("feature_infos", "")
    return out


SANITISE_KEYS = ("leaf_weight", "leaf_count", "internal_value", "internal_weight", "internal_count", "split_gain")


def sanitise_model_string(s):
    # zero every per-node statistic that prediction does not use; blank feature ranges and importances.
    out, section = [], "header"
    for line in s.split("\n"):
        if line.startswith("Tree="):
            section = "tree"
        elif line.startswith("feature_importances:"):
            section = "fi"; out.append(line); continue
        elif line.startswith("parameters:"):
            section = "params"
        if section == "header" and line.startswith("tree_sizes="):
            continue                                               # sizes change; LightGBM then parses trees sequentially
        if section == "header" and line.startswith("feature_infos="):
            k = len(line.split("=", 1)[1].split())
            line = "feature_infos=" + " ".join(["none"] * k)
        elif section == "tree" and "=" in line:
            k, v = line.split("=", 1)
            if k in SANITISE_KEYS:
                n = len(v.split())
                line = k + "=" + " ".join(["0"] * n)
        elif section == "fi":
            if "=" in line:
                continue                                           # drop split-count importances
            section = "after_fi"
        out.append(line)
    return "\n".join(out)


def model_leak_inventory(model, rec):
    # what each uploaded artifact carries (one row per field); used for server_view_audit.csv
    s = rec["model_str"]
    header, trees, fi, params = parse_model_string(s)
    keys = sorted(set(k for t in trees for k in t.keys()))
    rows = []
    add = lambda art, field, size, reveals, needed: rows.append(dict(artifact=art, field=field, size=size, reveals=reveals,
                                                                      needed_by_server=needed))
    add("phi_k", "float32[F]", f"{rec['phi_own'].nbytes} B", "mean |TreeSHAP| per feature over own rows (target of this paper)", "yes (eq. 4)")
    add("n_k", "int", "8 B", "client size directly", "yes (weights n_k/N)")
    add("n_k,c (class-aware only)", "int[C]", f"{8 * len(rec['counts'])} B", "exact class counts", "only for eq. 5")
    data_fields = {"_classes": "Y_k, classes present", "_class_map": "Y_k", "_n_classes": "C_k = |Y_k|",
                   "_le": "label encoder fitted on Y_k", "_evals_result": "validation log-loss after every round",
                   "_best_score": "best validation log-loss", "_best_iteration": "early-stopping round",
                   "_n_features": "F", "_n_features_in": "F"}
    hyper = []
    for k in sorted(vars(model)):
        if k == "_Booster":
            continue
        if k in data_fields:
            r = repr(getattr(model, k))
            add("model wrapper (pickle)", k, f"{len(r)} chars", data_fields[k] + " | " + r[:60],
                "yes" if k in ("_classes", "_class_map", "_n_classes", "_le") else "no")
        else:
            hyper.append(k)
    add("model wrapper (pickle)", f"hyperparameters ({len(hyper)} fields)", "", "training recipe (public in the threat model)", "no")
    add("model string", "num_class / num_tree_per_iteration", header.get("num_class", ""), "C_k = |Y_k|", "yes")
    add("model string", "feature_infos", f"{len(header.get('feature_infos', ''))} chars", "min:max of every feature on the client's training rows", "no")
    add("model string", "tree_sizes", f"{len(trees)} trees", "number of boosting rounds kept (early stopping point)", "yes")
    for k in keys:
        if k == "Tree":
            continue
        used = k in ("num_leaves", "num_cat", "split_feature", "threshold", "decision_type", "left_child", "right_child",
                     "leaf_value", "shrinkage", "is_linear", "cat_boundaries", "cat_threshold")
        what = {"leaf_count": "records per leaf (tree 0 root -> n_train)", "internal_count": "records per internal node; root = n_train",
                "leaf_weight": "sum of hessians per leaf; with class weights -> per-class counts",
                "internal_weight": "sum of hessians per node", "internal_value": "node outputs; unweighted training: tree-0 root = log class prior",
                "split_gain": "gain per split", "leaf_value": "leaf outputs; iteration 0 gives class share per leaf",
                "threshold": "split thresholds lie between observed values"}.get(k, "")
        add("model string / per tree", k, "", what, "yes" if used else "no")
    add("model string", "feature_importances", f"{len(fi)} entries", "split-count importance per feature (a second explanation vector)", "no")
    add("model string", "parameters", f"{len(params)} entries", "training recipe (learning rate, seeds, num_class)", "no")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Part E: shadow-client sampler (Step 3+)
def sample_client_from_pool(y_pool, class_counts, rng):
    # indices of a client with the given per-class counts; without replacement when the pool allows it
    idx = []
    for c, k in enumerate(class_counts):
        if k <= 0:
            continue
        cand = np.where(y_pool == c)[0]
        if len(cand) == 0:
            continue
        idx.extend(rng.choice(cand, int(k), replace=k > len(cand)).tolist())
    idx = np.array(idx, dtype=int)
    rng.shuffle(idx)
    return idx


def shadow_partition(y_pool, K, alpha, rng_seed):
    # "virtual client" shadows: Dirichlet-partition the auxiliary pool with the victim procedure
    return dirichlet_split(np.zeros((len(y_pool), 1), np.float32), y_pool, K, alpha, rng_seed)


# ---------------------------------------------------------------- Part F: attack (Step 3 on)
# Shadow clients and victims go through the same client_upload(); the attacker trains meta-models on shadows only.
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.base import clone
from scipy.stats import wilcoxon, spearmanr, mannwhitneyu

REC_KEYS = ("n", "n_train", "counts", "counts_train", "best_iter", "n_trees", "phi_own", "phi_ref",
            "pc_own", "pc_ref", "pickle_bytes", "t_train", "t_shap_own", "t_shap_ref")


def compact_record(rec, model, X_probe, n_classes, with_h4=False):
    # server-visible fields of one client (phi, n_k, model features) plus its ground truth; no model is kept
    out = {k: rec[k] for k in REC_KEYS if k in rec}
    out["classes_mask"] = np.isin(np.arange(n_classes), rec["classes"])
    t = time.time()
    out["probe_mean"] = safe_proba(model, X_probe, n_classes).mean(0).astype(np.float32)   # black-box query (sanitised M)
    out["t_probe"] = time.time() - t
    if with_h4:                                                       # closed-form read-out from the full model (H4)
        try:
            h = h4_estimates(rec["model_str"], rec["classes"], n_classes)
            out["h4_n_hat"] = float(h["n_hat"])
            out["h4_counts_train"] = np.asarray(h["counts_train_pure"], np.float32)
        except Exception as e:                                        # never let the read-out stop a long run
            print("h4_estimates failed:", type(e).__name__, e)
            out["h4_n_hat"] = np.nan
            out["h4_counts_train"] = np.full(n_classes, np.nan, np.float32)
    return out


def run_split(splits, n_classes, X_ref, X_probe, with_h4=False):
    # every client of one partition through the FedSHAP-IDS client code
    recs, used, skipped = [], [], []
    for k, cl in enumerate(splits):
        if cl["n"] == 0 or len(np.unique(cl["y"])) < 2:
            skipped.append((k, "single class or empty")); continue
        try:
            rec, mod = client_upload(cl["X"], cl["y"], n_classes, X_ref=X_ref)
        except ValueError as e:
            skipped.append((k, str(e))); continue
        recs.append(compact_record(rec, mod, X_probe, n_classes, with_h4)); used.append(k)
        del mod, rec
    gc.collect()
    return recs, used, skipped


def stack_records(recs, extra=None):
    D = {k: np.stack([np.asarray(r[k]) for r in recs]) for k in recs[0]}
    for k, v in (extra or {}).items():
        D[k] = np.asarray(v)
    return D


def load_chunks(paths):
    parts = [dict(np.load(p, allow_pickle=False)) for p in sorted(paths)]
    if not parts:
        return None
    keys = set.intersection(*[set(p) for p in parts])
    return {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}


def _shape_scale(P):
    # explanation vector -> its shape (shares, sum 1) and its scale (log of the total)
    P = np.nan_to_num(np.clip(np.asarray(P, float), 0, None))
    s = P.sum(1, keepdims=True)
    return np.hstack([P / np.maximum(s, 1e-12), np.log(s + 1e-12)])


def _col(v):
    return np.asarray(v, float).reshape(-1, 1)


def _model_feats(D):
    return np.hstack([D["probe_mean"], D["classes_mask"].astype(float), np.log(_col(D["n_trees"])), np.log(_col(D["best_iter"]))])


CHANNELS = {
    # what the server sees in each setting
    "n":    lambda D: np.log(_col(D["n"])),                                           # n_k only (baseline for S1)
    "E":    lambda D: _shape_scale(D["phi_own"]),                                     # S2: explanation only
    "Eref": lambda D: _shape_scale(D["phi_ref"]),                                     # S2 variant: phi on the public ref set
    "E+n":  lambda D: np.hstack([_shape_scale(D["phi_own"]), np.log(_col(D["n"]))]),  # S1 without the model
    "Ms":   _model_feats,                                                             # sanitised model: probe outputs, classes_, tree count
    "E+Ms": lambda D: np.hstack([_shape_scale(D["phi_own"]), _model_feats(D)]),
}


def targets(D, rare_classes, thresholds=(1, 20)):
    T = {"T1": D["counts"] / D["counts"].sum(1, keepdims=True),         # class proportions
         "T3": np.log(D["n"].astype(float))}                            # client size (log)
    for c in rare_classes:
        for th in thresholds:
            T[f"T2_c{c}_ge{th}"] = (D["counts"][:, c] >= th).astype(int)  # holds >= th records of rare class c
    return T


def closed_form_M(D, rare_classes, thresholds=(1, 20)):
    # channel M (full model), no learning: H4 read-outs
    ct = np.clip(np.asarray(D["h4_counts_train"], float), 0, None)
    full = ct / (1 - VAL_FRAC)
    out = {"T1": ct / np.maximum(ct.sum(1, keepdims=True), 1e-12), "T3": np.log(np.asarray(D["h4_n_hat"], float))}
    for c in rare_classes:
        for th in thresholds:
            mask = D["classes_mask"][:, c].astype(float)
            out[f"T2_c{c}_ge{th}"] = mask + 1e-6 * full[:, c] if th <= 1 else mask * full[:, c]
    return out


def candidates(kind, seed=0):
    if kind == "reg":
        return {"ridge1": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                "ridge10": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
                "et": ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)}
    return {"lr1": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
            "lr0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
            "et": ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=seed)}


def _post_T1(P):
    P = np.clip(np.asarray(P, float), 0, None)
    s = P.sum(1, keepdims=True)
    return np.where(s > 0, P / np.maximum(s, 1e-12), 1.0 / P.shape[1])


def predict_any(model, X, target):
    if target.startswith("T2"):
        return model.predict_proba(X)[:, 1]
    P = model.predict(X)
    return _post_T1(P) if target == "T1" else P


def _cv_loss(target, y, pred):
    if target == "T1":
        return float(np.abs(pred - y).mean())
    if target == "T3":
        return float(np.abs(pred - y).mean())
    return -float(roc_auc_score(y, pred))                                 # lower is better everywhere


def fit_select(X, y, target, folds=5, seed=0):
    # meta-model chosen by K-fold CV on the shadows only; victims are never used for any choice
    kind = "clf" if target.startswith("T2") else "reg"
    if kind == "clf":
        nmin = int(min(np.sum(y == 1), np.sum(y == 0)))
        if nmin < 3:
            return None, {"model": None, "note": f"shadows hold only {nmin} of the minority label"}
        splits = list(StratifiedKFold(min(folds, nmin), shuffle=True, random_state=seed).split(X, y))
    else:
        splits = list(KFold(folds, shuffle=True, random_state=seed).split(X))
    cv = {}
    for name, est in candidates(kind, seed).items():
        cv[name] = float(np.mean([_cv_loss(target, y[te], predict_any(clone(est).fit(X[tr], y[tr]), X[te], target))
                                  for tr, te in splits]))
    best = min(cv, key=cv.get)
    return clone(candidates(kind, seed)[best]).fit(X, y), {"model": best, **{f"cv_{k}": v for k, v in cv.items()}}


def boot_ci(stat, n, B=2000, seed=0, level=0.95):
    rng = np.random.RandomState(seed)
    vals = [v for v in (stat(rng.randint(0, n, n)) for _ in range(B)) if v is not None and np.isfinite(v)]
    if len(vals) < B // 2:
        return np.nan, np.nan
    a = 100 * (1 - level) / 2
    return tuple(float(x) for x in np.percentile(vals, [a, 100 - a]))


def paired_report(err_a, err_b, seed=0):
    # per-victim errors, attack (a) vs baseline (b): victims are the test unit (paired Wilcoxon, bootstrap CI)
    err_a, err_b = np.asarray(err_a, float), np.asarray(err_b, float)
    d = err_a - err_b
    try:
        p = float(wilcoxon(err_a, err_b).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    lo, hi = boot_ci(lambda i: d[i].mean(), len(d), seed=seed)
    return dict(err=float(err_a.mean()), err_base=float(err_b.mean()),
                rel_reduction=float(1 - err_a.mean() / max(err_b.mean(), 1e-12)),
                wilcoxon_p=p, diff_ci_lo=lo, diff_ci_hi=hi, n_victims=int(len(d)))


def _auc_rank(y, s):
    # Mann-Whitney form of the AUC (ties count one half); same value as roc_auc_score, much faster in a bootstrap
    from scipy.stats import rankdata
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return None
    return float((rankdata(s)[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auc_report(y, s, seed=0):
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if min(npos, nneg) == 0:
        return dict(auc=np.nan, auc_ci_lo=np.nan, auc_ci_hi=np.nan, auc_p=np.nan, n_pos=npos, n_neg=nneg)
    lo, hi = boot_ci(lambda i: _auc_rank(y[i], s[i]), len(y), seed=seed)
    p = float(mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").pvalue)   # H0: AUC = 0.5
    return dict(auc=float(roc_auc_score(y, s)), auc_ci_lo=lo, auc_ci_hi=hi, auc_p=p, n_pos=npos, n_neg=nneg)


def run_attacks(S, V, rare_classes, groups, thresholds=(1, 20), folds=5, seed=0,
                chan_T1=("n", "E", "Eref", "E+n", "Ms", "E+Ms"), chan_T2=("n", "E", "Eref", "E+n", "Ms", "E+Ms"),
                chan_T3=("E", "Eref", "Ms", "E+Ms")):
    # S: shadow arrays (attacker's training set), V: victim arrays; groups: {name: boolean mask over victims}
    TS, TV = targets(S, rare_classes, thresholds), targets(V, rare_classes, thresholds)
    nv = len(TV["T3"])
    preds = {"T1|prior": np.repeat(TS["T1"].mean(0, keepdims=True), nv, 0),     # prior-mean baseline (from shadows)
             "T3|prior": np.full(nv, float(np.median(TS["T3"])))}
    sel = []
    jobs = [("T1", c) for c in chan_T1] + [("T3", c) for c in chan_T3] + \
           [(t, c) for t in TS if t.startswith("T2") for c in chan_T2]
    for tgt, ch in jobs:
        m, info = fit_select(CHANNELS[ch](S), TS[tgt], tgt, folds, seed)
        sel.append(dict(target=tgt, channel=ch, shadow_pos_rate=float(TS[tgt].mean()) if tgt.startswith("T2") else np.nan, **info))
        if m is not None:
            preds[f"{tgt}|{ch}"] = predict_any(m, CHANNELS[ch](V), tgt)
    if "h4_counts_train" in V:
        for t, v in closed_form_M(V, rare_classes, thresholds).items():
            preds[f"{t}|M"] = v
    r1, r2, r3 = [], [], []
    for g, mask in groups.items():
        if mask.sum() < 3:
            continue
        e1b = np.abs(preds["T1|prior"][mask] - TV["T1"][mask]).mean(1)
        e3b = np.abs(preds["T3|prior"][mask] - TV["T3"][mask])
        for key, P in preds.items():
            tgt, ch = key.split("|")
            if tgt == "T1":
                e = np.abs(P[mask] - TV["T1"][mask]).mean(1)
                r1.append(dict(group=g, channel=ch, **paired_report(e, e1b, seed)))
            elif tgt == "T3":
                e = np.abs(P[mask] - TV["T3"][mask])
                ape = np.abs(np.exp(P[mask]) / np.exp(TV["T3"][mask]) - 1)
                rho = float(spearmanr(P[mask], TV["T3"][mask]).statistic) if ch != "prior" else np.nan
                r3.append(dict(group=g, channel=ch, median_ape_n=float(np.median(ape)), spearman=rho, **paired_report(e, e3b, seed)))
            else:
                c, th = int(tgt.split("_")[1][1:]), int(tgt.split("ge")[1])
                r2.append(dict(group=g, target=tgt, cls=c, ge=th, channel=ch, **auc_report(TV[tgt][mask], P[mask], seed)))
    return pd.DataFrame(r1), pd.DataFrame(r2), pd.DataFrame(r3), pd.DataFrame(sel), preds


def go_no_go(r1, r2, t1_group="alpha0.5", channel="E", rel=0.20, p=0.01, auc=0.70, min_lab=5):
    # pilot rule (Step 3 of the brief): does the explanation alone clearly beat the prior-mean baseline?
    t1 = r1[(r1.group == t1_group) & (r1.channel == channel)]
    t2 = r2[(r2.channel == channel) & (r2.group != "all") & (r2.n_pos >= min_lab) & (r2.n_neg >= min_lab)]
    t2 = t2.sort_values("auc", ascending=False)
    t1_go = bool(len(t1) and t1.rel_reduction.iloc[0] >= rel and t1.wilcoxon_p.iloc[0] < p)
    t2_go = bool(len(t2) and t2.auc.iloc[0] >= auc and t2.auc_ci_lo.iloc[0] > 0.5)
    weak = bool((len(t1) and t1.rel_reduction.iloc[0] > 0 and t1.wilcoxon_p.iloc[0] < 0.05) or
                (len(t2) and t2.auc_ci_lo.iloc[0] > 0.5))
    verdict = "GO" if (t1_go or t2_go) else ("WEAK" if weak else "NO-GO")
    info = dict(verdict=verdict, t1_go=t1_go, t2_go=t2_go,
                t1_rel_reduction=float(t1.rel_reduction.iloc[0]) if len(t1) else np.nan,
                t1_wilcoxon_p=float(t1.wilcoxon_p.iloc[0]) if len(t1) else np.nan,
                t2_best=(f"{t2['cls_name'].iloc[0] if 'cls_name' in t2.columns else t2['target'].iloc[0]} "
                         f">={t2['ge'].iloc[0]} {t2['group'].iloc[0]}" if len(t2) else ""),
                t2_best_auc=float(t2.auc.iloc[0]) if len(t2) else np.nan,
                t2_best_ci_lo=float(t2.auc_ci_lo.iloc[0]) if len(t2) else np.nan)
    return verdict, info

# ---------------------------------------------------------------- Part G: defenses (Step 5)
# In S2 a client uploads a transformed phi_k instead of phi_k. Every defense below changes only what the client sends;
# the client's detector is untouched, so detection accuracy does not change.
# dp_rec (record-level DP of the averaging step): the per-record vectors v_r (mean |SHAP| over the client's classes; phi_k
#   is their mean over the m = min(300, n_k) rows) are clipped to L1 norm C and averaged; Laplace noise of scale
#   2C / (m eps) is added to each coordinate (replace-one L1 sensitivity of the clipped mean is 2C / m). The model is
#   treated as fixed: the guarantee covers the attribution averaging, not model training.
# dp_up (upload-level DP): the whole phi_k is clipped to L1 norm C_up and Laplace noise of scale 2 C_up / eps is added,
#   so the client's entire upload is the protected unit.
# Clip bounds are public constants, set from calibration clients trained on the auxiliary pool (calibrate_clips).
from scipy.spatial.distance import jensenshannon
import zlib


def clipped_mean(Vr, C):
    # mean of the per-record vectors after scaling each to L1 norm <= C (rows of Vr are >= 0)
    Vr = np.asarray(Vr, float)
    return (Vr * np.minimum(1.0, C / np.maximum(Vr.sum(1), 1e-12))[:, None]).mean(0)


def client_upload_dp(X, y, n_classes, clips=(), class_weight=CW, params=None, shap_n=SHAP_N_CLIENT, return_norms=False):
    # The client_upload client (same split, model and rows, so phi_own is identical) plus per-record clipped means.
    t0 = time.time()
    Xa, Xv, ya, yv = local_split(X, y, seed=42)
    m = train_lgb(Xa, ya, Xv, yv, params=params, class_weight=class_weight)
    t1 = time.time()
    R = shap_rows(m, X[:min(shap_n, len(y))], n_classes)
    t2 = time.time()
    with np.errstate(all="ignore"):
        Vr = np.nanmean(R, axis=2).astype(np.float64)                      # v_r, one row per record
    norms = Vr.sum(1)                                                      # L1 norms (entries are >= 0)
    F = R.shape[1]
    clip = np.stack([clipped_mean(Vr, C) for C in clips]) if len(clips) else np.zeros((0, F))
    rec = dict(n=int(len(y)), counts=np.bincount(y, minlength=n_classes).astype(np.int32),
               n_train=int(len(ya)), counts_train=np.bincount(ya, minlength=n_classes).astype(np.int32),
               classes_mask=np.isin(np.arange(n_classes), m.classes_),
               best_iter=int(m.best_iteration_ or m.n_estimators), n_trees=int(m.booster_.num_trees()),
               phi_own=phi_from_rows(R).astype(np.float32), m_rows=int(len(Vr)),
               phi_clip=clip.astype(np.float32), norm_q=np.quantile(norms, [0.1, 0.5, 0.9]).astype(np.float32),
               t_train=t1 - t0, t_shap_own=t2 - t1)
    del m
    return (rec, norms) if return_norms else rec


def run_split_dp(splits, n_classes, clips):
    # every client of one partition through client_upload_dp; same skip rule as run_split, so the same clients are used
    recs, used, skipped = [], [], []
    for k, cl in enumerate(splits):
        if cl["n"] == 0 or len(np.unique(cl["y"])) < 2:
            skipped.append((k, "single class or empty")); continue
        try:
            recs.append(client_upload_dp(cl["X"], cl["y"], n_classes, clips)); used.append(k)
        except ValueError as e:
            skipped.append((k, str(e)))
    gc.collect()
    return recs, used, skipped


def calibrate_clips(X, y, n_classes, K, alphas, n_parts, seed0, qs=(0.5, 0.9)):
    # public clip bounds from calibration clients on the auxiliary pool: record-level C = quantiles of the per-record
    # L1 norms; upload-level C_up = median L1 norm of phi_k
    norms, ups = [], []
    for j in range(n_parts):
        for cl in dirichlet_split(X, y, K, alphas[j % len(alphas)], seed0 + j):
            if cl["n"] == 0 or len(np.unique(cl["y"])) < 2:
                continue
            try:
                rec, nr = client_upload_dp(cl["X"], cl["y"], n_classes, (), return_norms=True)
            except ValueError:
                continue
            norms.append(nr); ups.append(float(rec["phi_own"].sum()))
    allr = np.concatenate(norms)
    return dict(C_rec={f"q{int(round(100 * q))}": float(np.quantile(allr, q)) for q in qs}, C_up=float(np.median(ups)),
                n_clients=len(ups), n_rows=int(len(allr)))


def central_phi(X, y, n_classes, n_rows=2000, seed=0):
    # centralized reference: one class-balanced model on the union of all client data, mean |SHAP| over sampled rows
    Xa, Xv, ya, yv = local_split(X, y, seed=42)
    m = train_lgb(Xa, ya, Xv, yv, class_weight=CW)
    idx = np.random.RandomState(seed).choice(len(y), min(n_rows, len(y)), replace=False)
    return phi_from_rows(shap_rows(m, X[idx], n_classes)).astype(np.float32)


def defense_names(eps_rec=(0.1, 0.3, 1, 3, 10), eps_up=(1, 10, 100, 1000), clip_keys=("q50", "q90")):
    names = ["none", "shape", "rank", "topk_idx_k5", "topk_idx_k10", "topk_val_k5", "topk_val_k10",
             "quant_b8", "quant_b4", "quant_b2", "quant_b1", "secagg"]
    for q in clip_keys:
        names += [f"dp_rec_{q}_epsinf"] + [f"dp_rec_{q}_eps{e:g}" for e in eps_rec]
    return names + [f"dp_up_eps{e:g}" for e in eps_up]


def noise_rng(*parts):
    return np.random.default_rng(zlib.crc32("|".join(str(p) for p in parts).encode()))


def _rank_desc(P):
    return (np.argsort(np.argsort(-P, axis=1, kind="stable"), axis=1) + 1).astype(float)     # 1 = most important


def _topk_mask(P, k):
    M = np.zeros(P.shape, dtype=bool)
    np.put_along_axis(M, np.argsort(-P, axis=1, kind="stable")[:, :k], True, axis=1)
    return M


def partition_mean(P, pid):
    out = np.empty_like(P)
    for g in np.unique(pid):
        sel = pid == g
        out[sel] = P[sel].mean(0)
    return out


def defend(D, name, calib, rng):
    # what the server receives from each client under defense `name` (rows = clients)
    P = np.asarray(D["phi_own"], float)
    if name == "none":
        return P
    if name == "shape":                                                   # scale withheld
        return P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    if name.startswith("quant_b"):                                        # b-bit uniform levels of phi / max(phi)
        L = 2 ** int(name[7:]) - 1
        return np.round(P / np.maximum(P.max(1, keepdims=True), 1e-12) * L)
    if name == "rank":
        return _rank_desc(P)
    if name.startswith("topk_idx_k"):                                     # only which features are in the top k
        return _topk_mask(P, int(name[10:])).astype(float)
    if name.startswith("topk_val_k"):                                     # top-k (index, value) pairs
        return np.where(_topk_mask(P, int(name[10:])), P, 0.0)
    if name.startswith("dp_rec_"):
        q, e = name[7:].split("_eps")
        ci = list(calib["C_rec"]).index(q)
        Pc = np.asarray(D["phi_clip"], float)[:, ci, :]
        if e == "inf":                                                    # clipping alone, no noise
            return Pc
        b = 2.0 * calib["C_rec"][q] / (np.asarray(D["m_rows"], float) * float(e))
        return Pc + rng.laplace(0.0, 1.0, size=Pc.shape) * b[:, None]
    if name.startswith("dp_up_eps"):
        C = calib["C_up"]
        Pc = P * np.minimum(1.0, C / np.maximum(P.sum(1, keepdims=True), 1e-12))
        return Pc + rng.laplace(0.0, 2.0 * C / float(name[9:]), size=P.shape)
    if name == "secagg":                                                  # server sees only the partition's sum
        return partition_mean(P, np.asarray(D["_pid"]))
    raise ValueError(f"unknown defense {name}")


def defended_features(Pd, name):
    X = _shape_scale(Pd)
    if name.startswith("dp_"):                                            # noisy release: the attacker also gets raw signed values
        X = np.hstack([X, np.asarray(Pd, float)])
    return X


def aggregate_release(Pd, name):
    # server-side global explanation of one federation from the defended uploads (plain mean: n_k is withheld in S2)
    Pd = np.asarray(Pd, float)
    if name == "rank":                                                    # Borda score, higher = more important
        return (Pd.shape[1] + 1 - Pd).mean(0)
    return Pd.mean(0)


def tpr_at_fpr(y, s, fpr=0.01):
    # TPR at the strictest threshold that keeps the false-positive rate <= fpr (with < 100 negatives: zero false positives)
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    neg, pos = np.sort(s[y == 0])[::-1], s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    k = int(np.floor(fpr * len(neg)))
    return float((pos > neg[k]).mean()) if k < len(neg) else 1.0


def _serial(model):
    # a forest adds its trees' outputs in thread order, so near-tied scores can swap between runs; predicting with one
    # thread makes every prediction, and so every AUC and model choice, bit-reproducible
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(est, (ExtraTreesRegressor, ExtraTreesClassifier)):
        est.set_params(n_jobs=1)
    return model


def predict_det(model, X, target):
    return predict_any(_serial(model), X, target)


def fit_select_det(X, y, target, folds=5, seed=0):
    # fit_select with reproducible predictions (fits stay parallel: each tree's seed is drawn before the fit)
    kind = "clf" if target.startswith("T2") else "reg"
    if kind == "clf":
        nmin = int(min(np.sum(y == 1), np.sum(y == 0)))
        if nmin < 3:
            return None, {"model": None, "note": f"shadows hold only {nmin} of the minority label"}
        splits = list(StratifiedKFold(min(folds, nmin), shuffle=True, random_state=seed).split(X, y))
    else:
        splits = list(KFold(folds, shuffle=True, random_state=seed).split(X))
    cv = {}
    for name, est in candidates(kind, seed).items():
        cv[name] = float(np.mean([_cv_loss(target, y[te], predict_det(clone(est).fit(X[tr], y[tr]), X[te], target))
                                  for tr, te in splits]))
    best = min(cv, key=cv.get)
    return _serial(clone(candidates(kind, seed)[best]).fit(X, y)), {"model": best, **{f"cv_{k}": v for k, v in cv.items()}}


def attack_matrix(XS, XV, S, V, rare_classes, groups, thresholds=(1, 20), folds=5, seed=0, models=None):
    # run_attacks for one given feature matrix (a defended explanation). models=None: meta-models chosen by CV on the
    # shadows (adaptive attacker); models=dict: those fitted models applied as they are (non-adaptive attacker).
    TS, TV = targets(S, rare_classes, thresholds), targets(V, rare_classes, thresholds)
    nv = len(TV["T3"])
    prior = {"T1": np.repeat(TS["T1"].mean(0, keepdims=True), nv, 0), "T3": np.full(nv, float(np.median(TS["T3"])))}
    preds, sel, fitted = {}, [], {}
    for tgt in TS:
        if models is None:
            m, info = fit_select_det(XS, TS[tgt], tgt, folds, seed)
            sel.append(dict(target=tgt, shadow_pos_rate=float(TS[tgt].mean()) if tgt.startswith("T2") else np.nan, **info))
        else:
            m = models.get(tgt)
        if m is not None:
            preds[tgt] = predict_det(m, XV, tgt); fitted[tgt] = m
    r1, r2, r3 = [], [], []
    for g, mask in groups.items():
        if mask.sum() < 3:
            continue
        if "T1" in preds:
            e = np.abs(preds["T1"][mask] - TV["T1"][mask]).mean(1)
            eb = np.abs(prior["T1"][mask] - TV["T1"][mask]).mean(1)
            js = jensenshannon(preds["T1"][mask], TV["T1"][mask], base=2, axis=1) ** 2
            jb = jensenshannon(prior["T1"][mask], TV["T1"][mask], base=2, axis=1) ** 2
            r1.append(dict(group=g, jsd=float(np.mean(js)), jsd_base=float(np.mean(jb)), **paired_report(e, eb, seed)))
        if "T3" in preds:
            e = np.abs(preds["T3"][mask] - TV["T3"][mask]); eb = np.abs(prior["T3"][mask] - TV["T3"][mask])
            ape = np.abs(np.exp(preds["T3"][mask] - TV["T3"][mask]) - 1)
            rho = float(spearmanr(preds["T3"][mask], TV["T3"][mask]).statistic)
            r3.append(dict(group=g, median_ape_n=float(np.median(ape)), spearman=rho, **paired_report(e, eb, seed)))
        for tgt in preds:
            if tgt.startswith("T2"):
                c, th = int(tgt.split("_")[1][1:]), int(tgt.split("ge")[1])
                r2.append(dict(group=g, target=tgt, cls=c, ge=th, tpr_at_1fpr=tpr_at_fpr(TV[tgt][mask], preds[tgt][mask]),
                               **auc_report(TV[tgt][mask], preds[tgt][mask], seed)))
    return pd.DataFrame(r1), pd.DataFrame(r2), pd.DataFrame(r3), pd.DataFrame(sel), preds, fitted, prior



# ---------------------------------------------------------------- Part H: ablations (Step 6)
def client_upload_eval(X, y, n_classes, clips=(), X_eval=None, class_weight=CW, params=None, shap_n=SHAP_N_CLIENT):
    # client_upload_dp (same split, model and rows, so phi_own and phi_clip are identical) that also returns the local
    # model's class probabilities on X_eval (None if X_eval is None), for the federation's detection utility
    t0 = time.time()
    Xa, Xv, ya, yv = local_split(X, y, seed=42)
    m = train_lgb(Xa, ya, Xv, yv, params=params, class_weight=class_weight)
    t1 = time.time()
    R = shap_rows(m, X[:min(shap_n, len(y))], n_classes)
    t2 = time.time()
    with np.errstate(all="ignore"):
        Vr = np.nanmean(R, axis=2).astype(np.float64)
    norms = Vr.sum(1)
    F = R.shape[1]
    clip = np.stack([clipped_mean(Vr, C) for C in clips]) if len(clips) else np.zeros((0, F))
    rec = dict(n=int(len(y)), counts=np.bincount(y, minlength=n_classes).astype(np.int32),
               n_train=int(len(ya)), counts_train=np.bincount(ya, minlength=n_classes).astype(np.int32),
               classes_mask=np.isin(np.arange(n_classes), m.classes_),
               best_iter=int(m.best_iteration_ or m.n_estimators), n_trees=int(m.booster_.num_trees()),
               phi_own=phi_from_rows(R).astype(np.float32), m_rows=int(len(Vr)),
               phi_clip=clip.astype(np.float32), norm_q=np.quantile(norms, [0.1, 0.5, 0.9]).astype(np.float32),
               t_train=t1 - t0, t_shap_own=t2 - t1)
    proba = None if X_eval is None else safe_proba(m, X_eval, n_classes).astype(np.float32)
    del m
    return rec, proba


def run_split_eval(splits, n_classes, clips=(), X_eval=None, y_eval=None):
    # run_split_dp (same skip rule, same clients) plus the federation's detection utility: the n_k-weighted mean of the
    # local models' probabilities (the FedSHAP-IDS ensemble) evaluated on (X_eval, y_eval); ev is None without X_eval
    recs, used, skipped, probs = [], [], [], []
    for k, cl in enumerate(splits):
        if cl["n"] == 0 or len(np.unique(cl["y"])) < 2:
            skipped.append((k, "single class or empty")); continue
        try:
            rec, pr = client_upload_eval(cl["X"], cl["y"], n_classes, clips, X_eval)
        except ValueError as e:
            skipped.append((k, str(e))); continue
        recs.append(rec); used.append(k); probs.append(pr)
    ev = None
    if X_eval is not None and recs:
        w = np.asarray([r["n"] for r in recs], float); w = w / w.sum()
        ev = evaluate(y_eval, sum(wk * p for wk, p in zip(w, probs)))
    gc.collect()
    return recs, used, skipped, ev


def downsample_classes(y, classes, frac, seed):
    # row indices of a pool in which every class in `classes` keeps a random `frac` of its rows (other classes keep all):
    # an auxiliary pool whose rare attacks are under-represented
    rng = np.random.RandomState(seed)
    keep = np.ones(len(y), dtype=bool)
    for c in classes:
        idx = np.where(y == c)[0]
        keep[rng.permutation(idx)[int(round(frac * len(idx))):]] = False
    return np.where(keep)[0]


def holm(p):
    # Holm-adjusted p values (NaN stays NaN)
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    q = p[ok]; adj = np.empty(len(q)); run = 0.0
    for rank, i in enumerate(np.argsort(q)):
        run = max(run, min(1.0, (len(q) - rank) * q[i])); adj[i] = run
    out[ok] = adj
    return out


def victim_pid(V):
    # one id per victim federation (alpha, seed, partition), as in notebook 05
    return (np.round(np.asarray(V["alpha"], float) * 1000).astype(np.int64) * 10**6
            + np.asarray(V["seed"]).astype(np.int64) * 100 + np.asarray(V["part"]).astype(np.int64))


def first_clients(D, n):
    # the first n clients in partition order (shadow budget subsets are nested)
    order = np.argsort(np.asarray(D["part"]), kind="stable")[:n]
    return {k: v[order] for k, v in D.items()}


def defense_suite(S, V, defs, calib, rare_classes, groups, thresholds=(1, 20), folds=5, noise_key=(), central=None,
                  nonadaptive=False):
    # notebook 05's defense loop as one function. S, V need "_pid" (secure aggregation). For each defense: the adaptive
    # attacker; with nonadaptive=True also the clean-trained attacker on DP settings (needs "none" first in defs);
    # per-federation fidelity of the defended global explanation vs the undefended one and vs `central`.
    R1, R2, R3, SEL, FID, preds_all = [], [], [], [], [], {}
    clean_models = None
    for name in defs:
        PS = defend(S, name, calib, noise_rng(*noise_key, name, "shadow"))
        PV = defend(V, name, calib, noise_rng(*noise_key, name, "victim"))
        runs = [("adaptive", attack_matrix(defended_features(PS, name), defended_features(PV, name), S, V, rare_classes,
                                           groups, thresholds, folds, seed=0))]
        if name == "none":
            clean_models = runs[0][1][5]
        if nonadaptive and name.startswith("dp_") and clean_models is not None:
            runs.append(("non-adaptive", attack_matrix(None, _shape_scale(PV), S, V, rare_classes, groups, thresholds,
                                                       folds, seed=0, models=clean_models)))
        for attacker, (r1, r2, r3, sel, preds, fitted, prior) in runs:
            for df, acc in ((r1, R1), (r2, R2), (r3, R3), (sel, SEL)):
                if len(df):
                    df.insert(0, "attacker", attacker); df.insert(0, "defense", name); acc.append(df)
            for t, v in preds.items():
                preds_all[f"{name}__{attacker}__{t}"] = v
        for t, v in prior.items():
            preds_all[f"prior__{t}"] = v
        clean_all = np.asarray(V["phi_own"], float)
        for pid in np.unique(V["_pid"]):
            sv = V["_pid"] == pid
            agg = aggregate_release(PV[sv], name)
            row = dict(defense=name, alpha=float(V["alpha"][sv][0]), pid=int(pid), clients=int(sv.sum()),
                       **fidelity(agg, aggregate_release(clean_all[sv], "none"), "clean_"))
            if central is not None:
                row.update(fidelity(agg, central, "cen_"))
            FID.append(row)
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return dict(R1=cat(R1), R2=cat(R2), R3=cat(R3), SEL=cat(SEL), FID=pd.DataFrame(FID), preds=preds_all)

print(f"fedleak_core {CORE_VERSION} ready")
