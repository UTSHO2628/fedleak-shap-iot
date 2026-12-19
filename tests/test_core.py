# Unit checks for fedleak_core on synthetic data (run: python tests/test_core.py <path to src>)
# Synthetic values only: nothing here may be reported as a result.
import sys, os, numpy as np, lightgbm as lgb, shap
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "src"))
import fedleak_core as fc

rng = np.random.RandomState(0)
def make(n, F, shares, seed, sep=0.8):
    r = np.random.RandomState(seed); C = len(shares)
    y = r.choice(C, n, p=np.asarray(shares) / np.sum(shares))
    return (r.randn(C, F)[y] * sep + r.randn(n, F)).astype("float32"), y

# 1) placeholder canonicalisation (Edge-IIoTset artifact)
for a, b in (("0", "0.0"), ("0", "0x00000000"), ("", "0.00"), ("12", "12.0"), ("1e3", "1000")):
    assert fc.canonical_text(a) == fc.canonical_text(b), (a, b)
assert fc.canonical_text("MQTT") == "MQTT"
print("ok canonical_text")

# 2) stratified splits are exact and disjoint
y = rng.choice(5, 10_000, p=[0.6, 0.3, 0.09, 0.009, 0.001])
parts = fc.stratified_parts(y, [0.2, 0.4, 0.4], 1)
allidx = np.concatenate(parts); assert len(allidx) == len(np.unique(allidx)) == len(y)
for c in range(5):
    cnt = [int((y[p] == c).sum()) for p in parts]; assert abs(cnt[0] - 0.2 * (y == c).sum()) <= 1, cnt
print("ok stratified_parts")

# 3) a 2-class client trains (crashed with the FedSHAP-IDS code under LightGBM 4.6.0)
X, y = make(20_000, 15, [0.6, 0.3, 0.1], 1)
sel = y < 2
rec, m = fc.client_upload(X[sel][:5000], y[sel][:5000], 3, X_ref=X[:300])
assert m.booster_.params["objective"] == "binary" and np.isnan(rec["pc_own"][:, 2]).all()
h = fc.h4_estimates(rec["model_str"], rec["classes"], 3)
assert h["n_train_hat"] == rec["n_train"]
print("ok 2-class client; counts", rec["counts_train"].tolist(), "ls", np.round(h["counts_train_ls"]).tolist())

# 4) H4, class-balanced multiclass: n_train exact, n within 1, counts close for classes with >= 20 rows
X, y = make(60_000, 30, [0.7, 0.15, 0.08, 0.05, 0.015, 0.004, 0.001], 2)
for k, cl in enumerate(fc.dirichlet_split(X[:40_000], y[:40_000], 5, 0.5, 42)):
    if len(np.unique(cl["y"])) < 2:
        continue
    rec, m = fc.client_upload(cl["X"], cl["y"], 7, X_ref=X[-300:])
    h = fc.h4_estimates(rec["model_str"], rec["classes"], 7)
    t = rec["counts_train"]
    assert h["n_train_hat"] == rec["n_train"] and abs(h["n_hat"] - rec["n"]) <= 1
    big = t >= 20
    err = np.abs(h["counts_train_pure"][big] - t[big]) / t[big]
    print(f"  client {k}: n={rec['n']} n_hat={h['n_hat']} | max rel err (classes >= 20 rows) pure={err.max():.3f}")
print("ok H4 balanced")

# 5) H4, unweighted: exact prior from the tree-0 roots
rec, m = fc.client_upload(X[:8000], y[:8000], 7, class_weight=None)
h = fc.h4_estimates(rec["model_str"], rec["classes"], 7, weighting="none")
assert np.abs(h["counts_train_pure"] - rec["counts_train"]).max() < 1.0
print("ok H4 unweighted (exact)")

# 6) sanitisation: same predictions, counts gone, SHAP no longer computable
s2 = fc.sanitise_model_string(rec["model_str"])
b2 = lgb.Booster(model_str=s2)
assert np.abs(b2.predict(X[9000:11000]) - m.booster_.predict(X[9000:11000])).max() == 0
assert fc.h4_estimates(s2, rec["classes"], 7)["n_train_hat"] == 0
sv = np.asarray(shap.TreeExplainer(b2).shap_values(X[:20]))
print("ok sanitisation; finite SHAP share on sanitised model:", float(np.isfinite(sv).mean()))
# 7) Part F (attack helpers): planted signal is found, no signal stays at chance, metrics behave
r = np.random.RandomState(5)
nS, nV, F, C = 200, 60, 10, 4
def fake(n):
    counts = r.multinomial(1000, r.dirichlet(np.ones(C) * 0.5), size=n).astype(int)
    p = counts / counts.sum(1, keepdims=True)
    phi = p @ np.random.RandomState(1).rand(C, F) + 0.01 * r.rand(n, F)        # phi is a noisy mix of class profiles
    D = dict(n=counts.sum(1), counts=counts, phi_own=phi.astype("float32"), phi_ref=r.rand(n, F).astype("float32"),
             probe_mean=r.dirichlet(np.ones(C), n).astype("float32"), classes_mask=counts > 0,
             n_trees=r.randint(50, 500, n), best_iter=r.randint(10, 100, n))
    D["h4_counts_train"] = (0.8 * counts).astype("float32"); D["h4_n_hat"] = counts.sum(1).astype(float)
    return D
S, V = fake(nS), fake(nV)
groups = {"all": np.ones(nV, bool)}
r1, r2, r3, sel, preds = fc.run_attacks(S, V, [3], groups, (1, 20), folds=3)
e = r1.set_index("channel")
assert e.loc["E", "err"] < 0.5 * e.loc["prior", "err"], e[["err"]]          # phi carries the class mix
assert abs(e.loc["Eref", "rel_reduction"]) < 0.25, e.loc["Eref"]              # pure noise: about the prior
assert e.loc["M", "err"] < 1e-9                                                # closed form recovers the truth
assert set(preds) >= {"T1|prior", "T1|E", "T3|M"} and np.allclose(preds["T1|E"].sum(1), 1)
v, info = fc.go_no_go(r1.assign(group="alpha0.5"), r2.assign(group="alpha0.5"))
assert v == "GO", info
lo, hi = fc.boot_ci(lambda i: np.arange(100)[i].mean(), 100)
assert lo < 49.5 < hi
a = fc.auc_report(np.r_[np.zeros(30), np.ones(30)], np.r_[np.zeros(30), np.ones(30)])
assert a["auc"] == 1 and a["auc_p"] < 1e-6
print("ok Part F attack helpers; E rel. reduction", round(e.loc["E", "rel_reduction"], 3))
print("ALL CHECKS PASSED")
