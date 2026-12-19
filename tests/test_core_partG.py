# Unit checks for Part G (defenses), core 0.4.0, on synthetic data. Run: python tests/test_core_partG.py <path to src>
# Synthetic values only: nothing here may be reported as a result.
import sys, os, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "src"))
import fedleak_core as fc
assert fc.CORE_VERSION in ("0.4.0", "0.5.0")              # Part G is unchanged in 0.5.0

def make(n, F, shares, seed, sep=0.8):
    r = np.random.RandomState(seed); C = len(shares)
    y = r.choice(C, n, p=np.asarray(shares) / np.sum(shares))
    return (r.randn(C, F)[y] * sep + r.randn(n, F)).astype("float32"), y

# 8a) client_upload_dp is the same client as client_upload: identical phi_own, n, counts
X, y = make(30_000, 12, [0.6, 0.25, 0.1, 0.05], 3)
cl = fc.dirichlet_split(X, y, 5, 0.5, 7)[0]
rec0, _ = fc.client_upload(cl["X"], cl["y"], 4, X_ref=X[:300])
rec1, norms = fc.client_upload_dp(cl["X"], cl["y"], 4, clips=(1e9, float(np.median(np.r_[0.0]) + 0.05)), return_norms=True)
assert np.array_equal(rec0["phi_own"], rec1["phi_own"]) and rec0["n"] == rec1["n"] and np.array_equal(rec0["counts"], rec1["counts"])
assert rec1["m_rows"] == min(300, rec1["n"]) and rec1["phi_clip"].shape == (2, 12)
assert np.allclose(rec1["phi_clip"][0], rec1["phi_own"], rtol=1e-5, atol=1e-7)          # huge C: clipping does nothing
assert rec1["phi_clip"][1].sum() <= 0.05 + 1e-6                                          # tiny C: every row scaled to norm C
print("ok client_upload_dp matches client_upload; phi_own identical")

# 8b) sensitivity of the clipped mean: replacing one record moves it by at most 2C/m in L1
r = np.random.RandomState(0)
for trial in range(200):
    m, F, C = r.randint(5, 300), r.randint(3, 40), r.uniform(0.1, 3)
    V = r.exponential(1.0, (m, F)) * r.uniform(0.01, 2)
    W = V.copy(); W[r.randint(m)] = r.exponential(5.0, F)
    d = np.abs(fc.clipped_mean(V, C) - fc.clipped_mean(W, C)).sum()
    assert d <= 2 * C / m + 1e-12, (d, 2 * C / m)
print("ok clipped-mean L1 sensitivity <= 2C/m (200 random trials)")

# 8c) every defense returns one vector per client, with the documented form
n, F = 400, 20
D = dict(phi_own=r.exponential(0.05, (n, F)).astype("float32"), m_rows=np.full(n, 300),
         _pid=np.repeat(np.arange(n // 5), 5))
calib = dict(C_rec={"q50": 0.5, "q90": 1.0}, C_up=1.0)
D["phi_clip"] = np.stack([D["phi_own"] * 0.9, D["phi_own"]], axis=1)
names = fc.defense_names()
assert len(names) == len(set(names)) == 28
for nm in names:
    Pd = fc.defend(D, nm, calib, fc.noise_rng("t", nm))
    assert Pd.shape == (n, F) and np.isfinite(Pd).all(), nm
    X = fc.defended_features(Pd, nm); assert X.shape[0] == n and np.isfinite(X).all(), nm
    assert fc.aggregate_release(Pd[:5], nm).shape == (F,)
P = D["phi_own"].astype(float)
assert np.array_equal(np.sort(fc.defend(D, "rank", calib, None), 1), np.tile(np.arange(1, F + 1), (n, 1)))
assert (fc.defend(D, "rank", calib, None)[np.arange(n), P.argmax(1)] == 1).all()
assert (fc.defend(D, "topk_idx_k5", calib, None).sum(1) == 5).all()
tv = fc.defend(D, "topk_val_k10", calib, None); assert ((tv > 0).sum(1) == 10).all() and np.allclose(tv.max(1), P.max(1))
q = fc.defend(D, "quant_b2", calib, None); assert set(np.unique(q)) <= {0, 1, 2, 3} and (q.max(1) == 3).all()
sa = fc.defend(D, "secagg", calib, None); assert np.allclose(sa[0], P[:5].mean(0)) and np.allclose(sa[0], sa[4])
assert np.allclose(fc.defend(D, "dp_rec_q50_epsinf", calib, None), D["phi_clip"][:, 0])
noise = fc.defend(D, "dp_up_eps10", calib, fc.noise_rng("x")) - P * np.minimum(1, 1.0 / P.sum(1, keepdims=True))
assert abs(noise.std() / (np.sqrt(2) * 2 * 1.0 / 10) - 1) < 0.05                         # Laplace scale 2 C_up / eps
noise = fc.defend(D, "dp_rec_q90_eps1", calib, fc.noise_rng("y")) - D["phi_clip"][:, 1]
assert abs(noise.std() / (np.sqrt(2) * 2 * 1.0 / 300) - 1) < 0.05                        # Laplace scale 2 C / (m eps)
assert np.array_equal(fc.defend(D, "dp_up_eps1", calib, fc.noise_rng("z")), fc.defend(D, "dp_up_eps1", calib, fc.noise_rng("z")))
print("ok 28 defenses: shapes, rank, top-k, quantisation, secure aggregation, noise scales, reproducible noise")

# 8d) TPR at 1% FPR
assert fc.tpr_at_fpr(np.r_[np.zeros(50), np.ones(50)], np.r_[np.zeros(50), np.ones(50)]) == 1.0
assert fc.tpr_at_fpr(np.r_[np.zeros(50), np.ones(50)], np.r_[np.ones(50), np.zeros(50)]) == 0.0
yy = np.r_[np.zeros(200), np.ones(10)]; ss = np.r_[np.arange(200), [198.5] * 10]          # 2 false positives allowed of 200
assert fc.tpr_at_fpr(yy, ss) == 1.0 and fc.tpr_at_fpr(yy, ss, fpr=0.0) == 0.0
print("ok tpr_at_fpr")

# 8e) attack_matrix: planted signal found, destroyed by strong upload noise, non-adaptive path runs
C = 4
def fake(nn, seed):
    rr = np.random.RandomState(seed)
    counts = rr.multinomial(1000, rr.dirichlet(np.ones(C) * 0.5), size=nn).astype(int)
    phi = (counts / 1000) @ np.random.RandomState(1).rand(C, 10) + 0.01 * rr.rand(nn, 10)
    return dict(n=counts.sum(1), counts=counts, phi_own=phi, m_rows=np.full(nn, 300), phi_clip=np.stack([phi, phi], 1),
                _pid=np.repeat(np.arange(nn // 5), 5))
S, V = fake(300, 2), fake(100, 3)
g = {"all": np.ones(100, bool)}
cal = dict(C_rec={"q50": 1.0, "q90": 2.0}, C_up=float(np.median(S["phi_own"].sum(1))))
res = {}
for nm in ("none", "dp_up_eps1", "secagg"):
    XS = fc.defended_features(fc.defend(S, nm, cal, fc.noise_rng("S", nm)), nm)
    XV = fc.defended_features(fc.defend(V, nm, cal, fc.noise_rng("V", nm)), nm)
    r1, r2, r3, sel, preds, fitted, prior = fc.attack_matrix(XS, XV, S, V, [3], g, (1, 20), folds=3)
    res[nm] = (r1.rel_reduction.iloc[0], fitted)
    if nm == "secagg":                                   # the server sees one vector per federation: same guess for its clients
        assert all(np.ptp(preds["T1"][V["_pid"] == q], axis=0).max() < 1e-12 for q in np.unique(V["_pid"]))
assert res["none"][0] > 0.5 and abs(res["dp_up_eps1"][0]) < 0.25, {k: v[0] for k, v in res.items()}
XVn = fc._shape_scale(fc.defend(V, "dp_rec_q90_eps1", cal, fc.noise_rng("V")))
r1n = fc.attack_matrix(None, XVn, S, V, [3], g, (1, 20), models=res["none"][1])[0]
assert len(r1n) == 1 and np.isfinite(r1n.err.iloc[0])
assert {"jsd", "jsd_base"} <= set(r1n.columns)
print("ok attack_matrix: none", round(res["none"][0], 3), "| dp_up eps 1", round(res["dp_up_eps1"][0], 3),
      "| secagg", round(res["secagg"][0], 3))
print("PART G CHECKS PASSED")
