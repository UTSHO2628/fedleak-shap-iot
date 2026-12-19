# Unit checks for Part H (ablations), core 0.5.0, on synthetic data. Run: python tests/test_core_partH.py <path to src>
# Synthetic values only: nothing here may be reported as a result.
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "src"))
import fedleak_core as fc
assert fc.CORE_VERSION == "0.5.0"


def make(n, F, shares, seed, sep=0.8):
    r = np.random.RandomState(seed); C = len(shares)
    y = r.choice(C, n, p=np.asarray(shares) / np.sum(shares))
    return (r.randn(C, F)[y] * sep + r.randn(n, F)).astype("float32"), y


# 9a) client_upload_eval is the client_upload_dp client: identical phi_own, phi_clip, n, counts; proba is a distribution
X, y = make(30_000, 12, [0.6, 0.25, 0.1, 0.05], 3)
Xe, ye = X[-3000:], y[-3000:]                                # held-out rows (not given to any client)
cl = fc.dirichlet_split(X[:-3000], y[:-3000], 5, 0.5, 7)[0]
clips = (0.3, 0.8)
rd = fc.client_upload_dp(cl["X"], cl["y"], 4, clips)
re_, pr = fc.client_upload_eval(cl["X"], cl["y"], 4, clips, Xe)
for k in ("phi_own", "phi_clip", "counts", "counts_train", "classes_mask", "norm_q"):
    assert np.array_equal(rd[k], re_[k]), k
for k in ("n", "n_train", "m_rows", "best_iter", "n_trees"):
    assert rd[k] == re_[k], k
assert pr.shape == (3000, 4) and np.allclose(pr.sum(1), 1, atol=1e-5) and (pr[:, ~re_["classes_mask"]] == 0).all()
assert fc.client_upload_eval(cl["X"], cl["y"], 4, clips)[1] is None
print("ok client_upload_eval: same upload as client_upload_dp; probabilities sum to 1")

# 9b) run_split_eval: same clients and uploads as run_split_dp; utility = evaluate() of the n_k-weighted ensemble
splits = fc.dirichlet_split(X[:-3000], y[:-3000], 5, 0.1, 11)
splits[2] = dict(X=splits[2]["X"][:0], y=splits[2]["y"][:0], n=0)                       # one empty client
recs_d, used_d, sk_d = fc.run_split_dp(splits, 4, clips)
recs_e, used_e, sk_e, ev = fc.run_split_eval(splits, 4, clips, Xe, ye)
assert used_d == used_e and sk_d == sk_e and 2 not in used_e
assert all(np.array_equal(a["phi_own"], b["phi_own"]) and np.array_equal(a["phi_clip"], b["phi_clip"]) for a, b in zip(recs_d, recs_e))
probs = [fc.client_upload_eval(splits[k]["X"], splits[k]["y"], 4, (), Xe)[1] for k in used_e]
w = np.array([r["n"] for r in recs_e], float); w /= w.sum()
ev2 = fc.evaluate(ye, sum(wk * p for wk, p in zip(w, probs)))
assert all(abs(ev[k] - ev2[k]) < 1e-9 for k in ev), (ev, ev2)
assert set(ev) == {"acc", "f1_macro", "f1_weighted", "auc_macro"} and 0 <= ev["f1_macro"] <= 1
assert fc.run_split_eval(splits, 4, clips)[3] is None
print("ok run_split_eval: same clients as run_split_dp; ensemble utility", {k: round(v, 3) for k, v in ev.items()})

# 9c) downsample_classes: listed classes keep round(frac * count) rows, other classes keep all, seeded, sorted indices
yy = np.random.RandomState(0).choice(6, 20_000, p=[0.5, 0.2, 0.15, 0.1, 0.04, 0.01])
for frac in (0.5, 0.25, 0.0, 1.0):
    idx = fc.downsample_classes(yy, [3, 4, 5], frac, 9_500_000)
    assert np.all(np.diff(idx) > 0)
    for c in range(6):
        n0, n1 = (yy == c).sum(), (yy[idx] == c).sum()
        assert n1 == (int(round(frac * n0)) if c in (3, 4, 5) else n0), (frac, c, n0, n1)
assert np.array_equal(fc.downsample_classes(yy, [4, 5], 0.5, 1), fc.downsample_classes(yy, [4, 5], 0.5, 1))
assert not np.array_equal(fc.downsample_classes(yy, [4, 5], 0.5, 1), fc.downsample_classes(yy, [4, 5], 0.5, 2))
print("ok downsample_classes: exact kept counts, other classes untouched, reproducible")


# 9d) holm equals notebook 05's inline Holm; NaN stays NaN; monotone in p; never below p
def holm_nb05(p):
    order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i])); adj[i] = run
    return adj


r = np.random.RandomState(1)
for trial in range(300):
    p = r.uniform(0, 1, r.randint(1, 30)) ** r.uniform(1, 6)
    a = fc.holm(p)
    assert np.allclose(a, holm_nb05(p)) and (a >= p - 1e-15).all() and (a <= 1).all()
    o = np.argsort(p); assert np.all(np.diff(a[o]) >= -1e-15)
pn = np.array([0.01, np.nan, 0.04, 0.03, np.nan])
an = fc.holm(pn)
assert np.isnan(an[[1, 4]]).all() and np.allclose(an[[0, 2, 3]], holm_nb05(np.array([0.01, 0.04, 0.03])))
assert len(fc.holm(np.array([]))) == 0
print("ok holm equals notebook 05's inline version (300 random sets), NaN-safe")

# 9e) victim_pid matches notebook 05; first_clients gives nested subsets in partition order
V = dict(alpha=np.array([0.1, 0.1, 0.5, 100.0, 1.0]), seed=np.array([42, 1, 2, 3, 4]), part=np.array([2, 3, 2, 2, 3]))
pid05 = np.round(V["alpha"] * 1000).astype(np.int64) * 10**6 + V["seed"].astype(np.int64) * 100 + V["part"].astype(np.int64)
assert np.array_equal(fc.victim_pid(V), pid05) and len(set(fc.victim_pid(V))) == 5
D = dict(part=np.array([3, 0, 0, 1, 2, 1, 0, 2]), n=np.arange(8))
f5 = fc.first_clients(D, 5)
assert list(f5["part"]) == [0, 0, 0, 1, 1] and list(f5["n"]) == [1, 2, 6, 3, 5]
assert all(np.array_equal(fc.first_clients(D, k)["n"], fc.first_clients(D, 8)["n"][:k]) for k in range(9))
print("ok victim_pid (= notebook 05) and first_clients (nested subsets)")

# 9f) defense_suite reproduces notebook 05's inline defense loop exactly (adaptive and non-adaptive, fidelity)
C = 4
def fake(nn, seed, alpha_cycle):
    rr = np.random.RandomState(seed)
    counts = np.stack([rr.multinomial(1000, q) for q in rr.dirichlet(np.ones(C) * 0.3, size=nn)]).astype(int)
    phi = (counts / 1000) @ np.random.RandomState(1).rand(C, 10) + 0.01 * rr.rand(nn, 10)
    clip = np.stack([phi * 0.9, phi], 1)
    part = np.repeat(np.arange(nn // 5), 5)
    return dict(n=counts.sum(1), counts=counts, phi_own=phi.astype("float32"), m_rows=np.full(nn, 300),
                phi_clip=clip.astype("float32"), part=part, alpha=np.asarray(alpha_cycle)[part % len(alpha_cycle)],
                seed=np.full(nn, 42))
S, V = fake(200, 2, [0.1, 0.5, 1.0, 100.0]), fake(100, 3, [0.1, 0.5, 1.0, 100.0])
S["_pid"] = S["part"].astype(np.int64); V["_pid"] = fc.victim_pid(V)
groups = {f"alpha{a}": V["alpha"] == a for a in (0.1, 0.5, 1.0, 100.0)}; groups["noniid"] = V["alpha"] < 100
cal = dict(C_rec={"q50": 0.5, "q90": 1.0}, C_up=float(np.median(S["phi_own"].sum(1))))
central = np.random.RandomState(5).rand(10)
defs = ["none", "shape", "topk_idx_k5", "secagg", "dp_rec_q50_eps1", "dp_up_eps10"]
ds = "cic"

# notebook 05 cell 6, verbatim logic for one dataset
R1, R2, R3, SEL, FID = [], [], [], [], []; preds05 = {}; clean_models = None
for name in defs:
    PS = fc.defend(S, name, cal, fc.noise_rng(ds, name, "shadow"))
    PV = fc.defend(V, name, cal, fc.noise_rng(ds, name, "victim"))
    runs = [("adaptive", fc.attack_matrix(fc.defended_features(PS, name), fc.defended_features(PV, name), S, V, [3], groups,
                                          (1, 20), 3, seed=0))]
    if name == "none":
        clean_models = runs[0][1][5]
    if name.startswith("dp_"):
        runs.append(("non-adaptive", fc.attack_matrix(None, fc._shape_scale(PV), S, V, [3], groups, (1, 20), 3, seed=0,
                                                      models=clean_models)))
    for attacker, (r1, r2, r3, sel, preds, fitted, prior) in runs:
        for df in (r1, r2, r3, sel):
            if len(df):
                df.insert(0, "attacker", attacker); df.insert(0, "defense", name)
        R1.append(r1); R2.append(r2); R3.append(r3); SEL.append(sel)
        for t, v in preds.items():
            preds05[f"{name}__{attacker}__{t}"] = v
    for pid in np.unique(V["_pid"]):
        sv = V["_pid"] == pid
        agg = fc.aggregate_release(PV[sv], name)
        clean = fc.aggregate_release(np.asarray(V["phi_own"], float)[sv], "none")
        FID.append(dict(defense=name, alpha=float(V["alpha"][sv][0]), pid=int(pid), clients=int(sv.sum()),
                        **fc.fidelity(agg, clean, "clean_"), **fc.fidelity(agg, central, "cen_")))
cat = lambda x: pd.concat([d for d in x if len(d)], ignore_index=True)
R1, R2, R3, SEL, FID = cat(R1), cat(R2), cat(R3), cat(SEL), pd.DataFrame(FID)

out = fc.defense_suite(S, V, defs, cal, [3], groups, (1, 20), 3, noise_key=(ds,), central=central, nonadaptive=True)
for nm, a, b in (("R1", R1, out["R1"]), ("R2", R2, out["R2"]), ("R3", R3, out["R3"]), ("SEL", SEL, out["SEL"]),
                 ("FID", FID, out["FID"])):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True, obj=nm)
assert all(np.array_equal(preds05[k], out["preds"][k]) for k in preds05) and set(preds05) <= set(out["preds"])
assert set(out["R1"].attacker) == {"adaptive", "non-adaptive"}
out_a = fc.defense_suite(S, V, ["none", "secagg"], cal, [3], groups, (1, 20), 3, noise_key=(ds, "K10"))
assert set(out_a["R1"].attacker) == {"adaptive"} and not any(c.startswith("cen_") for c in out_a["FID"].columns)
pd.testing.assert_frame_equal(out_a["R1"], out["R1"][out["R1"].defense.isin(["none", "secagg"])].reset_index(drop=True))
print("ok defense_suite reproduces notebook 05's defense loop exactly (6 defenses, both attackers, fidelity)")
print("PART H CHECKS PASSED")
