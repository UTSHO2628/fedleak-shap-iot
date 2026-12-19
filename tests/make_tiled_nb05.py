"""Timing test input for notebook 05: tile the synthetic smoke clients (CIC) up to the main-run size.

350 victims (70 partition files) and 1,000 shadows (20 block files of 10 partitions) with the main run's file names and
alpha labels, plus the smoke run's calib and central files, so that notebook 05 skips all client training and only runs
the defense and attack stage. Synthetic data only.
usage: python make_tiled_nb05.py <smoke fedleak_defense dir> <out fedleak_defense dir>
"""
import glob, os, shutil, sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
VA = [0.1, 0.5, 1.0, 100.0]; SEEDS = [42, 1, 2, 3, 4]; NP = {0.1: 4, 0.5: 4, 1.0: 4, 100.0: 2}


def jitter(D):
    for k in ("phi_own", "phi_clip"):
        D[k] = (D[k] * rng.uniform(0.99, 1.01, D[k].shape)).astype(np.float32)
    return D


for f in ("calib_cic.json", "central_cic.npz"):
    shutil.copy(os.path.join(src, f), os.path.join(out, f))
vic = sorted(glob.glob(f"{src}/cic_victim_*.npz")); i = 0
for a in VA:
    for s in SEEDS:
        for r in range(2, 2 + NP[a]):
            D = jitter(dict(np.load(vic[i % len(vic)]))); i += 1
            m = len(D["n"])
            D["alpha"] = np.full(m, a); D["seed"] = np.full(m, s); D["part"] = np.full(m, r)
            np.savez_compressed(f"{out}/cic_victim_a{a}_s{s}_p{r}.npz", **D)
# shadow pool: all smoke shadow clients, each tagged with its own partition; regroup into blocks of 10 partitions
S = [dict(np.load(f)) for f in sorted(glob.glob(f"{src}/cic_shadow_b*.npz"))]
parts = []
for D in S:
    for p in np.unique(D["part"]):
        sel = D["part"] == p
        parts.append({k: v[sel] for k, v in D.items()})
have, b, j = 0, 0, 0
while have < 1000:
    blk = []
    for _ in range(10):
        P = jitter({k: v.copy() for k, v in parts[j % len(parts)].items()})
        P["part"] = np.full(len(P["n"]), j); P["alpha"] = np.full(len(P["n"]), VA[j % 4]); j += 1
        blk.append(P)
    D = {k: np.concatenate([P[k] for P in blk]) for k in blk[0]}
    np.savez_compressed(f"{out}/cic_shadow_b{b:03d}.npz", **D)
    have += len(D["n"]); b += 1
print("victim files", i, "shadow files", b, "shadow clients", have)
