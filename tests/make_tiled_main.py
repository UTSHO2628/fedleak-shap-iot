"""Timing test input for notebook 04: tile the synthetic pilot clients (CIC) up to the main-run size.

350 victims (70 partition files) and 1,000 shadows (20 block files) with the main run's file names and alpha labels,
so that notebook 04 skips all client training and only runs the attack stage. Synthetic data only.
usage: python make_tiled_main.py <pilot fedleak_pilot dir> <out fedleak_main dir>
"""
import glob, os, sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
VA = [0.1, 0.5, 1.0, 100.0]; SEEDS = [42, 1, 2, 3, 4]; NP = {0.1: 4, 0.5: 4, 1.0: 4, 100.0: 2}


def jitter(D):
    for k in ("phi_own", "phi_ref", "pc_own", "pc_ref", "probe_mean"):
        D[k] = D[k] * rng.uniform(0.99, 1.01, D[k].shape)
    return D


vic = sorted(glob.glob(f"{src}/cic_victim_*.npz")); i = 0
for a in VA:
    for s in SEEDS:
        for r in range(2, 2 + NP[a]):
            D = jitter(dict(np.load(vic[i % len(vic)]))); i += 1
            m = len(D["n"])
            D["alpha"] = np.full(m, a); D["seed"] = np.full(m, s); D["part"] = np.full(m, r)
            np.savez_compressed(f"{out}/cic_victim_a{a}_s{s}_p{r}.npz", **D)
sha = sorted(glob.glob(f"{src}/cic_shadow_b*.npz")); b = 0
for rep in range(4):
    for f in sha:
        D = jitter(dict(np.load(f)))
        j = D["part"] - D["part"].min() + 10 * b
        D["part"] = j; D["alpha"] = np.array([VA[x % 4] for x in j])
        np.savez_compressed(f"{out}/cic_shadow_b{b:03d}.npz", **D); b += 1
print("victim files", i, "shadow files", b)
