"""Timing test inputs for notebooks 06a and 06b: tile synthetic clients (CIC) up to the main-run sizes.

06a: K = 5 utility federations, K = 10 and 20 victims (5 seeds) and 500 shadows per K, with the main run's file names,
     tiled from a 06a smoke run, plus its central_util file. Notebook 06a then skips all client training.
06b: 1,000 extra shadows (partitions continue after notebook 05's) and 500 shadows per shifted pool, tiled from a
     full-size notebook 05 shadow set. Notebook 06b then skips all client training.
Synthetic data only.
usage: python make_tiled_nb06.py 06a <smoke fedleak_ablation_k dir> <out dir>
       python make_tiled_nb06.py 06b <fedleak_defense dir with 1000 shadows> <out dir>
"""
import glob, os, shutil, sys
import numpy as np

which, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
SEEDS, VA, SA = [42, 1, 2, 3, 4], [0.1, 0.5, 1.0], [0.1, 0.5, 1.0, 100.0]


def jitter(D):
    for k in ("phi_own", "phi_clip"):
        D[k] = (D[k] * rng.uniform(0.99, 1.01, D[k].shape)).astype(np.float32)
    return D


def partitions(files):
    parts = []
    for f in sorted(files):
        D = dict(np.load(f))
        for p in np.unique(D["part"]):
            sel = D["part"] == p
            parts.append({k: v[sel] for k, v in D.items()})
    return parts


def tile_shadows(parts, prefix, j0, per_block, target):
    have, b, j, i = 0, 0, j0, 0
    while have < target:
        blk = []
        for _ in range(per_block):
            P = jitter({k: v.copy() for k, v in parts[i % len(parts)].items()}); i += 1
            P["part"] = np.full(len(P["n"]), j); P["alpha"] = np.full(len(P["n"]), SA[j % 4]); j += 1
            blk.append(P)
        D = {k: np.concatenate([P[k] for P in blk]) for k in blk[0]}
        np.savez_compressed(f"{out}/{prefix}_b{b:03d}.npz", **D)
        have += len(D["n"]); b += 1
    return have, b


if which == "06a":
    shutil.copy(f"{src}/central_util_cic.json", f"{out}/central_util_cic.json")
    nf = 0
    for tagname, K, parts_ in (("K5util", 5, [2]), ("K10_victim", 10, [2, 3]), ("K20_victim", 20, [2])):
        smoke = sorted(glob.glob(f"{src}/cic_{tagname}_*.npz")); i = 0
        for a in VA:
            for s in SEEDS:
                for r in parts_:
                    D = jitter(dict(np.load(smoke[i % len(smoke)]))); i += 1
                    m = len(D["n"])
                    D["alpha"] = np.full(m, a); D["seed"] = np.full(m, s); D["part"] = np.full(m, r)
                    np.savez_compressed(f"{out}/cic_{tagname}_a{a}_s{s}_p{r}.npz", **D); nf += 1
    print("victim files", nf)
    for K, seed0 in ((10, 8_100_000), (20, 8_200_000)):
        have, b = tile_shadows(partitions(glob.glob(f"{src}/cic_K{K}_shadow_b*.npz")), f"cic_K{K}_shadow", 0, max(1, 50 // K), 500)
        print(f"K={K} shadow clients", have, "files", b)
else:
    f05 = glob.glob(f"{src}/cic_shadow_b*.npz")
    parts = partitions(f05)
    j0 = max(int(np.load(f)["part"].max()) for f in f05) + 1
    n05 = sum(len(np.load(f)["n"]) for f in f05)
    have, b = tile_shadows(parts, "cic_shadow2", j0, 10, 2000 - n05)
    print("extra shadow clients", have, "files", b, "from partition", j0)
    for tg in ("mm50", "mm25"):
        have, b = tile_shadows(parts, f"cic_{tg}_shadow", 0, 10, 500)
        print(tg, "shadow clients", have, "files", b)
