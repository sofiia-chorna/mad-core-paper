"""Assemble per-block results into global arrays and summarise the distance of
QCML to MAD-CORE.

usage: python -I 06_summary.py ROOT [--features]

Writes to ROOT/out (global QCML order = shard 0..10 concatenated):
  qcml_d_nn.npy, qcml_nn_index.npy, qcml_smap.npy, qcml_energy.npy,
  qcml_meta.npz (natoms, n_heavy, charge, multiplicity, is_outlier,
                 pbe0_formation_energy, key_hash),  summary.json / summary.txt
With --features also qcml_ecumetric_features.h5 (float32 (n, 512), stored in
the MAD-CORE convention: raw `features` with `mean` and `scale`).
"""

import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1]
out = os.path.join(root, "out")
os.makedirs(out, exist_ok=True)

shards = sorted(glob.glob(os.path.join(root, "structures", "shard_*")))
meta = {k: [] for k in ["natoms", "charge", "multiplicity", "is_outlier",
                        "pbe0_formation_energy", "key_hash"]}
nheavy, has = [], {}
for d in shards:
    for k in meta:
        meta[k].append(np.load(os.path.join(d, k + ".npy")))
    nat = meta["natoms"][-1]
    num = np.load(os.path.join(d, "numbers.npy"))
    idx = np.repeat(np.arange(len(nat)), nat)
    nheavy.append(np.bincount(idx, weights=(num > 1), minlength=len(nat)).astype(np.int8))
    # element classes: only H,C,N,O / + other organic-subset / contains anything else
    organic = np.isin(num, [1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53])
    hcno = np.isin(num, [1, 6, 7, 8])
    cls = np.zeros(len(nat), np.int8)
    cls[np.bincount(idx, weights=~hcno, minlength=len(nat)) > 0] = 1
    cls[np.bincount(idx, weights=~organic, minlength=len(nat)) > 0] = 2
    has.setdefault("cls", []).append(cls)
meta = {k: np.concatenate(v) for k, v in meta.items()}
meta["n_heavy"] = np.concatenate(nheavy)
meta["element_class"] = np.concatenate(has["cls"])
n = len(meta["natoms"])
starts = np.concatenate([[0], np.cumsum([len(np.load(os.path.join(d, "natoms.npy"),
                                                    mmap_mode="r")) for d in shards])])
np.savez(os.path.join(out, "qcml_meta.npz"), **meta)

d_nn = np.full(n, np.nan)
nn_i = np.full(n, -1, np.int64)
smap = np.full((n, 8), np.nan, np.float32)
ene = np.full(n, np.nan, np.float32)
h5 = None
if "--features" in sys.argv:
    import h5py

    with h5py.File(os.path.join(root, "madcore", "madcore_features_0-2pow18.h5")) as f:
        mean, scale = f["mean"][:], f["scale"][()]
    h5 = h5py.File(os.path.join(out, "qcml_ecumetric_features.h5"), "w")
    h5["mean"], h5["scale"] = mean, scale
    hf = h5.create_dataset("features", (n, 512), np.float32, chunks=(4096, 512))
    h5["key_hash"] = meta["key_hash"]
for f in sorted(glob.glob(os.path.join(root, "features", "s*_b*.npz"))):
    b = os.path.basename(f)
    z = np.load(f)
    lo, hi = starts[int(b[1:3])] + int(z["lo"]), starts[int(b[1:3])] + int(z["hi"])
    smap[lo:hi], ene[lo:hi] = z["smap"], z["energy"]
    if h5 is not None:
        hf[lo:hi] = z["ecumetric"] * scale + mean
    g = os.path.join(root, "nn", b)
    if os.path.exists(g):
        y = np.load(g)
        d_nn[lo:hi], nn_i[lo:hi] = y["d_nn"], y["nn_index"]
if h5 is not None:
    h5.close()
np.save(os.path.join(out, "qcml_d_nn.npy"), d_nn)
np.save(os.path.join(out, "qcml_nn_index.npy"), nn_i)
np.save(os.path.join(out, "qcml_smap.npy"), smap)
np.save(os.path.join(out, "qcml_energy.npy"), ene)

ok = np.isfinite(d_nn)
good = ok & ~meta["is_outlier"]
Q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 0.9999]
EPS = {"eps(2^24)=0.218": 0.218, "eps(2^23)=0.304": 0.304, "library Hausdorff 0.4": 0.4}


def stats(mask):
    d = d_nn[mask]
    if len(d) == 0:
        return {"n": 0}
    return {
        "n": int(len(d)),
        "hausdorff (max)": float(d.max()),
        "mean": float(d.mean()),
        "quantiles": {str(q): float(v) for q, v in zip(Q, np.quantile(d, Q))},
        "fraction within": {k: float((d <= v).mean()) for k, v in EPS.items()},
    }


S = {
    "n_structures": int(n),
    "n_with_features": int(np.isfinite(smap[:, 0]).sum()),
    "n_with_distance": int(ok.sum()),
    "n_outliers": int(meta["is_outlier"].sum()),
    "all": stats(ok),
    "non-outliers": stats(good),
    "outliers": stats(ok & meta["is_outlier"]),
    "by n_heavy (non-outliers)": {int(h): stats(good & (meta["n_heavy"] == h))
                                  for h in np.unique(meta["n_heavy"])},
    "by charge (non-outliers)": {int(c): stats(good & (meta["charge"] == c))
                                 for c in np.unique(meta["charge"])},
    "by multiplicity (non-outliers)": {int(m): stats(good & (meta["multiplicity"] == m))
                                       for m in np.unique(meta["multiplicity"])},
    "by element class (non-outliers)": {
        name: stats(good & (meta["element_class"] == c))
        for c, name in enumerate(["only H,C,N,O", "organic subset (B,F,P,S,Cl,Br,I)",
                                  "other elements"])},
    "nearest MAD-CORE level k_set of non-outliers (fraction)": {},
}
k = np.maximum(1, np.ceil(np.log2(nn_i[good] + 1))).astype(int)
for kk in range(1, 25):
    S["nearest MAD-CORE level k_set of non-outliers (fraction)"][kk] = float((k == kk).mean())
S["distinct MAD-CORE neighbours used by non-outliers"] = int(len(np.unique(nn_i[good])))
json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1)


def line(name, s):
    if s["n"] == 0:
        return f"{name:38s} n=0"
    q = s["quantiles"]
    w = s["fraction within"]
    return (f"{name:38s} n={s['n']:9d} max={s['hausdorff (max)']:.3f} "
            f"median={q['0.5']:.3f} p99={q['0.99']:.3f} "
            f"<=0.218:{w['eps(2^24)=0.218']:.3f} <=0.304:{w['eps(2^23)=0.304']:.3f} "
            f"<=0.4:{w['library Hausdorff 0.4']:.3f}")


with open(os.path.join(out, "summary.txt"), "w") as f:
    for key in ("all", "non-outliers", "outliers"):
        f.write(line(key, S[key]) + "\n")
    for grp in ("by n_heavy (non-outliers)", "by charge (non-outliers)",
                "by multiplicity (non-outliers)", "by element class (non-outliers)"):
        f.write(grp + "\n")
        for kk, s in S[grp].items():
            f.write(line("  " + str(kk), s) + "\n")
print(open(os.path.join(out, "summary.txt")).read())
print({k: S[k] for k in ("n_structures", "n_with_features", "n_with_distance", "n_outliers")})
