"""Summarise an accretion checkpoint: displacement per level and the QCML entrants.

usage: python -I 12_accrete_summary.py ROOT [K]
Reads out/accrete/ckpt_kK.npy (default: deepest available). Entries below 2^24
are MAD-CORE rows (= published fps_order); entry g >= 2^24 is QCML structure
cand_index[g - 2^24]. Writes out/accrete/accrete_kK_summary.npz and
out/accrete/accrete_kK_entrants.extxyz.
"""

import collections
import glob
import os
import sys

import ase
import ase.io
import numpy as np

root = sys.argv[1]
out = os.path.join(root, "out")
acc = os.path.join(out, "accrete")
NA = 1 << 24
if len(sys.argv) > 2:
    K = int(sys.argv[2])
else:
    K = max(int(f[-6:-4]) for f in glob.glob(os.path.join(acc, "ckpt_k[0-9][0-9].npy")))
c = np.load(os.path.join(acc, f"ckpt_k{K:02d}.npy")).astype(np.int64)
assert len(c) == 2**K and len(np.unique(c)) == len(c)
cand = np.load(os.path.join(acc, "cand_index.npy"))
d_nn = np.load(os.path.join(out, "qcml_d_nn.npy"), mmap_mode="r")
nn_i = np.load(os.path.join(out, "qcml_nn_index.npy"), mmap_mode="r")
smap = np.load(os.path.join(out, "qcml_smap.npy"), mmap_mode="r")
fps = np.load(os.path.join(out, "qcml_fps_0218.npz"))
assert np.array_equal(fps["index"], cand)

print(f"checkpoint level {K}: {len(c):,} structures")
print("level size kept_original deeper_madcore qcml displaced_frac sep")
rows = []
for k in range(1, K + 1):
    l = c[: 2**k]
    kept, deep, q = int((l < 2**k).sum()), int(((l >= 2**k) & (l < NA)).sum()), int((l >= NA).sum())
    sp = os.path.join(acc, f"ckpt_k{k:02d}_sep.npy")
    sep = float(np.load(sp).ravel()[0]) if os.path.exists(sp) else np.nan
    rows.append((k, 2**k, kept, deep, q, sep))
    print(f"{k:3d} {2**k:8d} {kept:8d} {deep:5d} {q:5d} {1 - kept / 2**k:.2e} {sep:.4f}")

pos = np.flatnonzero(c >= NA)                 # position of each QCML entrant
rank = c[pos] - NA                            # rank in the internal QCML FPS
g = cand[rank]                                # global QCML index
lvl = np.ceil(np.log2(pos + 1)).astype(int)   # level at which it enters
d = np.asarray(d_nn[np.sort(g)])[np.argsort(np.argsort(g))]
print(f"\nQCML entrants: {len(g)}")
print("  distance to MAD-CORE: min %.3f median %.3f max %.3f" % (d.min(), np.median(d), d.max()))
print("  internal FPS rank: min %d median %d max %d" % (rank.min(), np.median(rank), rank.max()))
dc = np.asarray(d_nn)[cand]
for t in (0.4, 0.5, 0.6):
    print(f"  candidates with d_nn > {t}: {(dc > t).sum()}, of which entered: {(d > t).sum()}")
print("  entrants with d_nn <= 0.4:", int((d <= 0.4).sum()))

# displaced / drawn-in MAD-CORE structures at the deepest level
mc = c[c < NA]
gone = np.setdiff1d(np.arange(2**K), mc)
deep = mc[mc >= 2**K]
print(f"\nMAD-CORE structures of the original level {K} displaced: {len(gone)}")
print("  original fps_order quantiles (0,25,50,75,100%):", np.percentile(gone, [0, 25, 50, 75, 100]).astype(int))
print("  by original level:", dict(sorted(collections.Counter(np.ceil(np.log2(gone + 1)).astype(int)).items())))
print(f"deeper MAD-CORE structures drawn in: {len(deep)}")
print("  by original level:", dict(sorted(collections.Counter(np.ceil(np.log2(deep + 1)).astype(int)).items())))
# is the order of the surviving original structures preserved?
surv = mc[mc < 2**K]
print("surviving originals still in original relative order:", bool(np.all(np.diff(surv) > 0)))
moved = np.flatnonzero(c[: 2**K] != np.arange(2**K))
print("positions whose occupant changed:", len(moved), "first:", moved[:5])

shards = sorted(glob.glob(os.path.join(root, "structures", "shard_*")))
starts = np.concatenate([[0], np.cumsum(
    [len(np.load(os.path.join(s, "natoms.npy"), mmap_mode="r")) for s in shards])])
frames, elems, nheavy, charges = [], collections.Counter(), collections.Counter(), collections.Counter()
for j in np.argsort(pos):
    gi = int(g[j])
    s = np.searchsorted(starts, gi, side="right") - 1
    sd, r = shards[s], gi - starts[s]
    nat = np.load(os.path.join(sd, "natoms.npy"), mmap_mode="r")
    a = int(np.sum(nat[:r], dtype=np.int64)); b = a + int(nat[r])
    L = lambda k: np.load(os.path.join(sd, k + ".npy"), mmap_mode="r")
    at = ase.Atoms(numbers=np.asarray(L("numbers")[a:b]), positions=np.asarray(L("positions")[a:b]), pbc=False)
    at.info.update(qcml_index=gi, key_hash=L("key_hash")[r].decode(), accretion_position=int(pos[j]),
                   accretion_level=int(lvl[j]), qcml_fps_rank=int(rank[j]), d_nn=float(d[j]),
                   nn_madcore_fps_order=int(nn_i[gi]), charge=int(L("charge")[r]),
                   multiplicity=int(L("multiplicity")[r]),
                   smap=" ".join(f"{x:.4f}" for x in smap[gi]))
    frames.append(at)
    elems.update(set(at.get_chemical_symbols())); charges[at.info["charge"]] += 1
    nheavy[int((at.numbers > 1).sum())] += 1
ase.io.write(os.path.join(acc, f"accrete_k{K:02d}_entrants.extxyz"), frames, format="extxyz")
print("\nentrants by element present:", dict(elems.most_common()))
print("entrants by heavy-atom count:", dict(sorted(nheavy.items())))
print("entrants by charge:", dict(sorted(charges.items())))
print("entrants by level of entry:", dict(sorted(collections.Counter(lvl.tolist()).items())))
print("\nfirst 25 entrants (position, level, formula, charge, d_nn, QCML fps rank):")
for at in frames[:25]:
    i = at.info
    print(f"{i['accretion_position']:8d} {i['accretion_level']:3d} {at.get_chemical_formula():14s} "
          f"q={i['charge']:+d} d={i['d_nn']:.3f} rank={i['qcml_fps_rank']}")
np.savez(os.path.join(acc, f"accrete_k{K:02d}_summary.npz"), levels=np.array(rows),
         entrant_position=pos, entrant_level=lvl, entrant_qcml_index=g, entrant_fps_rank=rank,
         entrant_d_nn=d, entrant_smap=np.asarray(smap)[np.sort(g)][np.argsort(np.argsort(g))],
         madcore_displaced=gone, madcore_drawn_in=deep)
