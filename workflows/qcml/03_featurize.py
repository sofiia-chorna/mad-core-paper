"""Ecumetric features, sketch-map projections and model energies for QCML.

usage: python -I 03_featurize.py ROOT [--minutes 50] [--block 100000]
                                      [--max-atoms 60000] [--limit N] [--device cuda]

Work is split in blocks of consecutive structures of each shard. Any number of
copies of this script can run at once (several per GPU): each claims a block
with an exclusive lock file, writes ROOT/features/sXX_bYYYYY.npz atomically,
and stops claiming new blocks when the time budget would be exceeded.

Per block the output holds, in native QCML order,
  ecumetric (n, 512) float32  scaled descriptor ("feature/ecumetric")
  smap      (n, 8)   float32  sketch-map coordinates ("feature")
  energy    (n,)     float32  model energy in eV (if the model exposes it)
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import metatomic.torch as mta
import vesin.metatomic as vesin_metatomic
from huggingface_hub import hf_hub_download

T0 = time.time()


def blocks(root, block):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "structures", "shard_*"))):
        n = json.load(open(os.path.join(d, "done.json")))["n_structures"]
        s = int(d[-2:])
        for b, start in enumerate(range(0, n, block)):
            out.append((s, b, start, min(start + block, n)))
    return out


class Featurizer:
    def __init__(self, device, max_atoms):
        path = hf_hub_download(
            "lab-cosmo/ecumetric", "ecumetric_explorer.pt", revision="v1.0.0"
        )
        self.model = mta.load_atomistic_model(path)
        cap = self.model.capabilities()
        self.dtype = torch.float32 if cap.dtype == "float32" else torch.float64
        self.device = device
        self.model = self.model.to(device)
        self.max_atoms = max_atoms
        self.calculators = vesin_metatomic.neighbor_lists_for_model(
            "angstrom", self.model
        )
        outputs = {
            "feature": mta.ModelOutput(sample_kind="system"),
            "feature/ecumetric": mta.ModelOutput(sample_kind="system"),
        }
        self.energy = "energy" in cap.outputs
        if self.energy:
            outputs["energy"] = mta.ModelOutput(sample_kind="system")
        self.options = mta.ModelEvaluationOptions(
            length_unit="angstrom", outputs=outputs
        )
        self.cell = torch.zeros(3, 3, dtype=self.dtype)
        self.pbc = torch.tensor([False, False, False])

    def systems(self, numbers, positions):
        return mta.System(
            types=torch.from_numpy(numbers.astype(np.int32)),
            positions=torch.from_numpy(np.ascontiguousarray(positions)).to(self.dtype),
            cell=self.cell,
            pbc=self.pbc,
        )

    @torch.no_grad()
    def __call__(self, natoms, numbers, positions):
        """natoms (n,), numbers / positions concatenated over structures."""
        n = len(natoms)
        off = np.concatenate([[0], np.cumsum(natoms)])
        order = np.argsort(natoms, kind="stable")
        ecu = np.empty((n, 512), np.float32)
        smap = np.empty((n, 8), np.float32)
        ene = np.full(n, np.nan, np.float32)
        i = 0
        while i < n:
            j, tot = i, 0
            while j < n and (j == i or tot + natoms[order[j]] <= self.max_atoms):
                tot += natoms[order[j]]
                j += 1
            idx = order[i:j]
            systems = [
                self.systems(numbers[off[k] : off[k + 1]], positions[off[k] : off[k + 1]])
                for k in idx
            ]
            for calc in self.calculators:
                calc.add_neighbor_list(systems)
            systems = [s.to(self.dtype, self.device) for s in systems]
            out = self.model(systems, self.options, check_consistency=False)
            ecu[idx] = out["feature/ecumetric"].block().values.float().cpu().numpy()
            smap[idx] = out["feature"].block().values.float().cpu().numpy()
            if self.energy:
                ene[idx] = out["energy"].block().values.float().cpu().numpy()[:, 0]
            i = j
        return ecu, smap, ene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--block", type=int, default=100000)
    ap.add_argument("--max-atoms", type=int, default=60000)
    ap.add_argument("--limit", type=int, default=0, help="pilot: only N per block")
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="features")
    a = ap.parse_args()

    outdir = os.path.join(a.root, a.out)
    os.makedirs(outdir, exist_ok=True)
    feat = Featurizer(a.device, a.max_atoms)
    budget = a.minutes * 60
    longest, done = 0.0, 0
    cache = {}
    for s, b, lo, hi in blocks(a.root, a.block):
        name = os.path.join(outdir, f"s{s:02d}_b{b:05d}")
        if os.path.exists(name + ".npz"):
            continue
        if time.time() - T0 + 1.3 * longest > budget:
            print("time budget reached", flush=True)
            break
        try:
            os.close(os.open(name + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t = time.time()
        if s not in cache:
            d = os.path.join(a.root, "structures", f"shard_{s:02d}")
            nat = np.load(os.path.join(d, "natoms.npy"))
            cache.clear()
            cache[s] = (
                nat,
                np.concatenate([[0], np.cumsum(nat, dtype=np.int64)]),
                np.load(os.path.join(d, "numbers.npy"), mmap_mode="r"),
                np.load(os.path.join(d, "positions.npy"), mmap_mode="r"),
            )
        nat, off, num, pos = cache[s]
        if a.limit:
            hi = min(hi, lo + a.limit)
        ecu, smap, ene = feat(
            nat[lo:hi], np.asarray(num[off[lo] : off[hi]]), np.asarray(pos[off[lo] : off[hi]])
        )
        assert np.isfinite(ecu).all() and np.isfinite(smap).all()
        tmp = name + f".tmp{os.getpid()}.npz"
        np.savez(tmp, ecumetric=ecu, smap=smap, energy=ene, lo=lo, hi=hi)
        os.replace(tmp, name + ".npz")
        os.remove(name + ".lock")
        dt = time.time() - t
        longest = max(longest, dt)
        done += 1
        print(f"s{s:02d} b{b:05d} n={hi - lo} {dt:.1f}s {(hi - lo) / dt:.0f} struct/s",
              flush=True)
        if a.max_blocks and done >= a.max_blocks:
            break
    print("worker exit", done, "blocks", flush=True)


if __name__ == "__main__":
    main()
