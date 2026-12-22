"""Exact nearest MAD-CORE neighbour (Euclidean, scaled ecumetric space) of every
QCML structure.

usage: python -I 05_nn.py ROOT prepare          # build madcore_scaled.npy once
       python -I 05_nn.py ROOT run [--minutes 50] [--check]

`run` handles the feature blocks written by 03_featurize.py with the same
lock/claim scheme; for block sXX_bYYYYY it writes ROOT/nn/sXX_bYYYYY.npz with
  d_nn (n,) float64   distance to the nearest MAD-CORE point
  nn_index (n,) int64 MAD-CORE fps_order of that point
The search is brute force on the GPU in float32 (|q|^2+|r|^2-2q.r); the K best
candidates are then re-evaluated in float64 from the stored vectors, so the
result does not suffer from cancellation.
"""

import argparse
import glob
import os
import time

import h5py
import numpy as np
import torch

T0 = time.time()
FILES = ["0-2pow18", "2pow18-2pow19", "2pow19-2pow20", "2pow20-2pow21",
         "2pow21-2pow22", "2pow22-2pow23", "2pow23-2pow24"]
N = 1 << 24
K = 8


def prepare(root):
    dst = os.path.join(root, "madcore", "madcore_scaled.npy")
    if os.path.exists(dst):
        print("exists", dst)
        return
    out = np.lib.format.open_memmap(dst + ".tmp", mode="w+", dtype=np.float32,
                                    shape=(N, 512))
    row, ref = 0, None
    for name in FILES:
        with h5py.File(os.path.join(root, "madcore", f"madcore_features_{name}.h5")) as f:
            mean, scale = f["mean"][:], f["scale"][()]
            if ref is None:
                ref = (mean, scale)
            assert np.array_equal(mean, ref[0]) and scale == ref[1]
            n = f["features"].shape[0]
            for lo in range(0, n, 1 << 18):
                x = f["features"][lo : lo + (1 << 18)]
                out[row : row + len(x)] = (x - mean) / scale
                row += len(x)
        print(name, row, flush=True)
    assert row == N
    out.flush()
    del out
    os.replace(dst + ".tmp", dst)


class Searcher:
    def __init__(self, root, device, ref_chunk=1 << 20):
        self.ref = np.load(os.path.join(root, "madcore", "madcore_scaled.npy"),
                           mmap_mode="r")
        self.dev = device
        self.chunks = []
        for lo in range(0, N, ref_chunk):
            r = torch.from_numpy(np.ascontiguousarray(self.ref[lo : lo + ref_chunk]))
            r = r.to(device)
            self.chunks.append((lo, r, (r.double() ** 2).sum(1).float()))
        print(f"reference on {device}: {time.time() - T0:.0f}s", flush=True)

    @torch.no_grad()
    def __call__(self, q_np, qbatch=2048):
        n = len(q_np)
        d_out = np.empty(n, np.float64)
        i_out = np.empty(n, np.int64)
        for a in range(0, n, qbatch):
            q = torch.from_numpy(q_np[a : a + qbatch]).to(self.dev)
            best_d = best_i = None
            for lo, r, r2 in self.chunks:
                d = torch.addmm(r2[None, :].expand(len(q), -1), q, r.T, alpha=-2.0)
                dk, ik = torch.topk(d, K, dim=1, largest=False)
                ik += lo
                if best_d is None:
                    best_d, best_i = dk, ik
                else:
                    cd, ci = torch.cat([best_d, dk], 1), torch.cat([best_i, ik], 1)
                    best_d, sel = torch.topk(cd, K, dim=1, largest=False)
                    best_i = torch.gather(ci, 1, sel)
            # exact float64 refinement of the K candidates
            cand = best_i.cpu().numpy()
            flat, inv = np.unique(cand, return_inverse=True)
            rv = torch.from_numpy(self.ref[flat]).to(self.dev).double()
            rv = rv[torch.from_numpy(inv.reshape(cand.shape)).to(self.dev)]
            d2 = ((rv - q.double()[:, None, :]) ** 2).sum(-1)
            m, j = d2.min(1)
            d_out[a : a + len(q)] = m.sqrt().cpu().numpy()
            i_out[a : a + len(q)] = cand[np.arange(len(q)), j.cpu().numpy()]
        return d_out, i_out


def check(root, s):
    """Independent float64 CPU check, plus self-query of MAD-CORE rows."""
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(N, 2000, replace=False))
    d, i = s(np.ascontiguousarray(s.ref[rows]))
    print("self-query: max d", d.max(), "index ok", np.array_equal(i, rows))
    f = sorted(glob.glob(os.path.join(root, "features", "s*_b*.npz")))[0]
    q = np.load(f)["ecumetric"][:200]
    d, i = s(q)
    best = np.full(len(q), np.inf)
    arg = np.zeros(len(q), np.int64)
    q64 = torch.from_numpy(q).double()
    for lo in range(0, N, 1 << 18):
        r = torch.from_numpy(np.ascontiguousarray(s.ref[lo : lo + (1 << 18)])).double()
        dd = torch.cdist(q64, r)
        m, j = dd.min(1)
        upd = m.numpy() < best
        best[upd] = m.numpy()[upd]
        arg[upd] = j.numpy()[upd] + lo
    print("cpu float64 check: max |dd|", np.abs(best - d).max(),
          "index agreement", (arg == i).mean(), "d range", d.min(), d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("mode", choices=["prepare", "run"])
    ap.add_argument("--minutes", type=float, default=50)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.mode == "prepare":
        return prepare(a.root)
    outdir = os.path.join(a.root, "nn")
    os.makedirs(outdir, exist_ok=True)
    s = Searcher(a.root, a.device)
    if a.check:
        check(a.root, s)
    longest = 0.0
    for f in sorted(glob.glob(os.path.join(a.root, "features", "s*_b*.npz"))):
        name = os.path.join(outdir, os.path.basename(f)[:-4])
        if os.path.exists(name + ".npz"):
            continue
        if time.time() - T0 + 1.3 * longest > a.minutes * 60:
            print("time budget reached", flush=True)
            break
        try:
            os.close(os.open(name + ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t = time.time()
        q = np.load(f)["ecumetric"]
        d, i = s(q)
        tmp = name + f".tmp{os.getpid()}.npz"
        np.savez(tmp, d_nn=d, nn_index=i)
        os.replace(tmp, name + ".npz")
        os.remove(name + ".lock")
        dt = time.time() - t
        longest = max(longest, dt)
        print(f"{os.path.basename(name)} n={len(q)} {dt:.1f}s {len(q) / dt:.0f} q/s "
              f"max d {d.max():.3f}", flush=True)
    print("worker exit", flush=True)


if __name__ == "__main__":
    main()
