"""Accretion of QCML onto MAD-CORE with the coresets code
(https://github.com/sofiia-chorna/coresets, `accrete_sharded`).

usage: python -I 11_accrete.py ROOT prepare
       torchrun --nproc_per_node=NGPU 11_accrete.py ROOT run [--max-k 24]

Anchor     : the 2^24 MAD-CORE structures, in their published FPS order
             (ROOT/madcore/madcore_scaled.npy, row = fps_order).
Candidates : the internal-FPS picks of the QCML non-outliers down to
             epsilon = 0.218 (ROOT/out/qcml_fps_0218.npz), i.e. a subset of
             QCML such that every non-outlier is within 0.218 of a candidate.
Global row index: < 2^24 is a MAD-CORE structure (its fps_order), otherwise
row - 2^24 indexes ROOT/out/accrete/cand_index.npy (global QCML indices).

The run checkpoints to ROOT/out/accrete/ckpt_* and resumes from there; the
final ordering is ROOT/out/accrete/coreset.npy.
"""

import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("mode", choices=["prepare", "run"])
ap.add_argument("--max-k", type=int, default=24)
ap.add_argument("--checkpoint-every", type=int, default=20000)
a = ap.parse_args()
N_ANCHOR = 1 << 24
acc = os.path.join(a.root, "out", "accrete")
os.makedirs(acc, exist_ok=True)

if a.mode == "prepare":
    import h5py

    fps = np.load(os.path.join(a.root, "out", "qcml_fps_0218.npz"))
    assert bool(fps["complete"])
    idx = fps["index"]
    order = np.argsort(idx)
    with h5py.File(os.path.join(a.root, "out", "qcml_ecumetric_features.h5")) as f:
        mean, scale = f["mean"][:], f["scale"][()]
        X = np.empty((len(idx), 512), np.float32)
        srt = idx[order]
        step = 1 << 20
        for lo in range(0, f["features"].shape[0], step):
            m0, m1 = np.searchsorted(srt, [lo, lo + step])
            if m1 > m0:
                X[order[m0:m1]] = (f["features"][lo : lo + step][srt[m0:m1] - lo] - mean) / scale
    np.save(os.path.join(acc, "candidates.npy"), X)
    np.save(os.path.join(acc, "cand_index.npy"), idx)
    print("candidates", X.shape)
    raise SystemExit(0)

import torch
import torch.distributed as dist

from coresets import accrete_sharded, compute_shard_layout, warmup_fast_fps

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())

anchor = np.load(os.path.join(a.root, "madcore", "madcore_scaled.npy"), mmap_mode="r")
cand = np.load(os.path.join(acc, "candidates.npy"), mmap_mode="r")
assert anchor.shape[0] == N_ANCHOR
n_total = N_ANCHOR + cand.shape[0]
sizes, offsets = compute_shard_layout(n_total, world)
lo, hi = offsets[rank], offsets[rank] + sizes[rank]
parts = []
if lo < N_ANCHOR:
    parts.append(np.asarray(anchor[lo : min(hi, N_ANCHOR)]))
if hi > N_ANCHOR:
    parts.append(np.asarray(cand[max(lo, N_ANCHOR) - N_ANCHOR : hi - N_ANCHOR]))
X_local = torch.from_numpy(np.concatenate(parts)).cuda()
assert X_local.shape[0] == sizes[rank]
del parts
if rank == 0:
    print(f"rows {n_total} = {N_ANCHOR} anchor + {cand.shape[0]} candidates; "
          f"{world} ranks; max_k {a.max_k}", flush=True)

prefix = os.path.join(acc, "ckpt")
resume = prefix if os.path.exists(prefix + "_latest.txt") else None
warmup_fast_fps()
coreset = accrete_sharded(
    X_local,
    anchor_order=torch.arange(N_ANCHOR, device=X_local.device),
    n_anchor=N_ANCHOR,
    max_k=a.max_k,
    checkpoint_path=prefix,
    resume_from=resume,
    checkpoint_every=a.checkpoint_every,
    verbose=(rank == 0),
)
if rank == 0:
    c = coreset.cpu().numpy()
    np.save(os.path.join(acc, "coreset.npy"), c)
    print("level  size  from MAD-CORE  from QCML  kept of original level")
    for k in range(1, a.max_k + 1):
        lev = c[: 2**k]
        print(f"{k:5d} {len(lev):9d} {(lev < N_ANCHOR).sum():9d} {(lev >= N_ANCHOR).sum():8d} "
              f"{(lev < 2**k).sum():9d}")
dist.destroy_process_group()
