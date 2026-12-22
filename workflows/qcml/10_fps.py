"""Internal farthest point sampling (FPS) of the QCML non-outliers in the scaled
ecumetric space. MAD-CORE plays no role in the ordering.

usage: python -I 10_fps.py ROOT [--floor 0.3] [--minutes 45]

Starts from the first non-outlier structure and repeatedly picks the structure
farthest from all earlier picks. `epsilon[k]` is the distance of pick k to the
nearest earlier pick, i.e. the cover radius of the first k picks over the QCML
non-outliers (nan for the first pick).

The ordering is exact down to epsilon = FLOOR: a structure that is already
within FLOOR of a pick can never be selected above FLOOR, so it is dropped from
the working set. The run is resumable: state is saved in
ROOT/out/qcml_fps_state.npz when the time budget ends, and the ordering so far
is always in ROOT/out/qcml_fps.npz (index = global QCML index in pick order,
epsilon, d_nn = distance of the pick to MAD-CORE, floor, complete).
"""

import argparse
import os
import time

import h5py
import numpy as np
import torch

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--floor", type=float, default=0.3)
ap.add_argument("--minutes", type=float, default=45)
ap.add_argument("--name", default="qcml_fps", help="output file stem in ROOT/out")
a = ap.parse_args()
out = os.path.join(a.root, "out")
state_path = os.path.join(out, a.name + "_state.npz")
floor2 = a.floor**2

d_nn = np.load(os.path.join(out, "qcml_d_nn.npy"))
done_path = os.path.join(out, a.name + ".npz")
if os.path.exists(done_path) and not os.path.exists(state_path):
    z = np.load(done_path)
    if bool(z["complete"]) and float(z["floor"]) == a.floor:
        print("already complete:", len(z["index"]), "picks")
        raise SystemExit(0)
if os.path.exists(state_path):
    st = np.load(state_path)
    assert float(st["floor"]) == a.floor
    active, mind0 = st["active"], st["mind"]
    picks, eps = list(st["index"]), list(st["epsilon"])
    print(f"resuming: {len(picks)} picks, {len(active)} active", flush=True)
else:
    outlier = np.load(os.path.join(out, "qcml_meta.npz"))["is_outlier"]
    active = np.flatnonzero(~outlier)
    mind0 = np.full(len(active), np.inf, np.float32)
    picks, eps = [], []

# load the scaled features of the active rows (sequential scan of the file)
with h5py.File(os.path.join(out, "qcml_ecumetric_features.h5")) as f:
    mean, scale = f["mean"][:], f["scale"][()]
    X = np.empty((len(active), 512), np.float32)
    step = 1 << 20
    for lo in range(0, len(d_nn), step):
        m0, m1 = np.searchsorted(active, [lo, lo + step])
        if m1 > m0:
            X[m0:m1] = (f["features"][lo : lo + step][active[m0:m1] - lo] - mean) / scale
print(f"features loaded: {X.shape} in {time.time() - T0:.0f}s", flush=True)

# split over the available GPUs
ngpu = torch.cuda.device_count()
bounds = np.linspace(0, len(active), ngpu + 1).astype(int)
parts = []
for g in range(ngpu):
    sl = slice(bounds[g], bounds[g + 1])
    x = torch.from_numpy(X[sl]).to(f"cuda:{g}")
    parts.append({
        "x": x, "x2": (x * x).sum(1),
        "mind": torch.from_numpy(mind0[sl]).to(f"cuda:{g}"),
        "idx": torch.from_numpy(active[sl]).to(f"cuda:{g}"),
    })
del X


def update(p):
    """Account for the new pick with feature vector p (on cpu)."""
    for part in parts:
        q = p.to(part["x"].device)
        d = part["x2"] + (q * q).sum() - 2.0 * (part["x"] @ q)
        part["mind"] = torch.minimum(part["mind"], d.clamp_(min=0))


def save(complete):
    idx = np.array(picks, dtype=np.int64)
    np.savez(done_path, index=idx, epsilon=np.array(eps),
             d_nn=d_nn[idx], floor=a.floor, complete=complete)
    if complete:
        if os.path.exists(state_path):
            os.remove(state_path)
        return
    np.savez(state_path + ".tmp.npz", index=idx, epsilon=np.array(eps), floor=a.floor,
             active=np.concatenate([p["idx"].cpu().numpy() for p in parts]),
             mind=np.concatenate([p["mind"].cpu().numpy() for p in parts]))
    os.replace(state_path + ".tmp.npz", state_path)


if not picks:  # first pick: the first non-outlier structure
    picks.append(int(parts[0]["idx"][0]))
    eps.append(float("nan"))
    update(parts[0]["x"][0].cpu())

complete = False
t_loop = time.time()
n0 = len(picks)
while True:
    best = [p["mind"].max(0) for p in parts if len(p["mind"])]
    live = [p for p in parts if len(p["mind"])]
    vals = torch.stack([v.cpu() for v, _ in best])
    g = int(vals.argmax())
    v, j = best[g]
    if v.item() <= floor2:
        complete = True
        break
    if time.time() - T0 > a.minutes * 60:
        break
    picks.append(int(live[g]["idx"][j]))
    eps.append(float(v.sqrt()))
    update(live[g]["x"][j].cpu())
    if len(picks) % 500 == 0:
        for p in parts:  # drop rows that can no longer be picked above the floor
            keep = p["mind"] > floor2
            # compacting copies the kept rows: only do it when it frees enough
            # memory for the copy to fit next to the original
            if int(keep.sum()) > 0.6 * len(keep):
                continue
            for k in ("x", "x2", "mind", "idx"):
                p[k] = p[k][keep]
            torch.cuda.empty_cache()
        if len(picks) % 5000 == 0:
            n_act = sum(len(p["mind"]) for p in parts)
            print(f"{len(picks)} picks, epsilon {eps[-1]:.4f}, active {n_act}, "
                  f"{(len(picks) - n0) / (time.time() - t_loop):.0f} picks/s, "
                  f"{time.time() - T0:.0f}s", flush=True)

save(complete)
e = np.array(eps[1:])
d = d_nn[np.array(picks)]
print(f"done: {len(picks)} picks, final epsilon {eps[-1]:.4f}, complete={complete}")
for t in (1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.304, 0.25, 0.218):
    k = int((e > t).sum()) + 1
    print(f"  epsilon > {t}: first {k} picks, of which d_nn(MAD-CORE) > 0.4: "
          f"{int((d[:k] > 0.4).sum())}")
print("picks with d_nn > 0.4:", int((d > 0.4).sum()), "of", len(d))
