"""Check that our evaluation of the ecumetric explorer reproduces the published
MAD-CORE features and sketch-map coordinates.

usage: python -I 00_validate.py ROOT [N] [CHEMISCOPE_JSON_GZ]
"""

import gzip
import json
import os
import sys

import ase.io
import h5py
import numpy as np
import torch

import metatomic.torch as mta
import vesin.metatomic as vesin_metatomic
from huggingface_hub import hf_hub_download

root = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
mc = os.path.join(root, "madcore")
frames = ase.io.read(os.path.join(mc, "madcore_0-2pow18.extxyz.gz"), index=f":{n}",
                     format="extxyz")
with h5py.File(os.path.join(mc, "madcore_features_0-2pow18.h5")) as f:
    mean, scale = f["mean"][:], f["scale"][()]
    ref = (f["features"][:n] - mean) / scale
print("scale", scale, "mean[:3]", mean[:3])

path = hf_hub_download("lab-cosmo/ecumetric", "ecumetric_explorer.pt", revision="v1.0.0")
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = mta.load_atomistic_model(path).to(dev)
calcs = vesin_metatomic.neighbor_lists_for_model("angstrom", model)
opts = mta.ModelEvaluationOptions(
    length_unit="angstrom",
    outputs={k: mta.ModelOutput(sample_kind="system")
             for k in ("feature", "feature/ecumetric")},
)
ecu, smap = [], []
with torch.no_grad():
    for i in range(0, n, 8):
        systems = mta.systems_to_torch(frames[i : i + 8])
        for c in calcs:
            c.add_neighbor_list(systems)
        systems = [s.to(torch.float32, dev) for s in systems]
        out = model(systems, opts, check_consistency=False)
        ecu.append(out["feature/ecumetric"].block().values.cpu().numpy())
        smap.append(out["feature"].block().values.cpu().numpy())
ecu, smap = np.concatenate(ecu), np.concatenate(smap)

err = np.linalg.norm(ecu - ref, axis=1)
nrm = np.linalg.norm(ref, axis=1)
pbc = np.array([f.pbc.any() for f in frames])
print(f"features: n={n} |ref| median {np.median(nrm):.3f}; L2 error median "
      f"{np.median(err):.2e} p99 {np.quantile(err, .99):.2e} max {err.max():.2e} "
      f"(arg {err.argmax()})")
for lab, m in (("periodic", pbc), ("non-periodic", ~pbc)):
    if m.any():
        print(f"  {lab}: n={m.sum()} max err {err[m].max():.2e}")
print("  worst 5:", [(int(i), f"{err[i]:.2e}", len(frames[i]), str(frames[i].symbols)[:30])
                     for i in np.argsort(err)[-5:]])

if len(sys.argv) > 3:
    with gzip.open(sys.argv[3], "rt") as f:
        d = json.load(f)
    ref_s = np.array([d["properties"][f"smap {k}"]["values"][:n] for k in range(1, 9)]).T
    e = np.abs(smap - ref_s)
    print(f"smap: max abs err {e.max():.2e} median {np.median(e):.2e}; "
          f"range of smap {ref_s.min():.1f}..{ref_s.max():.1f}")
np.save(os.path.join(root, "out", "validate_err.npy"), err)
