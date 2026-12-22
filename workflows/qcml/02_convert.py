"""Convert one QCML dft_force_field TFDS shard into flat .npy arrays.

usage: python -I 02_convert.py ROOT SHARD   (SHARD in 0..10)

Output directory ROOT/structures/shard_XX/ with
  natoms.npy (int32, n)         numbers.npy (uint8, sum natoms)
  positions.npy (float32, sum natoms x 3, Angstrom; source is Bohr)
  charge.npy, multiplicity.npy (int8)   is_outlier.npy (bool)
  pbe0_formation_energy.npy (float64, Hartree)   key_hash.npy (bytes)
Structures keep the native record order of the shard.
"""

import json
import os
import sys

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

BOHR = 0.529177210903  # Angstrom (CODATA 2018)

root, shard = sys.argv[1], int(sys.argv[2])
src = os.path.join(root, "raw/qcml/dft_force_field/1.0.0")
out = os.path.join(root, "structures", f"shard_{shard:02d}")
if os.path.exists(os.path.join(out, "done.json")):
    print("already done", out)
    sys.exit(0)
os.makedirs(out, exist_ok=True)

builder = tfds.builder_from_directory(src)
features = builder.info.features
path = os.path.join(src, f"qcml-full.tfrecord-{shard:05d}-of-00011")

keep = ["atomic_numbers", "positions", "charge", "multiplicity", "is_outlier",
        "pbe0_formation_energy", "key_hash"]


def decode(record):
    ex = features.deserialize_example(record)
    return {k: ex[k] for k in keep}


ds = tf.data.TFRecordDataset(path, buffer_size=1 << 26)
ds = ds.map(decode, num_parallel_calls=4, deterministic=True)
ds = ds.ragged_batch(8192).prefetch(4)

acc = {k: [] for k in keep + ["natoms"]}
n = 0
for b in ds:
    z = b["atomic_numbers"]
    p = b["positions"]
    nat = z.row_lengths().numpy().astype(np.int32)
    assert np.array_equal(nat, p.row_lengths().numpy())
    acc["natoms"].append(nat)
    acc["atomic_numbers"].append(z.flat_values.numpy().astype(np.uint8))
    acc["positions"].append(p.flat_values.numpy().astype(np.float32).reshape(-1, 3))
    acc["charge"].append(b["charge"].numpy().astype(np.int8))
    acc["multiplicity"].append(b["multiplicity"].numpy().astype(np.int8))
    acc["is_outlier"].append(b["is_outlier"].numpy().astype(bool))
    acc["pbe0_formation_energy"].append(b["pbe0_formation_energy"].numpy())
    acc["key_hash"].append(np.array(b["key_hash"].numpy(), dtype="S"))
    n += len(nat)

cat = {k: np.concatenate(v) for k, v in acc.items()}
cat["positions"] = (cat["positions"].astype(np.float64) * BOHR).astype(np.float32)
assert cat["natoms"].sum() == len(cat["atomic_numbers"]) == len(cat["positions"])
names = {"atomic_numbers": "numbers"}
for k, v in cat.items():
    np.save(os.path.join(out, names.get(k, k) + ".npy"), v)
info = {
    "n_structures": int(n),
    "n_atoms": int(cat["natoms"].sum()),
    "max_natoms": int(cat["natoms"].max()),
    "n_outliers": int(cat["is_outlier"].sum()),
    "elements": sorted(int(i) for i in np.unique(cat["atomic_numbers"])),
}
json.dump(info, open(os.path.join(out, "done.json"), "w"))
print(shard, info)
