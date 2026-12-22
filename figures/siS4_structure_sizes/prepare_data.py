import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RELEASE = Path("/capstor/store/cscs/swissai/aa002/mad-core/release/mad-core")
MAX_ATOMS = 1000


def load(name, manifest):
    path = RELEASE / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest["files"][name]["sha256"], name

    return np.load(path, mmap_mode="r")


def main():
    manifest = json.loads((RELEASE / "MANIFEST.json").read_text())
    offsets = load("na.npy", manifest)
    order = load("fps_order.npy", manifest)

    n = len(order)
    assert n == manifest["ns"] == 2**24
    assert offsets[0] == 0 and offsets[-1] == manifest["n_atoms"]
    assert (order == np.arange(n)).all()

    # the offsets mark where each structure starts so their differences are the sizes
    sizes = np.diff(offsets)
    assert sizes.min() >= 1 and sizes.max() <= MAX_ATOMS

    (HERE / "data").mkdir(exist_ok=True)

    with open(HERE / "data" / "size_counts.tsv", "w") as fh:
        fh.write("k_set_size\tatoms_per_structure\tstructures\n")

        for e in range(1, 25):
            k = 2**e
            counts = np.bincount(sizes[:k])

            for size in np.flatnonzero(counts):
                fh.write(f"{k}\t{size}\t{counts[size]}\n")

    print("wrote data/size_counts.tsv")


if __name__ == "__main__":
    main()
