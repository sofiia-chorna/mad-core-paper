import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS = HERE.parent / "figures" / "siS4_structure_sizes" / "data" / "size_counts.tsv"
OUT = HERE / "out" / "structure_sizes.json"


def larger_than(table, k, size):
    prefix = table[table[:, 0] == k]
    sizes, structures = prefix[:, 1], prefix[:, 2]
    large = sizes > size

    return {
        "k_set_size": k,
        "more_atoms_than": size,
        "structures": int(structures[large].sum()),
        "fraction_of_atoms": float((sizes * structures)[large].sum() / (sizes * structures).sum()),
    }


def main():
    table = np.loadtxt(COUNTS, skiprows=1, dtype=np.int64)

    result = [
        larger_than(table, 2**12, 10),
        larger_than(table, 2**24, 50),
        larger_than(table, 2**24, 100),
    ]

    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
