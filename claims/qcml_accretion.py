import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "workflows" / "qcml"
OUT = HERE / "out" / "qcml_accretion.json"
SIZES = [2**14, 12288]


def read_selection(name):
    return np.loadtxt(RECORDS / "fps_comparison" / name, delimiter=",", skiprows=1)


def main():
    levels = np.loadtxt(RECORDS / "accretion_levels.tsv", skiprows=1)
    level, size, retained, finer, qcml = levels[:, :5].astype(int).T

    assert (retained + finer + qcml == size).all()

    fresh = read_selection("fresh.csv")
    accretion = read_selection("replay.csv")
    powers = 2 ** np.arange(1, 15)
    radius_ratio = accretion[powers - 1, 3] / fresh[powers - 1, 3]

    comparison = {}

    for n in SIZES:
        comparison[n] = {
            "retained_by_accretion": int((accretion[:n, 1] < n).sum()),
            "retained_by_fresh_fps": int((fresh[:n, 1] < n).sum()),
            "radius_accretion": float(accretion[n - 1, 3]),
            "radius_fresh_fps": float(fresh[n - 1, 3]),
        }

    result = {
        "last_level_with_all_members": int(level[retained == size].max()),
        "deepest_level": int(level[-1]),
        "qcml_at_deepest_level": int(qcml[-1]),
        "from_finer_levels_at_deepest_level": int(finer[-1]),
        "replaced_at_deepest_level": int(size[-1] - retained[-1]),
        "retained_fraction_at_deepest_level": float(retained[-1] / size[-1]),
        "largest_radius_difference_at_powers_of_two": float(np.abs(radius_ratio - 1).max()),
        "fresh_fps_comparison": comparison,
    }

    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
