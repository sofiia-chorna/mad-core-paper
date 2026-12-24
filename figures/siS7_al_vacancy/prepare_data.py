import csv
import sys
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from ase.io import read
from metatomic.torch import (
    ModelEvaluationOptions,
    ModelOutput,
    load_atomistic_model,
    systems_to_torch,
)
from vesin.metatomic import compute_requested_neighbors

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SCALER = HERE.parent.parent / "data" / "ecumetric_scaler.npz"

LATTICE_CONSTANT = 4.05
CUBIC_REPEATS = range(4, 9)


# mean and standard deviation of the atomic features
def compute_descriptor(atoms, model, scale):
    systems = systems_to_torch([atoms], dtype=torch.float32)
    compute_requested_neighbors(
        systems,
        system_length_unit="angstrom",
        model=model,
    )

    options = ModelEvaluationOptions(
        length_unit="angstrom",
        outputs={"features": ModelOutput(per_atom=True)},
    )

    with torch.no_grad():
        output = model(systems, options, check_consistency=False)

    features = output["features"].block().values.numpy().astype(float)
    mean = features.mean(axis=0)
    deviation = features.std(axis=0)

    return np.concatenate([mean, deviation]) / scale


def build_cells():
    cells = []

    # the first frame is the primitive cell and cannot hold a vacancy
    small_cells = read(DATA / "Al_fcc_cubic_supercells.xyz", index="1:")

    for atoms in small_cells:
        atoms.wrap()
        cells.append((atoms.info["name"], atoms))

    unit_cell = bulk("Al", "fcc", a=LATTICE_CONSTANT, cubic=True)

    for repeat in CUBIC_REPEATS:
        name = f"cubic {repeat}x{repeat}x{repeat}"
        cells.append((name, unit_cell.repeat(repeat)))

    return cells


def main():
    torch.set_num_threads(3)
    model = load_atomistic_model(sys.argv[1])
    scale = np.load(SCALER)["scale"].item()

    with open(DATA / "al_vacancy.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cell", "sites", "distance"])

        for name, perfect in build_cells():
            vacancy = perfect.copy()
            del vacancy[0]

            perfect_descriptor = compute_descriptor(perfect, model, scale)
            vacancy_descriptor = compute_descriptor(vacancy, model, scale)
            distance = np.linalg.norm(vacancy_descriptor - perfect_descriptor)

            writer.writerow([name, len(perfect), f"{distance:.6f}"])
            print(name, len(perfect), f"{distance:.6f}")


if __name__ == "__main__":
    main()
