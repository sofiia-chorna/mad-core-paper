from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

MIN_COUNT = 10
MIN_BINS = 2

SERIES = [
    ("k10", r"MAD-CORE $2^{10}$", "-"),
    ("k14", r"MAD-CORE $2^{14}$", "-"),
    ("k18", r"MAD-CORE $2^{18}$", "-"),
    ("k24", r"MAD-CORE $2^{24}$", "-"),
    ("sample", "random MAD-COSMO", "--"),
]


# join neighbouring bins until each one holds enough structures
def merge_bins(counts):
    filled = np.flatnonzero(counts)
    first, last = filled[0], filled[-1] + 1
    borders = [first]

    for stop in range(first + 1, last + 1):
        wide_enough = stop - borders[-1] >= MIN_BINS
        full_enough = counts[borders[-1]:stop].sum() >= MIN_COUNT

        if wide_enough and full_enough:
            borders.append(stop)

    borders[-1] = last

    return np.array(borders)


data = np.load(HERE / "data" / "ratio_histograms.npz")
edges = data["edges"]

plt.rcParams.update({"font.size": 16})
figure, axis = plt.subplots(figsize=(9.0, 5.0))

for key, label, style in SERIES:
    counts = data[f"hist_{key}"]
    borders = merge_bins(counts)
    merged = np.array([
        counts[start:stop].sum()
        for start, stop in zip(borders[:-1], borders[1:])
    ])
    assert merged.sum() == counts.sum()

    left, right = edges[borders[:-1]], edges[borders[1:]]
    density = merged / data[f"n_{key}"] / (right - left)

    axis.plot(
        (left + right) / 2,
        density,
        linestyle=style,
        linewidth=2,
        solid_joinstyle="round",
        label=label,
    )

axis.set_yscale("log")
axis.set_xlim(0.15, 2.0)
axis.set_ylim(1e-5, 50)
axis.set_xlabel("shortest contact / sum of covalent radii")
axis.set_ylabel("probability density")
axis.legend(loc="upper right", frameon=False, fontsize=14)

for suffix in (".png", ".pdf"):
    output = HERE / f"shortest-contact{suffix}"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    print("wrote", output)
