import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "plotting"))
import epfl

OUT = HERE / "madcore-sizes"

BINS = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 1000)]
COLORS = [
    epfl.ACCRETE["charcoal"],
    epfl.ACCRETE["apricot"],
    epfl.ACCRETE["petrol"],
    epfl.ACCRETE["brick"],
    "#6BA6E0",
    "#2E6DB4",
    epfl.ACCRETE["indigo"],
]

FS_TICK = 17.5
FS_LABEL = 19.5
FS_LEGEND = 15.5


def main():
    k_set, size, structures = np.loadtxt(
        HERE / "data" / "size_counts.tsv",
        skiprows=1,
        dtype=np.int64,
        unpack=True,
    )
    ks = np.unique(k_set)
    atoms = size * structures
    total = np.asarray([atoms[k_set == k].sum() for k in ks])

    fig, ax = plt.subplots(figsize=(14.4, 5.2))
    x = np.arange(len(ks))
    bottom = np.zeros(len(ks))

    for (low, high), color in zip(BINS, COLORS):
        in_bin = (size >= low) & (size <= high)
        count = np.asarray([atoms[in_bin & (k_set == k)].sum() for k in ks])
        fraction = count / total

        label = str(low) if low == high else f"{low} to {high}"
        ax.bar(x, fraction, bottom=bottom, width=0.90, color=color, linewidth=0, label=label)
        bottom += fraction

    assert np.allclose(bottom, 1)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$2^{{{int(np.log2(k))}}}$" for k in ks], fontsize=FS_TICK)
    ax.tick_params(axis="x", pad=10, length=0)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_xlabel("$k$-set size", fontsize=FS_LABEL)
    ax.set_ylabel("fraction of atoms", fontsize=FS_LABEL)
    ax.set_ylim(0, 1)
    ax.margins(x=0)

    ax.legend(
        title="atoms per structure",
        title_fontsize=FS_LEGEND,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(BINS),
        fontsize=FS_LEGEND,
        frameon=False,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=1.6,
    )

    for suffix in (".png", ".pdf"):
        path = OUT.with_suffix(suffix)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
