import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

HERE = Path(__file__).resolve().parent

MADCORE_RADIUS = 0.218
LABELLED_SITES = (4, 8, 16, 32, 64, 128, 256, 500, 2048)


def main():
    with open(HERE / "data" / "al_vacancy.csv") as file:
        rows = list(csv.DictReader(file))

    sites = [int(row["sites"]) for row in rows]
    distances = [float(row["distance"]) for row in rows]
    tick_labels = [str(count) if count in LABELLED_SITES else "" for count in sites]

    plt.rcParams.update({"font.size": 16, "pdf.fonttype": 42})
    figure, axis = plt.subplots(figsize=(9, 5.6))

    axis.plot(
        sites,
        distances,
        marker="o",
        markersize=7,
        markeredgecolor="black",
        linewidth=2,
        color="C0",
        zorder=3,
    )

    axis.axhline(MADCORE_RADIUS, color="black", linestyle="--", linewidth=1.5)
    axis.text(
        2400,
        MADCORE_RADIUS * 1.07,
        "MAD-CORE coverage radius",
        ha="right",
        va="bottom",
    )

    axis.set_xscale("log")
    axis.set_xlim(3.3, 2600)
    axis.set_xticks(sites, labels=tick_labels, fontsize=14)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("number of sites in the Al supercell", labelpad=7)

    axis.set_yscale("log")
    axis.set_ylim(0.009, 1)
    axis.set_yticks([0.01, 0.1, 1], labels=["0.01", "0.1", "1"])
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_ylabel("ecumetric distance to perfect Al", labelpad=8)

    for suffix in (".png", ".pdf"):
        output = HERE / f"al-vacancy{suffix}"
        figure.savefig(output, dpi=200, bbox_inches="tight")
        print("wrote", output)


if __name__ == "__main__":
    main()
