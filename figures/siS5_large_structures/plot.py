import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent

GROUPS = [
    ("ODAC", "#00A79F"),
    ("Curated COFs", "#C94E3F"),
    ("Pyrene MOFs", "#F0C93B"),
]

VIEW_X = (-9.7, 4.4)
VIEW_Y = (-8.7, 3.0)
ZOOM_X = (-0.52, 0.25)
ZOOM_Y = (0.62, 1.04)


def draw_points(axis, point_size):
    axis.scatter(
        background[:, 0],
        background[:, 1],
        s=point_size,
        c="0.80",
        linewidths=0,
        rasterized=True,
    )

    for name, colour in GROUPS:
        selected = groups == name

        axis.scatter(
            points[selected, 0],
            points[selected, 1],
            s=point_size,
            color=colour,
            edgecolors="black",
            linewidths=0.05,
            rasterized=True,
        )

    axis.set_xticks([])
    axis.set_yticks([])

    for spine in axis.spines.values():
        spine.set_linewidth(0.5)


data = np.load(HERE.parent / "fig08_sketchmap" / "data" / "smap_points.npz")
background = data["background_xy"]

with open(HERE / "data" / "large_structures.tsv") as file:
    rows = list(csv.DictReader(file, delimiter="\t"))

points = np.array([[row["smap1"], row["smap2"]] for row in rows], dtype=float)
groups = np.array([row["group"] for row in rows])

figure, axis = plt.subplots(figsize=(7.0, 5.6))

draw_points(axis, point_size=1.5)
axis.set_xlim(VIEW_X)
axis.set_ylim(VIEW_Y)
axis.set_xlabel("SMAP 1", fontsize=12)
axis.set_ylabel("SMAP 2", fontsize=12)

inset = axis.inset_axes([0.58, 0.025, 0.40, 0.34])
draw_points(inset, point_size=4)
inset.set_xlim(ZOOM_X)
inset.set_ylim(ZOOM_Y)
axis.indicate_inset_zoom(inset, edgecolor="black", linewidth=0.5, alpha=1)

handles = [
    Patch(facecolor=colour, edgecolor="0.15", linewidth=0.4, label=name)
    for name, colour in GROUPS
]
axis.legend(
    handles=handles,
    loc="upper left",
    frameon=False,
    fontsize=12,
    handlelength=0.9,
    handletextpad=0.35,
)

for suffix in (".png", ".pdf"):
    output = HERE / f"large-structures{suffix}"
    figure.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", output)
