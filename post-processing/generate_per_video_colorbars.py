#!/usr/bin/env python3
"""Render one colorbar per sample row for per-video normalized montages."""

import argparse
import json
import math
import os

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales-json", required=True)
    parser.add_argument("--out-png", required=True)
    args = parser.parse_args()

    with open(args.scales_json, "r") as f:
        payload = json.load(f)

    if payload.get("normalization") != "per_video_robust":
        raise SystemExit("Expected a per_video_robust scales JSON")

    cmap_name = payload.get("cmap", "plasma")
    scales = list(payload["scales"].items())
    n_rows = len(scales)
    if n_rows == 0:
        raise SystemExit("No scales found in JSON")

    gradient = np.linspace(0.0, 1.0, 256).reshape(-1, 1)
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=1,
        figsize=(3.4, max(7.5, 2.0 * n_rows)),
        constrained_layout=True,
    )
    if n_rows == 1:
        axes = [axes]

    for idx, ((movie_name, scale), ax) in enumerate(zip(scales, axes), start=1):
        vmin = float(scale["vmin"])
        vmax = float(scale["vmax"])
        ax.imshow(gradient, cmap=cm.get_cmap(cmap_name), aspect="auto", origin="lower")
        ax.set_xticks([])
        ax.set_yticks([0, 255])
        ax.set_yticklabels(["0", "1"])
        ax.set_ylabel("Norm.", rotation=90, labelpad=10)

        label = (
            f"Sample {idx}\n"
            f"clip {vmin:g} to {vmax:g} a.u.\n"
            f"{os.path.splitext(movie_name)[0]}"
        )
        ax.set_title(label, fontsize=11, pad=8)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)

    fig.suptitle(
        "Per-video robust normalization colorbars\n"
        "(0 = row-specific lower clip, 1 = row-specific upper clip)",
        fontsize=13,
    )
    fig.savefig(args.out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
