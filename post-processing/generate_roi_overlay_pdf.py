#!/usr/bin/env python3
"""Export a montage PNG as PDF with ROI boxes drawn as editable vector rectangles."""

import argparse
import json
import os
from glob import glob

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def load_movie_order(raw_dir):
    raw_files = sorted(glob(os.path.join(raw_dir, "*.tif")))
    if not raw_files:
        raise SystemExit(f"No raw TIFF files found in {raw_dir}")
    return [os.path.basename(path) for path in raw_files]


def load_movie_rois(roi_json_root, movie_name):
    stem = os.path.splitext(movie_name)[0]
    roi_path = os.path.join(roi_json_root, stem, "rois.json")
    if not os.path.exists(roi_path):
        raise SystemExit(f"Missing ROI JSON for {movie_name}: {roi_path}")
    with open(roi_path, "r") as f:
        payload = json.load(f)
    return payload.get("rois", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--montage-png", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--roi-json-root", required=True)
    parser.add_argument("--out-pdf", required=True)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--line-width", type=float, default=1.8)
    parser.add_argument("--edge-color", default="white")
    args = parser.parse_args()

    movie_order = load_movie_order(args.raw_dir)
    if len(movie_order) != args.rows:
        raise SystemExit(
            f"Expected {args.rows} movies from {args.raw_dir}, found {len(movie_order)}"
        )

    img = Image.open(args.montage_png).convert("RGB")
    width, height = img.size
    panel_w = width / args.cols
    panel_h = height / args.rows

    fig_w = width / 200.0
    fig_h = height / 200.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.imshow(img, extent=[0, width, height, 0])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    for row_idx, movie_name in enumerate(movie_order):
        rois = load_movie_rois(args.roi_json_root, movie_name)
        row_y = row_idx * panel_h
        for col_idx in range(args.cols):
            col_x = col_idx * panel_w
            for roi in rois:
                rect = patches.Rectangle(
                    (col_x + roi["x"], row_y + roi["y"]),
                    roi["w"],
                    roi["h"],
                    linewidth=args.line_width,
                    edgecolor=args.edge_color,
                    facecolor="none",
                )
                ax.add_patch(rect)

    os.makedirs(os.path.dirname(args.out_pdf), exist_ok=True)
    fig.savefig(args.out_pdf, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    main()
