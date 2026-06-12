#!/usr/bin/env python3
"""Apply per-frame Gaussian background subtraction to TIFF stacks."""

import argparse
import os
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter


def iter_tiff_frames(path):
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) > 1:
            for page in tif.pages:
                yield page.asarray()
            return

        arr = tif.pages[0].asarray()
        if arr.ndim != 3:
            raise ValueError(f"Unexpected TIFF shape for {path}: {arr.shape}")

        t_axis = int(np.argmax(arr.shape))
        if t_axis == 0:
            for i in range(arr.shape[0]):
                yield arr[i]
        elif t_axis == 2:
            for i in range(arr.shape[2]):
                yield arr[:, :, i]
        else:
            for i in range(arr.shape[1]):
                yield arr[:, i, :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--sigma", type=float, default=30)
    parser.add_argument("--prefix", default="D-BG-")
    args = parser.parse_args()

    files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith(('.tif', '.tiff')) and not f.startswith(args.prefix)
    )
    if not files:
        raise SystemExit("No TIFF files found")

    for name in files:
        in_path = os.path.join(args.input_dir, name)
        out_name = f"{args.prefix}{name}"
        out_path = os.path.join(args.input_dir, out_name)
        print(f"Processing {name} -> {out_name}")

        with tifffile.TiffWriter(out_path, bigtiff=True) as tif:
            for frame in iter_tiff_frames(in_path):
                frame = frame.astype(np.float32)
                bg = gaussian_filter(frame, sigma=args.sigma)
                out = frame - bg
                out[out < 0] = 0
                # preserve dtype as float32 to avoid clipping
                tif.write(out.astype(np.float32))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
