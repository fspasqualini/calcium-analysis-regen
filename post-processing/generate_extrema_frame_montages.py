#!/usr/bin/env python3
"""Generate 5x4 montage PNGs for per-movie max/raw and min/raw intensity frames."""

import argparse
import json
import os
import zipfile
from glob import glob

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw, ImageFont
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


def get_frame_at(path, frame_index):
    for idx, frame in enumerate(iter_tiff_frames(path)):
        if idx == frame_index:
            return frame
    raise IndexError(f"Frame {frame_index} out of range for {path}")


def process_frame(frame, bg_sigma=None):
    frame = frame.astype(np.float32)
    if bg_sigma is not None:
        bg = gaussian_filter(frame, sigma=bg_sigma)
        frame = frame - bg
        frame[frame < 0] = 0
    return frame


def build_colormap_lut(name="plasma"):
    cmap = cm.get_cmap(name, 256)
    return (cmap(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def normalize_frame(frame, vmin, vmax, lut):
    if vmax <= vmin:
        return np.zeros((frame.shape[0], frame.shape[1], 3), dtype=np.uint8)
    scaled = (frame.astype(np.float32) - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    idx = (scaled * 255.0).astype(np.uint8)
    return lut[idx]


def extract_fast_file(raw_name, zip_paths, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, raw_name)
    if os.path.exists(out_path):
        return out_path

    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith(f"/{raw_name}") or member.endswith(f"_{raw_name}"):
                    zf.extract(member, cache_dir)
                    extracted = os.path.join(cache_dir, member)
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    os.replace(extracted, out_path)
                    return out_path
    return None


def find_deepcad_file(raw_name, deepcad_dir):
    stem = os.path.splitext(raw_name)[0]
    pattern = os.path.join(deepcad_dir, f"{stem}_E_10_Iter_6350_output.tif")
    matches = glob(pattern)
    return matches[0] if matches else None


def load_font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_text_with_outline(draw, position, text, font, fill=(255, 255, 255), outline=(0, 0, 0)):
    x, y = position
    for dx in (-1, 1, 0, 0):
        for dy in (-1, 1, 0, 0):
            draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text(position, text, font=font, fill=fill)


def draw_label_top_right(draw, frame_size, text, font, pad=12, fill=(255, 255, 255), outline=(0, 0, 0)):
    w, h = frame_size
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    x = w - pad - text_w
    y = pad
    draw_text_with_outline(draw, (x, y), text, font, fill=fill, outline=outline)


def draw_label_bottom_left(draw, frame_size, text, font, pad=12, fill=(255, 255, 255), outline=(0, 0, 0)):
    _, h = frame_size
    bbox = draw.textbbox((0, 0), text, font=font)
    text_h = bbox[3] - bbox[1]
    x = pad
    y = h - pad - text_h
    draw_text_with_outline(draw, (x, y), text, font, fill=fill, outline=outline)


def annotate_panel(frame_rgb, row_label=None, col_label=None):
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    font = load_font(44)
    frame_size = img.size
    if col_label:
        draw_label_top_right(draw, frame_size, col_label, font)
    if row_label:
        draw_label_bottom_left(draw, frame_size, row_label, font)
    return np.asarray(img)


def draw_roi_boxes(frame_rgb, rois, color=(255, 255, 255), width=2):
    if not rois:
        return frame_rgb

    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    for roi in rois:
        x0 = int(roi["x"])
        y0 = int(roi["y"])
        x1 = x0 + int(roi["w"])
        y1 = y0 + int(roi["h"])
        for offset in range(width):
            draw.rectangle([x0 - offset, y0 - offset, x1 + offset, y1 + offset], outline=color)
    return np.asarray(img)


def add_scalebar(frame_rgb, microns=250, fov_microns=1500):
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)

    h, w = frame_rgb.shape[:2]
    bar_len = int(round(w * (microns / fov_microns)))
    bar_height = max(4, h // 200) * 4
    pad = 12

    bar_len = min(bar_len, w - 2 * pad)
    x1 = w - pad
    x0 = x1 - bar_len
    y1 = h - pad
    y0 = y1 - bar_height

    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255))
    draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0))
    return np.asarray(img)


def save_colorbar_png(out_path, cmap_name, vmin, vmax):
    fig, ax = plt.subplots(figsize=(2.2, 6))
    fig.subplots_adjust(left=0.45, right=0.75)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap=cm.get_cmap(cmap_name))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax)
    cbar.set_label("Intensity (a.u.)")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def resolve_panel_paths(raw_dir, fast_zip_glob, deepcad_dir_glob, ted_dir, cache_dir):
    raw_files = sorted(glob(os.path.join(raw_dir, "*.tif")))
    if not raw_files:
        raise SystemExit(f"No raw files found in {raw_dir}")

    fast_zips = sorted(glob(fast_zip_glob))
    if not fast_zips:
        raise SystemExit(f"No FAST zip files found for {fast_zip_glob}")

    deepcad_dirs = sorted(glob(deepcad_dir_glob))
    if not deepcad_dirs:
        raise SystemExit(f"No DeepCAD-RT folder found for {deepcad_dir_glob}")
    deepcad_dir = deepcad_dirs[0]

    panel_rows = []
    for raw_path in raw_files:
        raw_name = os.path.basename(raw_path)
        fast_path = extract_fast_file(raw_name, fast_zips, cache_dir)
        deepcad_path = find_deepcad_file(raw_name, deepcad_dir)
        ted_path = os.path.join(ted_dir, raw_name)

        missing = [
            name
            for name, path in [
                ("FAST", fast_path),
                ("DeepCAD-RT", deepcad_path),
                ("TeD", ted_path),
            ]
            if path is None or not os.path.exists(path)
        ]
        if missing:
            raise SystemExit(f"Missing inputs for {raw_name}: {', '.join(missing)}")

        panel_rows.append(
            {
                "movie": raw_name,
                "paths": {
                    "raw": raw_path,
                    "fast_bg": fast_path,
                    "deepcad_bg": deepcad_path,
                    "ted_bg": ted_path,
                },
            }
        )
    return panel_rows


def load_extrema_indices(trace_csv):
    df = pd.read_csv(trace_csv)
    extrema = {}
    for movie, group in df.groupby("movie"):
        group = group.reset_index(drop=True)
        extrema[movie] = {
            "max": int(group["raw"].idxmax()),
            "min": int(group["raw"].idxmin()),
        }
    return extrema


def load_movie_rois(roi_json_root, movie_name):
    stem = os.path.splitext(movie_name)[0]
    roi_path = os.path.join(roi_json_root, stem, "rois.json")
    if not os.path.exists(roi_path):
        raise SystemExit(f"Missing ROI JSON for {movie_name}: {roi_path}")
    with open(roi_path, "r") as f:
        payload = json.load(f)
    return payload.get("rois", [])


def sample_processed_pixels(path, bg_sigma, frame_step, pixel_step):
    samples = []
    for idx, frame in enumerate(iter_tiff_frames(path)):
        if idx % frame_step != 0:
            continue
        processed = process_frame(frame, bg_sigma=bg_sigma)
        samples.append(processed[::pixel_step, ::pixel_step].ravel())
    if not samples:
        raise ValueError(f"No sampled pixels collected from {path}")
    return np.concatenate(samples)


def robust_scale_for_paths(paths, low_pct, high_pct, frame_step, pixel_step):
    collected = []
    for path, bg_sigma in paths:
        collected.append(sample_processed_pixels(path, bg_sigma, frame_step, pixel_step))
    values = np.concatenate(collected)
    return float(np.percentile(values, low_pct)), float(np.percentile(values, high_pct))


def compute_scale_lookup(panel_rows, normalization, vmin, vmax, low_pct, high_pct, frame_step, pixel_step, bg_sigma):
    if normalization == "fixed":
        return {"global": (float(vmin), float(vmax))}

    if normalization == "global_robust":
        paths = []
        for row in panel_rows:
            paths.extend(
                [
                    (row["paths"]["raw"], None),
                    (row["paths"]["fast_bg"], bg_sigma),
                    (row["paths"]["deepcad_bg"], bg_sigma),
                    (row["paths"]["ted_bg"], bg_sigma),
                ]
            )
        return {"global": robust_scale_for_paths(paths, low_pct, high_pct, frame_step, pixel_step)}

    if normalization == "per_video_robust":
        lookup = {}
        for row in panel_rows:
            paths = [
                (row["paths"]["raw"], None),
                (row["paths"]["fast_bg"], bg_sigma),
                (row["paths"]["deepcad_bg"], bg_sigma),
                (row["paths"]["ted_bg"], bg_sigma),
            ]
            lookup[row["movie"]] = robust_scale_for_paths(paths, low_pct, high_pct, frame_step, pixel_step)
        return lookup

    raise ValueError(f"Unsupported normalization mode: {normalization}")


def create_montage(panel_rows, extrema_indices, out_path, mode, cmap_name, scale_lookup, normalization, bg_sigma, roi_json_root=None):
    lut = build_colormap_lut(cmap_name)
    row_images = []
    column_labels = ["Raw", "FAST", "DeepCAD-RT", "TeD"]

    for row_idx, row in enumerate(panel_rows):
        frame_index = extrema_indices[row["movie"]][mode]
        if normalization == "per_video_robust":
            vmin, vmax = scale_lookup[row["movie"]]
        else:
            vmin, vmax = scale_lookup["global"]

        raw = normalize_frame(process_frame(get_frame_at(row["paths"]["raw"], frame_index)), vmin, vmax, lut)
        fast = normalize_frame(process_frame(get_frame_at(row["paths"]["fast_bg"], frame_index), bg_sigma=bg_sigma), vmin, vmax, lut)
        deepcad = normalize_frame(process_frame(get_frame_at(row["paths"]["deepcad_bg"], frame_index), bg_sigma=bg_sigma), vmin, vmax, lut)
        ted = normalize_frame(process_frame(get_frame_at(row["paths"]["ted_bg"], frame_index), bg_sigma=bg_sigma), vmin, vmax, lut)

        if roi_json_root is not None:
            rois = load_movie_rois(roi_json_root, row["movie"])
            raw = draw_roi_boxes(raw, rois)
            fast = draw_roi_boxes(fast, rois)
            deepcad = draw_roi_boxes(deepcad, rois)
            ted = draw_roi_boxes(ted, rois)

        row_label = f"Sample {row_idx + 1}"
        raw = annotate_panel(
            raw,
            row_label=row_label,
            col_label=column_labels[0] if row_idx == 0 else None,
        )
        fast = annotate_panel(fast, col_label=column_labels[1] if row_idx == 0 else None)
        deepcad = annotate_panel(deepcad, col_label=column_labels[2] if row_idx == 0 else None)
        ted = annotate_panel(ted, col_label=column_labels[3] if row_idx == 0 else None)
        if row_idx == len(panel_rows) - 1:
            ted = add_scalebar(ted)

        row_images.append(np.concatenate([raw, fast, deepcad, ted], axis=1))

    montage = np.concatenate(row_images, axis=0)
    Image.fromarray(montage).save(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-csv", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--fast-zip-glob", required=True)
    parser.add_argument("--deepcad-dir", required=True)
    parser.add_argument("--ted-dir", required=True)
    parser.add_argument("--out-max", required=True)
    parser.add_argument("--out-min", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--bg-sigma", type=float, default=30.0)
    parser.add_argument("--cmap", default="plasma")
    parser.add_argument("--normalization", choices=["fixed", "global_robust", "per_video_robust"], default="fixed")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    parser.add_argument("--low-pct", type=float, default=0.5)
    parser.add_argument("--high-pct", type=float, default=99.5)
    parser.add_argument("--frame-step", type=int, default=16)
    parser.add_argument("--pixel-step", type=int, default=4)
    parser.add_argument("--out-colorbar", help="Only meaningful for fixed/global_robust modes")
    parser.add_argument("--out-scales-json", help="Write chosen normalization scale(s) as JSON")
    parser.add_argument("--roi-json-root", help="Root folder containing per-movie rois.json files")
    parser.add_argument("--out-max-with-rois", help="Optional max-intensity montage with ROI boxes overlaid")
    args = parser.parse_args()

    if args.normalization == "fixed" and (args.vmin is None or args.vmax is None):
        raise SystemExit("--vmin and --vmax are required when --normalization fixed is used")

    extrema_indices = load_extrema_indices(args.trace_csv)
    panel_rows = resolve_panel_paths(
        raw_dir=args.raw_dir,
        fast_zip_glob=args.fast_zip_glob,
        deepcad_dir_glob=args.deepcad_dir,
        ted_dir=args.ted_dir,
        cache_dir=args.cache_dir,
    )

    scale_lookup = compute_scale_lookup(
        panel_rows=panel_rows,
        normalization=args.normalization,
        vmin=args.vmin,
        vmax=args.vmax,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
        frame_step=args.frame_step,
        pixel_step=args.pixel_step,
        bg_sigma=args.bg_sigma,
    )

    os.makedirs(os.path.dirname(args.out_max), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_min), exist_ok=True)
    if args.out_colorbar:
        os.makedirs(os.path.dirname(args.out_colorbar), exist_ok=True)
    if args.out_scales_json:
        os.makedirs(os.path.dirname(args.out_scales_json), exist_ok=True)

    create_montage(panel_rows, extrema_indices, args.out_max, "max", args.cmap, scale_lookup, args.normalization, args.bg_sigma)
    create_montage(panel_rows, extrema_indices, args.out_min, "min", args.cmap, scale_lookup, args.normalization, args.bg_sigma)
    if args.out_max_with_rois:
        os.makedirs(os.path.dirname(args.out_max_with_rois), exist_ok=True)
        create_montage(
            panel_rows,
            extrema_indices,
            args.out_max_with_rois,
            "max",
            args.cmap,
            scale_lookup,
            args.normalization,
            args.bg_sigma,
            roi_json_root=args.roi_json_root,
        )

    if args.out_colorbar and args.normalization != "per_video_robust":
        global_vmin, global_vmax = scale_lookup["global"]
        save_colorbar_png(args.out_colorbar, args.cmap, global_vmin, global_vmax)

    if args.out_scales_json:
        serializable = {
            key: {"vmin": float(v[0]), "vmax": float(v[1])}
            for key, v in scale_lookup.items()
        }
        with open(args.out_scales_json, "w") as f:
            json.dump(
                {
                    "normalization": args.normalization,
                    "cmap": args.cmap,
                    "low_pct": args.low_pct,
                    "high_pct": args.high_pct,
                    "frame_step": args.frame_step,
                    "pixel_step": args.pixel_step,
                    "scales": serializable,
                },
                f,
                indent=2,
            )

    print(f"Wrote max-intensity montage to {args.out_max}")
    print(f"Wrote min-intensity montage to {args.out_min}")
    if args.out_max_with_rois:
        print(f"Wrote max-intensity montage with ROI boxes to {args.out_max_with_rois}")
    print(f"Used normalization mode {args.normalization} with cmap={args.cmap}")
    print(scale_lookup)


if __name__ == "__main__":
    main()
