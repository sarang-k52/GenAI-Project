"""Restore a folder of REAL old photographs (no ground truth -> no PSNR/SSIM/LPIPS, only visual + latency).

Real photographs are evaluated separately from the synthetic benchmark (assignment 4.11).

    python -m evaluation.restore_folder --input_dir my_old_photos --output_dir results/real_photos \
        --checkpoint checkpoints/best_model.pth --methods ddim ddpm --steps 50
Outputs side-by-side images  [input | DDIM-<steps> | DDPM-1000]  and results/real_photos/latency.csv
"""
import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image

from app.inference import Restorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", default="results/real_photos")
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    ap.add_argument("--methods", nargs="+", default=["ddim"], choices=["ddim", "ddpm"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--max_side", type=int, default=256)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    restorer = Restorer(args.checkpoint, amp=args.amp)
    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(sum((glob.glob(os.path.join(args.input_dir, e)) for e in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif")), []))
    rows = []
    for path in files:
        img = Image.open(path)
        panels, stem = None, os.path.splitext(os.path.basename(path))[0]
        for m in args.methods:
            before, after, info = restorer.restore(img, method=m, steps=args.steps, max_side=args.max_side)
            panels = panels or [np.array(before)]
            panels.append(np.array(after))
            rows.append(dict(image=os.path.basename(path), method=m.upper(), steps=info["steps"],
                             latency_s=round(info["sampling_seconds"], 3), tiles=info["tiles"],
                             size=f"{info['processed_size'][0]}x{info['processed_size'][1]}"))
            print(rows[-1])
        Image.fromarray(np.concatenate(panels, axis=1)).save(os.path.join(args.output_dir, f"{stem}_comparison.png"))
    if rows:
        with open(os.path.join(args.output_dir, "latency.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
