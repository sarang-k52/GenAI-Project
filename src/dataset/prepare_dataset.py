"""Prepare paired (damaged, clean) patches from DIV2K.

Usage (from the project root):
    python -m dataset.prepare_dataset --div2k_dir /content/DIV2K --out dataset

Expected input: a folder containing DIV2K_train_HR/ (800 imgs) and DIV2K_valid_HR/ (100 imgs).
  * The public DIV2K test-set ground truth is NOT released, so the 100 official validation
    images are used as our held-out TEST set, and 100 of the 800 training images are held out
    as our VALIDATION set  ->  700 train / 100 validation / 100 test (no image overlaps).
  * If only a flat folder of images is found, it is shuffled (seeded) and split 800/100/100.

Splitting happens on FULL images BEFORE any patch extraction (no data leakage).

Output layout:
    dataset/original/{train,validation,test}/        symlinks (or copies) of the full-res images
    dataset/processed/<split>/clean/<stem>_pNN_clean.png
    dataset/processed/<split>/damaged/<stem>_pNN_damaged.png
    dataset/splits.json
Validation/test damage is generated with fixed seeds (reproducible). Training damage saved here is
one fixed sample; the training loop re-degrades the clean patches on the fly for more variety.
"""
import argparse
import glob
import json
import os
import shutil

import cv2
import numpy as np
from tqdm import tqdm

from dataset.degradation import degrade_image

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
SPLIT_IDS = {"train": 0, "validation": 1, "test": 2}


def list_images(folder):
    files = []
    for e in EXTS:
        files += glob.glob(os.path.join(folder, "**", e), recursive=True)
    return sorted(files)


def make_splits(div2k_dir, n_val, seed):
    train_hr = list_images(os.path.join(div2k_dir, "DIV2K_train_HR"))
    valid_hr = list_images(os.path.join(div2k_dir, "DIV2K_valid_HR"))
    rng = np.random.default_rng(seed)
    if train_hr and valid_hr:
        idx = rng.permutation(len(train_hr))
        val = [train_hr[i] for i in idx[:n_val]]
        train = [train_hr[i] for i in idx[n_val:]]
        return {"train": sorted(train), "validation": sorted(val), "test": valid_hr}
    files = list_images(div2k_dir)
    if len(files) < 20:
        raise SystemExit(f"Found only {len(files)} images under {div2k_dir}. "
                         "Expected DIV2K_train_HR/ and DIV2K_valid_HR/ (or a flat folder of images).")
    files = [files[i] for i in rng.permutation(len(files))]
    n_test = min(n_val, len(files) // 10)
    n_val = min(n_val, len(files) // 10)
    return {"test": sorted(files[:n_test]), "validation": sorted(files[n_test:n_test + n_val]),
            "train": sorted(files[n_test + n_val:])}


def extract_patches(img, n_patches, size, rng, scale_range=(0.25, 0.5), n_scales=4):
    """Random crops from several down-scaled copies (more scene content per 128px patch)."""
    patches = []
    per_scale = int(np.ceil(n_patches / n_scales))
    for _ in range(n_scales):
        s = rng.uniform(*scale_range)
        h, w = img.shape[:2]
        nh, nw = max(size, int(h * s)), max(size, int(w * s))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        for _ in range(per_scale):
            y0 = int(rng.integers(0, nh - size + 1))
            x0 = int(rng.integers(0, nw - size + 1))
            patches.append(small[y0:y0 + size, x0:x0 + size].copy())
    return patches[:n_patches]


def link_or_copy(src, dst, copy):
    if os.path.lexists(dst):
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:
            shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--div2k_dir", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--train_patches", type=int, default=16, help="patches per training image")
    ap.add_argument("--eval_patches", type=int, default=2, help="patches per validation/test image")
    ap.add_argument("--n_val", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--copy_originals", action="store_true", help="copy instead of symlink")
    args = ap.parse_args()

    splits = make_splits(args.div2k_dir, args.n_val, args.seed)
    print({k: len(v) for k, v in splits.items()})
    assert not (set(map(os.path.basename, splits["train"])) & set(map(os.path.basename, splits["test"]))), \
        "train/test overlap!"

    with open(os.path.join(args.out, "splits.json"), "w") as f:
        json.dump({k: [os.path.basename(p) for p in v] for k, v in splits.items()}, f, indent=1)

    for split, files in splits.items():
        sid = SPLIT_IDS[split]
        orig_dir = os.path.join(args.out, "original", split)
        clean_dir = os.path.join(args.out, "processed", split, "clean")
        dmg_dir = os.path.join(args.out, "processed", split, "damaged")
        for d in (orig_dir, clean_dir, dmg_dir):
            os.makedirs(d, exist_ok=True)
        n_patches = args.train_patches if split == "train" else args.eval_patches
        for i, path in enumerate(tqdm(files, desc=split)):
            link_or_copy(path, os.path.join(orig_dir, os.path.basename(path)), args.copy_originals)
            img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            stem = os.path.splitext(os.path.basename(path))[0]
            patches = extract_patches(img, n_patches, args.img_size,
                                      np.random.default_rng(np.random.SeedSequence([args.seed, sid, i, 0])))
            for j, p in enumerate(patches):
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, sid, i, j + 1]))
                dmg = degrade_image(p, rng)
                name = f"{stem}_p{j:02d}"
                cv2.imwrite(os.path.join(clean_dir, f"{name}_clean.png"), cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(dmg_dir, f"{name}_damaged.png"), cv2.cvtColor(dmg, cv2.COLOR_RGB2BGR))
    print("Done. Patches written to", os.path.join(args.out, "processed"))


if __name__ == "__main__":
    main()
