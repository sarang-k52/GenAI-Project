"""PyTorch dataset over the patches written by prepare_dataset.py.

fixed=True  : read the pre-generated (seeded) damaged patch   -> validation / test (reproducible)
fixed=False : read the clean patch and degrade it on the fly   -> training (new damage every epoch)
"""
import glob
import os

import cv2
import numpy as np
from torch.utils.data import Dataset

from dataset.degradation import degrade_image
from utils import uint8_to_tensor


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class RestorationDataset(Dataset):
    def __init__(self, root="dataset", split="train", fixed=None, augment=None, max_items=None):
        self.clean_dir = os.path.join(root, "processed", split, "clean")
        self.dmg_dir = os.path.join(root, "processed", split, "damaged")
        self.clean_files = sorted(glob.glob(os.path.join(self.clean_dir, "*_clean.png")))
        if not self.clean_files:
            raise FileNotFoundError(f"No patches in {self.clean_dir}. Run python -m dataset.prepare_dataset first.")
        if max_items:
            self.clean_files = self.clean_files[:max_items]
        self.fixed = (split != "train") if fixed is None else fixed
        self.augment = (split == "train") if augment is None else augment

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, idx):
        cpath = self.clean_files[idx]
        name = os.path.basename(cpath)[: -len("_clean.png")]
        clean = read_rgb(cpath)
        if self.fixed:
            damaged = read_rgb(os.path.join(self.dmg_dir, f"{name}_damaged.png"))
        else:
            if self.augment:
                if np.random.rand() < 0.5:
                    clean = clean[:, ::-1]
                if np.random.rand() < 0.5:
                    clean = clean[::-1]
                clean = np.ascontiguousarray(clean)
            damaged = degrade_image(clean)   # fresh random damage (unseeded -> varies every epoch)
        return {"clean": uint8_to_tensor(clean), "damaged": uint8_to_tensor(damaged), "name": name}
