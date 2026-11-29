"""Inference wrapper: restore photographs of ANY size with a model trained on 128x128 patches.

The photograph is (optionally) down-scaled so its longest side <= max_side, split into
overlapping tiles of the training size, every tile is restored in a batch with the chosen
sampler, and tiles are blended back with a smooth window to hide seams.

Limitations (be honest about them in the report/demo):
  * tiles are restored independently, so very large damaged regions may differ in colour tone across seams
  * the network sees only 128x128 context; fine detail it hallucinates is plausible, not historically accurate
"""
import time

import numpy as np
import torch
from PIL import Image

from sampling.ddim import ddim_sample
from sampling.ddpm import ddpm_sample
from utils import get_device, load_checkpoint, make_generator, pil_to_tensor, sync, tensor_to_pil, tensor_to_uint8


def _positions(n, tile, stride):
    if n <= tile:
        return [0]
    pos = list(range(0, n - tile + 1, stride))
    if pos[-1] != n - tile:
        pos.append(n - tile)
    return pos


def _window(tile, overlap):
    ramp = np.minimum(1.0, (np.minimum(np.arange(tile), np.arange(tile)[::-1]) + 1) / max(overlap, 1))
    return np.outer(ramp, ramp).astype(np.float32)


class Restorer:
    def __init__(self, checkpoint, device="auto", amp=False):
        self.device = get_device(device)
        self.amp = amp and self.device.type == "cuda"
        self.model, self.diffusion, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.tile = int(self.ckpt["unet_cfg"].get("img_size", 128))
        self.T = self.diffusion.timesteps

    def _sample(self, y, method, steps, generator, progress_callback=None, eta=0.0):
        if method == "ddpm":
            return ddpm_sample(self.model, self.diffusion, y, generator=generator, amp=self.amp,
                               progress_callback=progress_callback)
        return ddim_sample(self.model, self.diffusion, y, steps=steps, eta=eta, generator=generator, amp=self.amp,
                           progress_callback=progress_callback)

    @torch.no_grad()
    def restore(self, image: Image.Image, method="ddim", steps=50, max_side=256, overlap=32,
                tile_batch=4, seed=0, progress=None, eta=0.0):
        """Returns (input_image_at_processing_size, restored_image, info_dict)."""
        image = image.convert("RGB")
        w, h = image.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        arr = np.array(image)
        H, W = arr.shape[:2]
        tile = self.tile
        pad_h, pad_w = max(0, tile - H), max(0, tile - W)
        if pad_h or pad_w:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect" if min(H, W) > max(pad_h, pad_w) else "edge")
        Hp, Wp = arr.shape[:2]
        stride = tile - overlap
        coords = [(y, x) for y in _positions(Hp, tile, stride) for x in _positions(Wp, tile, stride)]
        win = _window(tile, overlap)
        acc = np.zeros((Hp, Wp, 3), np.float32)
        wsum = np.zeros((Hp, Wp, 1), np.float32)

        n_batches = int(np.ceil(len(coords) / tile_batch))
        steps_each = self.T if method == "ddpm" else steps
        total_evals = n_batches * steps_each
        done = [0]

        def cb(i, total):
            if progress is not None:
                progress((done[0] + i) / total_evals, desc=f"Restoring ({method.upper()}, {steps_each} steps)")

        sync(self.device)
        t0 = time.perf_counter()
        for bi in range(n_batches):
            chunk = coords[bi * tile_batch:(bi + 1) * tile_batch]
            y = torch.stack([pil_to_tensor(Image.fromarray(arr[yy:yy + tile, xx:xx + tile])) for yy, xx in chunk]).to(self.device)
            g = make_generator(seed + bi, self.device)
            out = tensor_to_uint8(self._sample(y, method, steps, g, cb, eta)).astype(np.float32)
            done[0] += steps_each
            for (yy, xx), o in zip(chunk, out):
                acc[yy:yy + tile, xx:xx + tile] += o * win[..., None]
                wsum[yy:yy + tile, xx:xx + tile] += win[..., None]
        sync(self.device)
        sampling_s = time.perf_counter() - t0

        restored = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).round().astype(np.uint8)[:H, :W]
        info = dict(method="DDPM (baseline)" if method == "ddpm" else "DDIM (improved)",
                    steps=steps_each, eta=eta, sampling_seconds=sampling_s, tiles=len(coords),
                    processed_size=(W, H), device=str(self.device), amp=self.amp)
        return Image.fromarray(arr[:H, :W]), Image.fromarray(restored), info
