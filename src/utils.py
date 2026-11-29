"""Shared helpers: seeding, device selection, image <-> tensor conversion, checkpoints."""
import os
import random

import numpy as np
import torch
from PIL import Image

DEFAULT_UNET_CFG = dict(
    in_channels=6,            # 3 (noisy target x_t) + 3 (damaged photo y)
    out_channels=3,           # predicted noise
    base_channels=64,
    channel_mults=(1, 2, 3, 4),
    num_res_blocks=2,
    attn_resolutions=(16,),
    dropout=0.0,
    img_size=128,
)
DEFAULT_DIFFUSION_CFG = dict(timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device):
    """Wait for queued GPU work so wall-clock timings are honest."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def make_generator(seed: int, device) -> torch.Generator:
    g = torch.Generator(device=torch.device(device).type)
    g.manual_seed(int(seed))
    return g


# ---- image conversion: PIL/uint8 <-> tensor in [-1, 1] ---------------------
def uint8_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> 3xHxW float in [-1, 1]."""
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(127.5).sub(1.0)


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """3xHxW (or BxCxHxW) float in [-1,1] -> HxWx3 (BxHxWx3) uint8."""
    t = t.detach().float().clamp(-1, 1).add(1.0).mul(127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    return t.permute(0, 2, 3, 1).numpy() if t.dim() == 4 else t.permute(1, 2, 0).numpy()


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    return uint8_to_tensor(np.array(img.convert("RGB")))


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    return Image.fromarray(tensor_to_uint8(t))


# ---- checkpoints ------------------------------------------------------------
def build_model(unet_cfg: dict):
    from models.unet import ConditionalUNet
    cfg = dict(DEFAULT_UNET_CFG)
    cfg.update(unet_cfg)
    cfg["channel_mults"] = tuple(cfg["channel_mults"])
    cfg["attn_resolutions"] = tuple(cfg["attn_resolutions"])
    return ConditionalUNet(**cfg)


def build_diffusion(diff_cfg: dict):
    from models.diffusion import GaussianDiffusion
    cfg = dict(DEFAULT_DIFFUSION_CFG)
    cfg.update(diff_cfg)
    return GaussianDiffusion(**cfg)


def load_checkpoint(path: str, device="cpu"):
    """Returns (model, diffusion, ckpt_dict). Model weights are the EMA weights."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Train a model first (python -m training.train ...) or point --checkpoint at an existing file."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["unet_cfg"])
    model.load_state_dict(ckpt["model"])
    diffusion = build_diffusion(ckpt["diffusion_cfg"])
    model.to(device).eval()
    diffusion.to(device)
    return model, diffusion, ckpt
