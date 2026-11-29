"""Improved sampler: conditional DDIM with a reduced timestep schedule.

Same trained network and same 1000-step training schedule as the DDPM baseline; only the
reverse process changes. With S selected timesteps tau_1 < ... < tau_S:

    x0_hat = (x_t - sqrt(1 - abar_t) * eps_hat) / sqrt(abar_t)
    x_s    = sqrt(abar_s) * x0_hat + sqrt(1 - abar_s - sigma^2) * eps_hat + sigma * z

with sigma = eta * sqrt((1-abar_s)/(1-abar_t)) * sqrt(1 - abar_t/abar_s).
eta = 0 (default) gives the deterministic sampler:  x_s = sqrt(abar_s) x0_hat + sqrt(1-abar_s) eps_hat.
Network evaluations drop from 1000 to S (e.g. 50 -> 95% fewer evaluations).
"""
import math

import numpy as np
import torch

from models.diffusion import predict_noise


def make_ddim_timesteps(T: int, steps: int, method: str = "uniform") -> np.ndarray:
    """Ascending array of the `steps` timesteps (in [0, T-1]) the sampler will visit."""
    steps = int(min(steps, T))
    if method == "uniform":
        ts = np.linspace(0, T - 1, steps).round().astype(np.int64)
    elif method == "quadratic":
        ts = (np.linspace(0, math.sqrt(T * 0.8), steps) ** 2).astype(np.int64)
    else:
        raise ValueError(f"unknown timestep spacing: {method}")
    return np.unique(ts)


@torch.no_grad()
def ddim_sample(model, diffusion, y, steps=50, eta=0.0, generator=None, clip_denoised=True,
                amp=False, spacing="uniform", progress_callback=None, noise=None):
    """Restore a batch of damaged photographs with `steps` network evaluations."""
    device = y.device
    B = y.shape[0]
    abar = diffusion.abar_np                                    # float64, on CPU
    ts = make_ddim_timesteps(diffusion.timesteps, steps, spacing)[::-1]   # descending
    x = noise.clone() if noise is not None else torch.randn(y.shape, device=device, generator=generator)

    for i, t_int in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        a_t = float(abar[t_int])
        a_s = float(abar[t_prev]) if t_prev >= 0 else 1.0       # abar of the "clean" end = 1
        t = torch.full((B,), int(t_int), device=device, dtype=torch.long)

        eps = predict_noise(model, x, y, t, amp=amp)
        x0 = (x - math.sqrt(1.0 - a_t) * eps) / math.sqrt(a_t)
        if clip_denoised:
            x0 = x0.clamp(-1, 1)
            eps = (x - math.sqrt(a_t) * x0) / math.sqrt(1.0 - a_t)   # keep eps consistent with clipped x0

        sigma = eta * math.sqrt((1.0 - a_s) / (1.0 - a_t)) * math.sqrt(max(1.0 - a_t / a_s, 0.0))
        x = math.sqrt(a_s) * x0 + math.sqrt(max(1.0 - a_s - sigma ** 2, 0.0)) * eps
        if sigma > 0:
            x = x + sigma * torch.randn(x.shape, device=device, generator=generator)
        if progress_callback is not None:
            progress_callback(i + 1, len(ts))
    return x.clamp(-1, 1)
