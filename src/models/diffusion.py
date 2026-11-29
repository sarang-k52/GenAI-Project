"""Gaussian diffusion bookkeeping: noise schedule, alphas, forward process, training loss.

Forward process : x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps
Training loss   : E || eps - eps_theta([x_t, y], t) ||^2     (y = damaged photograph)
Samplers (DDPM / DDIM) live in sampling/ and share these buffers, so both use the SAME schedule.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


def cosine_beta_schedule(T, s=0.008):
    steps = np.arange(T + 1, dtype=np.float64)
    f = np.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    return np.clip(1 - abar[1:] / abar[:-1], 0, 0.999)


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.timesteps = timesteps
        betas = (linear_beta_schedule(timesteps, beta_start, beta_end) if schedule == "linear"
                 else cosine_beta_schedule(timesteps))
        alphas = 1.0 - betas
        abar = np.cumprod(alphas)
        if abar[-1] > 0.05:   # x_T must be ~pure noise, otherwise sampling from N(0, I) is a train/test mismatch
            raise ValueError(f"Noise schedule leaves too much signal at t=T (abar_T={abar[-1]:.3f}). "
                             "With fewer than 1000 timesteps, scale beta_start/beta_end up (train.py does this automatically).")
        abar_prev = np.append(1.0, abar[:-1])
        post_var = betas * (1.0 - abar_prev) / (1.0 - abar)

        def reg(name, arr):
            self.register_buffer(name, torch.tensor(arr, dtype=torch.float32), persistent=False)

        reg("betas", betas)
        reg("alphas", alphas)
        reg("alphas_cumprod", abar)
        reg("alphas_cumprod_prev", abar_prev)
        reg("sqrt_alphas_cumprod", np.sqrt(abar))
        reg("sqrt_one_minus_alphas_cumprod", np.sqrt(1.0 - abar))
        reg("sqrt_recip_alphas_cumprod", np.sqrt(1.0 / abar))
        reg("sqrt_recipm1_alphas_cumprod", np.sqrt(1.0 / abar - 1.0))
        reg("posterior_variance", post_var)
        reg("posterior_mean_coef1", betas * np.sqrt(abar_prev) / (1.0 - abar))
        reg("posterior_mean_coef2", (1.0 - abar_prev) * np.sqrt(alphas) / (1.0 - abar))
        # float64 numpy copies for samplers (avoids GPU->CPU syncs inside sampling loops)
        self.abar_np = abar
        self.betas_np = betas
        self.post_var_np = post_var

    @staticmethod
    def _extract(a, t, shape):
        return a.gather(0, t).reshape(-1, *([1] * (len(shape) - 1)))

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: sample x_t given x_0."""
        if noise is None:
            noise = torch.randn_like(x0)
        return (self._extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0
                + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise)

    def predict_x0(self, x_t, t, eps):
        """x0_hat = (x_t - sqrt(1-abar_t) eps_hat) / sqrt(abar_t)"""
        return (self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps)

    def q_posterior_mean(self, x0, x_t, t):
        return (self._extract(self.posterior_mean_coef1, t, x_t.shape) * x0
                + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t)

    def training_loss(self, model, x0, y, t=None, noise=None, amp=False):
        """Simple DDPM objective with conditioning by channel-wise concatenation."""
        B = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.timesteps, (B,), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        eps_hat = predict_noise(model, x_t, y, t, amp=amp)
        return F.mse_loss(eps_hat, noise)


def predict_noise(model, x_t, y, t, amp=False):
    """eps_hat = eps_theta([x_t, y], t); the autocast region is optional and returns fp32."""
    dev = x_t.device.type
    with torch.autocast(device_type=dev, dtype=torch.float16, enabled=bool(amp) and dev == "cuda"):
        out = model(torch.cat([x_t, y], dim=1), t)
    return out.float()
