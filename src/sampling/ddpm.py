"""Baseline conditional DDPM ancestral sampler (T = 1000 network evaluations)."""
import torch

from models.diffusion import predict_noise


@torch.no_grad()
def ddpm_sample(model, diffusion, y, generator=None, clip_denoised=True, amp=False,
                variance="small", progress_callback=None, noise=None):
    """Restore a batch of damaged photographs.

    y        : damaged photographs, (B,3,H,W) in [-1, 1]
    variance : 'small' -> beta_tilde (posterior variance), 'large' -> beta_t
    Returns  : restored images (B,3,H,W) in [-1, 1]
    """
    device = y.device
    B = y.shape[0]
    T = diffusion.timesteps
    x = noise.clone() if noise is not None else torch.randn(y.shape, device=device, generator=generator)

    for i, t_int in enumerate(reversed(range(T))):
        t = torch.full((B,), t_int, device=device, dtype=torch.long)
        eps = predict_noise(model, x, y, t, amp=amp)
        x0 = diffusion.predict_x0(x, t, eps)
        if clip_denoised:
            x0 = x0.clamp(-1, 1)
        mean = diffusion.q_posterior_mean(x0, x, t)
        if t_int > 0:
            var = diffusion.posterior_variance[t_int] if variance == "small" else diffusion.betas[t_int]
            z = torch.randn(x.shape, device=device, generator=generator)
            x = mean + var.sqrt() * z
        else:
            x = mean
        if progress_callback is not None:
            progress_callback(i + 1, T)
    return x.clamp(-1, 1)
