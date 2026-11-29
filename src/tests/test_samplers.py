"""Correctness tests for the samplers using an ORACLE noise predictor (no training needed).

If eps_theta returns the exact noise that produced x_t from a known clean image x0, a correct
DDPM / DDIM sampler must reconstruct x0 (up to float error) for ANY number of steps and eta.
Run:  python -m tests.test_samplers
"""
import numpy as np
import torch

import sampling.ddim as ddim_mod
import sampling.ddpm as ddpm_mod
from models.diffusion import GaussianDiffusion
from sampling.ddim import ddim_sample, make_ddim_timesteps
from sampling.ddpm import ddpm_sample


def install_oracle(x0):
    def oracle(model, x_t, y, t, amp=False):
        abar = torch.tensor(DIFF.abar_np, dtype=torch.float32)[t].reshape(-1, 1, 1, 1)
        return (x_t - abar.sqrt() * x0) / (1 - abar).sqrt()
    ddpm_mod.predict_noise = oracle
    ddim_mod.predict_noise = oracle


DIFF = GaussianDiffusion(1000)

if __name__ == "__main__":
    torch.manual_seed(0)
    x0 = torch.rand(3, 3, 16, 16) * 1.8 - 0.9        # strictly inside (-1, 1)
    y = torch.zeros_like(x0)
    install_oracle(x0)

    err = (ddpm_sample(None, DIFF, y) - x0).abs().max().item()
    print(f"DDPM  1000 steps          max|x - x0| = {err:.2e}")
    assert err < 1e-3
    for steps in (1000, 200, 100, 50, 10):
        for eta in (0.0, 1.0):
            err = (ddim_sample(None, DIFF, y, steps=steps, eta=eta) - x0).abs().max().item()
            print(f"DDIM {steps:4d} steps eta={eta}  max|x - x0| = {err:.2e}")
            assert err < 1e-3, (steps, eta)
    for steps in (50, 100, 200, 1000):
        ts = make_ddim_timesteps(1000, steps)
        assert len(ts) == steps and ts[0] == 0 and ts[-1] == 999 and np.all(np.diff(ts) > 0)
    # seeded generator -> reproducible sampling
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a, b = ddim_sample(None, DIFF, y, steps=20, eta=1.0, generator=g1), ddim_sample(None, DIFF, y, steps=20, eta=1.0, generator=g2)
    assert torch.equal(a, b)
    print("ALL SAMPLER TESTS PASSED")
