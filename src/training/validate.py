"""Deterministic validation loss for the conditional noise-prediction network.

The timesteps and noise are drawn from a seeded generator, so the value is comparable across
epochs (otherwise it would fluctuate just from the random t / epsilon draws).

CLI:  python -m training.validate --checkpoint checkpoints/best_model.pth --data_root dataset
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.diffusion import predict_noise
from utils import get_device, load_checkpoint, make_generator


@torch.no_grad()
def validation_loss(model, diffusion, loader, device, seed=123, amp=False, max_batches=None):
    was_training = model.training
    model.eval()
    g = make_generator(seed, device)
    total, n = 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x0 = batch["clean"].to(device)
        y = batch["damaged"].to(device)
        t = torch.randint(0, diffusion.timesteps, (x0.shape[0],), device=device, generator=g)
        noise = torch.randn(x0.shape, device=device, generator=g)
        eps_hat = predict_noise(model, diffusion.q_sample(x0, t, noise), y, t, amp=amp)
        total += F.mse_loss(eps_hat, noise, reduction="sum").item()
        n += noise.numel()
    model.train(was_training)
    return total / max(n, 1)


if __name__ == "__main__":
    from dataset.paired_dataset import RestorationDataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    dev = get_device()
    model, diffusion, ckpt = load_checkpoint(args.checkpoint, dev)
    loader = DataLoader(RestorationDataset(args.data_root, args.split), batch_size=args.batch_size)
    print(f"{args.split} loss: {validation_loss(model, diffusion, loader, dev):.5f}")
