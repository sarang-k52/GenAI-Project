"""Train the conditional noise-prediction U-Net (the single model used by BOTH samplers).

    python -m training.train --data_root dataset --epochs 40 --batch_size 8 --amp

Writes:
    checkpoints/best_model.pth   EMA weights at the best validation loss (used by benchmark + app)
    checkpoints/last.pth         full state (model, EMA, optimizer, epoch) for --resume
    results/training_log.csv     epoch, train_loss, val_loss, val_loss_ema, lr, seconds
    results/images/training_progress/epoch_XXX.png   quick DDIM-50 restorations of validation patches
"""
import argparse
import copy
import csv
import os
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.paired_dataset import RestorationDataset
from models.diffusion import GaussianDiffusion
from models.unet import ConditionalUNet, count_parameters
from sampling.ddim import ddim_sample
from training.validate import validation_loss
from utils import DEFAULT_DIFFUSION_CFG, DEFAULT_UNET_CFG, get_device, seed_everything, tensor_to_uint8


class EMA:
    """Exponential moving average of weights; sampling quality is usually much better with it."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))   # warm-up
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)


def save_progress_grid(ema_model, diffusion, val_ds, device, path, n=4, steps=50):
    import numpy as np
    from PIL import Image
    items = [val_ds[i * max(1, len(val_ds) // n)] for i in range(n)]
    clean = torch.stack([it["clean"] for it in items]).to(device)
    dmg = torch.stack([it["damaged"] for it in items]).to(device)
    out = ddim_sample(ema_model, diffusion, dmg, steps=steps)
    rows = [np.concatenate(list(tensor_to_uint8(b)), axis=1) for b in (dmg, out, clean)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)   # rows: damaged / restored / clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--save_dir", default="checkpoints")
    ap.add_argument("--log_dir", default="results")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=DEFAULT_UNET_CFG["base_channels"])
    ap.add_argument("--channel_mults", type=int, nargs="+", default=list(DEFAULT_UNET_CFG["channel_mults"]))
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--schedule", default="linear", choices=["linear", "cosine"])
    ap.add_argument("--beta_start", type=float, default=None, help="default 1e-4 * 1000/timesteps")
    ap.add_argument("--beta_end", type=float, default=None, help="default 0.02 * 1000/timesteps (capped at 0.5)")
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="mixed precision (fp16) on CUDA")
    ap.add_argument("--sample_every", type=int, default=5, help="save progress images every N epochs (0=off)")
    ap.add_argument("--max_train_batches", type=int, default=None, help="debug: cap batches per epoch")
    ap.add_argument("--max_val_items", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device()
    use_amp = args.amp and device.type == "cuda"
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    train_ds = RestorationDataset(args.data_root, "train")            # online damage
    val_ds = RestorationDataset(args.data_root, "validation", max_items=args.max_val_items)   # fixed damage
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              drop_last=True, pin_memory=device.type == "cuda",
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    unet_cfg = {**DEFAULT_UNET_CFG, "base_channels": args.base_channels, "channel_mults": tuple(args.channel_mults),
                "img_size": args.img_size}
    scale = 1000.0 / args.timesteps      # keep abar_T ~ 0 when using fewer than 1000 steps (no-op for T=1000)
    diff_cfg = {**DEFAULT_DIFFUSION_CFG, "timesteps": args.timesteps, "schedule": args.schedule,
                "beta_start": args.beta_start or 1e-4 * scale, "beta_end": args.beta_end or min(0.02 * scale, 0.5)}
    model = ConditionalUNet(**unet_cfg).to(device)
    diffusion = GaussianDiffusion(**diff_cfg).to(device)
    ema = EMA(model, args.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_val, global_step = 0, float("inf"), 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_raw"])
        ema.model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best_val, global_step = ck["epoch"] + 1, ck["best_val"], ck["global_step"]
        ema.steps = global_step
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    print(f"device={device} amp={use_amp} params={count_parameters(model) / 1e6:.1f}M "
          f"train_patches={len(train_ds)} val_patches={len(val_ds)} iters/epoch={len(train_loader)}")

    log_path = os.path.join(args.log_dir, "training_log.csv")
    if start_epoch == 0 or not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_loss_ema", "lr", "seconds"])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, running, count = time.time(), 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{args.epochs}", leave=False)
        for b, batch in enumerate(pbar):
            if args.max_train_batches and b >= args.max_train_batches:
                break
            x0, y = batch["clean"].to(device, non_blocking=True), batch["damaged"].to(device, non_blocking=True)
            lr = args.lr * min(1.0, (global_step + 1) / max(args.warmup_steps, 1))
            for g in opt.param_groups:
                g["lr"] = lr
            loss = diffusion.training_loss(model, x0, y, amp=use_amp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            global_step += 1
            running += loss.item() * x0.shape[0]
            count += x0.shape[0]
            if b % 20 == 0:
                pbar.set_postfix(loss=f"{running / count:.4f}")

        train_loss = running / max(count, 1)
        val_loss = validation_loss(model, diffusion, val_loader, device, amp=use_amp)
        val_loss_ema = validation_loss(ema.model, diffusion, val_loader, device, amp=use_amp)
        secs = time.time() - t0
        print(f"epoch {epoch + 1:3d} | train {train_loss:.5f} | val {val_loss:.5f} | val(EMA) {val_loss_ema:.5f} | {secs:.0f}s")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_loss_ema:.6f}",
                                    f"{lr:.2e}", f"{secs:.1f}"])

        payload = dict(unet_cfg=unet_cfg, diffusion_cfg=diff_cfg, epoch=epoch, val_loss=val_loss_ema,
                       args=vars(args))
        if val_loss_ema < best_val:
            best_val = val_loss_ema
            torch.save({**payload, "model": ema.model.state_dict()}, os.path.join(args.save_dir, "best_model.pth"))
        torch.save({**payload, "model": ema.model.state_dict(), "model_raw": model.state_dict(),
                    "optimizer": opt.state_dict(), "best_val": best_val, "global_step": global_step},
                   os.path.join(args.save_dir, "last.pth"))
        if args.sample_every and ((epoch + 1) % args.sample_every == 0 or epoch + 1 == args.epochs):
            save_progress_grid(ema.model, diffusion, val_ds, device,
                               os.path.join(args.log_dir, "images", "training_progress", f"epoch_{epoch + 1:03d}.png"))

    print(f"Done. Best EMA validation loss {best_val:.5f}. Best weights: {args.save_dir}/best_model.pth")


if __name__ == "__main__":
    main()
