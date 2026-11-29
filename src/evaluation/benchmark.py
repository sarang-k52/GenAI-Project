"""Benchmark baseline DDPM (1000 steps) against DDIM (50 / 100 / 200 steps).

Fairness controls (see assignment section 4.11):
  * identical trained weights (one checkpoint, EMA weights)
  * identical test patches (same N, same order) and identical resolution / hardware
  * identical starting noise x_T per batch for every method (seeded generator)
  * quality metrics: PSNR / SSIM / LPIPS vs. the clean reference, reported as mean +- std
  * latency: batch size 1, GPU warm-up, torch.cuda.synchronize() around each timed restoration,
    sampler time only (image loading / resizing excluded)

    python -m evaluation.benchmark --checkpoint checkpoints/best_model.pth --data_root dataset \
        --num_images 50 --ddim_steps 50 100 200

Outputs: results/metrics.csv (summary), results/per_image_metrics.csv, results/benchmark_meta.json,
         results/images/<method>_<steps>/<name>.png (+ clean/ and damaged/ copies)
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset.paired_dataset import RestorationDataset
from evaluation.metrics import MetricSuite
from models.diffusion import predict_noise
from sampling.ddim import ddim_sample
from sampling.ddpm import ddpm_sample
from utils import get_device, load_checkpoint, make_generator, sync, tensor_to_uint8


def get_sampler(method, steps, amp, eta=0.0):
    if method == "ddpm":
        return lambda m, d, y, g: ddpm_sample(m, d, y, generator=g, amp=amp)
    return lambda m, d, y, g: ddim_sample(m, d, y, steps=steps, eta=eta, generator=g, amp=amp)


def save_u8(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def measure_latency(sampler, model, diffusion, dmg_images, device, warmup_passes, seed, amp):
    """Seconds to restore ONE photograph (batch size 1), after warm-up, with GPU sync."""
    y0 = dmg_images[0:1]
    t0 = torch.zeros(1, dtype=torch.long, device=device)
    for _ in range(warmup_passes):                      # warm up cuDNN / kernels / allocator
        predict_noise(model, torch.randn_like(y0), y0, t0, amp=amp)
    sync(device)
    times = []
    for i in range(dmg_images.shape[0]):
        y = dmg_images[i:i + 1]
        g = make_generator(seed + 10_000 + i, device)
        sync(device)
        start = time.perf_counter()
        sampler(model, diffusion, y, g)
        sync(device)
        times.append(time.perf_counter() - start)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    ap.add_argument("--data_root", default="dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--num_images", type=int, default=50, help="test patches used for quality metrics")
    ap.add_argument("--batch_size", type=int, default=10, help="batch size for QUALITY evaluation only")
    ap.add_argument("--ddim_steps", type=int, nargs="+", default=[200, 100, 50])
    ap.add_argument("--eta", type=float, default=0.0,
                    help="DDIM stochasticity: 0 = deterministic (assignment default); try 0.5-1.0 if eta=0 output is poor")
    ap.add_argument("--skip_ddpm", action="store_true", help="skip the slow 1000-step baseline")
    ap.add_argument("--latency_images", type=int, default=10, help="images timed at batch size 1")
    ap.add_argument("--warmup", type=int, default=10, help="warm-up forward passes before timing")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast for ALL methods (CUDA only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = get_device()
    amp = args.amp and device.type == "cuda"
    model, diffusion, ckpt = load_checkpoint(args.checkpoint, device)
    ds = RestorationDataset(args.data_root, args.split, fixed=True)
    n = min(args.num_images, len(ds))
    ds = Subset(ds, list(range(n)))                       # same first-N patches for every method
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    suite = MetricSuite(device)

    methods = ([] if args.skip_ddpm else [("ddpm", diffusion.timesteps)]) + [("ddim", s) for s in args.ddim_steps]
    per_image, summary = [], []
    batches = [b for b in loader]                         # small: keep in memory, reuse for every method
    names = [nm for b in batches for nm in b["name"]]
    dmg_all = torch.cat([b["damaged"] for b in batches]).to(device)

    # reference row: the damaged input itself (no restoration)
    base = {"psnr": [], "ssim": [], "lpips": []}
    for b in batches:
        r = suite.evaluate(b["damaged"].to(device), b["clean"].to(device))
        for k in base:
            base[k] += r[k]
    for b in batches:
        for nm, c, d in zip(b["name"], tensor_to_uint8(b["clean"]), tensor_to_uint8(b["damaged"])):
            save_u8(c, f"{args.out_dir}/images/clean/{nm}.png")
            save_u8(d, f"{args.out_dir}/images/damaged/{nm}.png")
    summary.append(dict(method="Damaged input (no restoration)", sampling_steps=0, model_evals=0, eta=float("nan"),
                        **{f"{k}_mean": np.mean(v) for k, v in base.items()},
                        **{f"{k}_std": np.std(v) for k, v in base.items()},
                        latency_mean_s=float("nan"), latency_std_s=float("nan")))

    for method, steps in methods:
        eta = args.eta if method == "ddim" else float("nan")
        tag = f"{method}_{steps}" + (f"_eta{args.eta:g}" if method == "ddim" and args.eta != 0 else "")
        sampler = get_sampler(method, steps, amp, args.eta)
        res = {"psnr": [], "ssim": [], "lpips": []}
        for bi, b in enumerate(tqdm(batches, desc=f"quality {tag}")):
            y, x0 = b["damaged"].to(device), b["clean"].to(device)
            g = make_generator(args.seed + bi, device)    # same x_T for every method
            out = sampler(model, diffusion, y, g)
            r = suite.evaluate(out, x0)
            for k in res:
                res[k] += r[k]
            for nm, o in zip(b["name"], tensor_to_uint8(out)):
                save_u8(o, f"{args.out_dir}/images/{tag}/{nm}.png")
        for nm, p, s, l in zip(names, res["psnr"], res["ssim"], res["lpips"]):
            per_image.append(dict(method=method.upper(), sampling_steps=steps, eta=eta, image=nm, psnr=p, ssim=s, lpips=l))
        lat = measure_latency(sampler, model, diffusion, dmg_all[:args.latency_images], device,
                              args.warmup, args.seed, amp)
        summary.append(dict(method=method.upper(), sampling_steps=steps, model_evals=steps, eta=eta,
                            **{f"{k}_mean": np.mean(v) for k, v in res.items()},
                            **{f"{k}_std": np.std(v) for k, v in res.items()},
                            latency_mean_s=np.mean(lat), latency_std_s=np.std(lat)))
        print(f"{tag}: PSNR {np.mean(res['psnr']):.2f}  SSIM {np.mean(res['ssim']):.4f}  "
              f"LPIPS {np.mean(res['lpips']):.4f}  latency {np.mean(lat):.3f}s")

    ddpm_row = next((r for r in summary if r["method"] == "DDPM"), None)
    for r in summary:
        if ddpm_row and r["sampling_steps"] > 0:
            r["step_reduction_pct"] = 100.0 * (ddpm_row["model_evals"] - r["model_evals"]) / ddpm_row["model_evals"]
            r["speedup_vs_ddpm"] = ddpm_row["latency_mean_s"] / r["latency_mean_s"]
        else:
            r["step_reduction_pct"] = r["speedup_vs_ddpm"] = float("nan")

    base_psnr = summary[0]["psnr_mean"]
    for r in summary[1:]:
        if r["method"] == "DDIM" and r["psnr_mean"] < base_psnr - 3:
            print(f"WARNING: DDIM-{r['sampling_steps']} (eta={args.eta:g}) PSNR {r['psnr_mean']:.1f} dB is far below the "
                  f"damaged input ({base_psnr:.1f} dB). Deterministic sampling (eta=0) is sensitive to small noise-prediction "
                  "errors at the highest noise levels: train longer, or re-run with --eta 0.5 / 1.0 and report both.")
            break

    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[-1].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(f"{args.out_dir}/per_image_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)
    meta = dict(checkpoint=args.checkpoint, ckpt_epoch=int(ckpt.get("epoch", -1)) + 1,
                device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                torch=torch.__version__, amp_fp16=amp, image_size=int(ds[0]["clean"].shape[-1]),
                num_quality_images=n, quality_batch_size=args.batch_size, latency_batch_size=1,
                latency_images=min(args.latency_images, n), warmup_passes=args.warmup,
                latency_includes_preprocessing=False, split=args.split, seed=args.seed,
                same_weights_for_all_methods=True, ddim_eta=args.eta)
    with open(f"{args.out_dir}/benchmark_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {args.out_dir}/metrics.csv, per_image_metrics.csv, benchmark_meta.json")


if __name__ == "__main__":
    main()
