"""Report figures.  Run after training + benchmarking:

    python -m evaluation.visualization --results results

Creates in results/graphs/:
    training_loss.png, validation_loss.png, steps_vs_latency.png, steps_vs_psnr.png,
    steps_vs_ssim.png, steps_vs_lpips.png, speed_quality_tradeoff.png, architecture_diagram.png
and in results/images/:
    comparison_<name>.png  (clean | damaged | DDPM | DDIM ...) for the first few test patches
    comparison_grid.png    (all of the above stacked)
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


# ---------------------------------------------------------------- training curves
def plot_training_curves(log_csv, out_dir):
    df = pd.read_csv(log_csv)
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["epoch"], df["train_loss"], marker="o", ms=3)
    ax.set(xlabel="Epoch", ylabel="Training loss (MSE on noise)", title="Training loss vs epochs")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/training_loss.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["epoch"], df["val_loss"], marker="o", ms=3, label="model")
    ax.plot(df["epoch"], df["val_loss_ema"], marker="s", ms=3, label="EMA weights (deployed)")
    ax.set(xlabel="Epoch", ylabel="Validation loss (MSE on noise)", title="Validation loss vs epochs")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/validation_loss.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- steps vs metric
def plot_metrics_vs_steps(metrics_csv, out_dir):
    df = pd.read_csv(metrics_csv)
    os.makedirs(out_dir, exist_ok=True)
    ref = df[df["sampling_steps"] == 0]
    df = df[df["sampling_steps"] > 0].sort_values("sampling_steps")
    ddim, ddpm = df[df["method"] == "DDIM"], df[df["method"] == "DDPM"]

    def col(metric, stat):   # benchmark.py writes latency as latency_mean_s / latency_std_s
        return f"latency_{stat}_s" if metric == "latency" else f"{metric}_{stat}"

    def one(metric, ylabel, fname, title, ref_line=True, log_y=False):
        fig, ax = plt.subplots(figsize=(6, 4))
        eta_txt = f"{ddim['eta'].iloc[0]:g}" if len(ddim) and "eta" in ddim and ddim["eta"].notna().any() else "0"
        for sub, label, style in ((ddim, f"DDIM (η={eta_txt})", "o-"), (ddpm, "DDPM baseline", "s")):
            if len(sub):
                ax.errorbar(sub["sampling_steps"], sub[col(metric, "mean")], yerr=sub[col(metric, "std")],
                            fmt=style, capsize=3, label=label, ms=7)
        if ref_line and len(ref) and metric != "latency":
            ax.axhline(ref[col(metric, "mean")].iloc[0], color="gray", ls="--", label="damaged input")
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ticks = sorted(df["sampling_steps"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(t)) for t in ticks])
        ax.set(xlabel="Sampling steps (network evaluations)", ylabel=ylabel, title=title)
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{out_dir}/{fname}", dpi=150)
        plt.close(fig)

    one("latency", "Latency per photograph (s)", "steps_vs_latency.png", "Sampling steps vs inference latency",
        ref_line=False, log_y=True)
    one("psnr", "PSNR (dB) ↑", "steps_vs_psnr.png", "Sampling steps vs PSNR")
    one("ssim", "SSIM ↑", "steps_vs_ssim.png", "Sampling steps vs SSIM")
    one("lpips", "LPIPS ↓", "steps_vs_lpips.png", "Sampling steps vs LPIPS")

    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in df.iterrows():
        ax.scatter(r["latency_mean_s"], r["psnr_mean"], s=70, marker="s" if r["method"] == "DDPM" else "o")
        ax.annotate(f'{r["method"]}-{int(r["sampling_steps"])}', (r["latency_mean_s"], r["psnr_mean"]),
                    textcoords="offset points", xytext=(6, 4))
    ax.set_xscale("log")
    ax.set(xlabel="Latency per photograph (s, log)", ylabel="PSNR (dB) ↑", title="Speed–quality trade-off")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/speed_quality_tradeoff.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- image comparisons
def _load(path):
    return np.array(Image.open(path).convert("RGB")) if os.path.exists(path) else None


def make_comparison_figures(results_dir, n_images=6, ddim_for_pair=50):
    img_dir = os.path.join(results_dir, "images")
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{img_dir}/clean/*.png"))[:n_images]
    tags = [("clean", "Clean (ground truth)"), ("damaged", "Damaged input")]
    for t in sorted(glob.glob(f"{img_dir}/ddpm_*")) + sorted(glob.glob(f"{img_dir}/ddim_*"),
                                                              key=lambda p: -int(os.path.basename(p).split("_")[1])):
        parts = os.path.basename(t).split("_")
        extra = f", η={parts[2][3:]}" if len(parts) > 2 else ""
        tags.append((os.path.basename(t), f"{parts[0].upper()} ({parts[1]} steps{extra})"))
    # per-image figure: clean | damaged | DDPM | DDIM-50   (assignment 4.9)
    pair = [t for t in tags if t[0] in ("clean", "damaged") or t[0].startswith("ddpm_")
            or t[0] == f"ddim_{ddim_for_pair}" or t[0].startswith(f"ddim_{ddim_for_pair}_eta")]
    for name in names:
        _row_figure(img_dir, name, pair, f"{img_dir}/comparison_{name}.png")
    rows = [(name, tags) for name in names]
    fig, axes = plt.subplots(len(rows), len(tags), figsize=(2.2 * len(tags), 2.2 * len(rows)), squeeze=False)
    for r, (name, _) in enumerate(rows):
        for c, (tag, title) in enumerate(tags):
            a = _load(f"{img_dir}/{tag}/{name}.png")
            ax = axes[r][c]
            ax.axis("off")
            if a is not None:
                ax.imshow(a)
            if r == 0:
                ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{img_dir}/comparison_grid.png", dpi=150)
    plt.close(fig)


def _row_figure(img_dir, name, tags, path):
    fig, axes = plt.subplots(1, len(tags), figsize=(2.6 * len(tags), 3), squeeze=False)
    for ax, (tag, title) in zip(axes[0], tags):
        ax.axis("off")
        a = _load(f"{img_dir}/{tag}/{name}.png")
        if a is not None:
            ax.imshow(a)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- architecture diagram (Phase 2)
def draw_architecture_diagram(out_path):
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2, text=None):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#333"))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, text, ha="center", fontsize=8)

    box(0.2, 3.5, 1.9, 0.9, "Damaged photo y\n(3 ch)", "#f9d5d3")
    box(0.2, 1.4, 1.9, 0.9, "Noisy target x_t\n(3 ch)", "#d6e4f5")
    box(2.9, 2.4, 1.5, 0.9, "Concatenate\n6 channels", "#eeeeee")
    box(5.0, 1.0, 4.4, 3.2, "", "#fff4d6")
    ax.text(7.2, 3.95, "Conditional U-Net  ε_θ([x_t, y], t)", ha="center", fontsize=10, weight="bold")
    box(5.2, 2.9, 1.2, 0.7, "Encoder\n(Res+Attn↓)", "#ffe3a3")
    box(6.6, 1.2, 1.2, 0.7, "Bottleneck", "#ffd27a")
    box(8.0, 2.9, 1.2, 0.7, "Decoder\n(Res+Attn↑)", "#ffe3a3")
    arrow(5.8, 2.9, 6.9, 1.9)
    arrow(7.5, 1.9, 8.6, 2.9)
    arrow(6.4, 3.25, 8.0, 3.25, "skip connections")
    box(5.2, 1.2, 1.2, 0.7, "Timestep\nembedding t", "#e5d6f5")
    arrow(6.4, 1.55, 6.6, 1.55)
    box(10.1, 2.4, 1.2, 0.9, "ε̂\n(3 ch)", "#d5f0d5")
    box(11.5, 3.3, 1.4, 0.9, "DDPM sampler\n1000 steps\n(baseline)", "#e8e8e8")
    box(11.5, 1.5, 1.4, 0.9, "DDIM sampler\n50/100/200\n(improved)", "#c9f0c9")
    arrow(2.1, 3.9, 2.9, 3.0)
    arrow(2.1, 1.85, 2.9, 2.7)
    arrow(4.4, 2.85, 5.0, 2.85)
    arrow(9.4, 2.85, 10.1, 2.85)
    arrow(11.3, 3.0, 11.5, 3.6)
    arrow(11.3, 2.7, 11.5, 2.0)
    ax.text(12.2, 0.9, "→ restored photograph\n(same weights, different sampler)", ha="center", fontsize=8)
    ax.text(0.2, 0.3, "Training: x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε,   loss = ‖ε − ε_θ([x_t, y], t)‖²      "
            "DDIM step: x_s = √ᾱ_s x̂_0 + √(1-ᾱ_s) ε̂", fontsize=9)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--n_images", type=int, default=6)
    args = ap.parse_args()
    g = os.path.join(args.results, "graphs")
    os.makedirs(g, exist_ok=True)
    draw_architecture_diagram(f"{g}/architecture_diagram.png")
    log = os.path.join(args.results, "training_log.csv")
    if os.path.exists(log):
        plot_training_curves(log, g)
    mcsv = os.path.join(args.results, "metrics.csv")
    if os.path.exists(mcsv):
        plot_metrics_vs_steps(mcsv, g)
        make_comparison_figures(args.results, args.n_images)
    print("Figures written to", g)


if __name__ == "__main__":
    main()
