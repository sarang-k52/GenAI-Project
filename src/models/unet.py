"""Conditional U-Net noise-prediction network  eps_theta([x_t, y], t).

Input  : 6 channels = concat(noisy target x_t [3], damaged photo y [3])  + timestep t
Output : 3 channels = predicted noise
Layout : input conv -> encoder (ResBlocks, attention at low res, strided-conv downsampling)
         -> bottleneck (Res, Attn, Res) -> decoder (with skip connections) -> output conv
Spatial size must be divisible by 2**(len(channel_mults)-1)  (128 -> OK for 4 levels).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps, shape (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def group_norm(channels: int) -> nn.GroupNorm:
    groups = 32
    while channels % groups:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_ch)
        self.norm2 = group_norm(out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Multi-head self-attention over spatial positions: softmax(QK^T / sqrt(d)) V."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads if ch % heads == 0 else 1
        self.norm = group_norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        q, k, v = (a.transpose(-1, -2) for a in (q, k, v))          # (B, heads, HW, d)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Stage(nn.Module):
    """A sequence of ResBlock / AttnBlock / Down / Up layers that threads the time embedding."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, temb):
        for layer in self.layers:
            x = layer(x, temb) if isinstance(layer, ResBlock) else layer(x)
        return x


class ConditionalUNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=3, base_channels=64, channel_mults=(1, 2, 3, 4),
                 num_res_blocks=2, attn_resolutions=(16,), dropout=0.0, img_size=128):
        super().__init__()
        self.base = base_channels
        temb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ---- encoder ----
        self.down = nn.ModuleList()
        skip_channels = [base_channels]
        ch, res = base_channels, img_size
        for lvl, mult in enumerate(channel_mults):
            out = base_channels * mult
            for _ in range(num_res_blocks):
                layers = [ResBlock(ch, out, temb_dim, dropout)]
                ch = out
                if res in attn_resolutions:
                    layers.append(AttnBlock(ch))
                self.down.append(Stage(layers))
                skip_channels.append(ch)
            if lvl != len(channel_mults) - 1:
                self.down.append(Stage([Downsample(ch)]))
                skip_channels.append(ch)
                res //= 2

        # ---- bottleneck ----
        self.mid = Stage([ResBlock(ch, ch, temb_dim, dropout), AttnBlock(ch), ResBlock(ch, ch, temb_dim, dropout)])

        # ---- decoder (consumes one skip per stage) ----
        self.up = nn.ModuleList()
        for lvl, mult in reversed(list(enumerate(channel_mults))):
            out = base_channels * mult
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(ch + skip_channels.pop(), out, temb_dim, dropout)]
                ch = out
                if res in attn_resolutions:
                    layers.append(AttnBlock(ch))
                if lvl > 0 and i == num_res_blocks:
                    layers.append(Upsample(ch))
                    res *= 2
                self.up.append(Stage(layers))

        self.out = nn.Sequential(group_norm(ch), nn.SiLU(), nn.Conv2d(ch, out_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)   # start by predicting zero noise (stable early training)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        hs = [h]
        for stage in self.down:
            h = stage(h, temb)
            hs.append(h)
        h = self.mid(h, temb)
        for stage in self.up:
            h = stage(torch.cat([h, hs.pop()], dim=1), temb)
        return self.out(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
