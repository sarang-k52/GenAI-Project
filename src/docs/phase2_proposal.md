# Phase 2 – Bottleneck Selection and Proposed Improvement

## 1. Selected architecture
Conditional Denoising Diffusion Probabilistic Model (DDPM) with a U-Net noise predictor, conditioned on the damaged
photograph by channel-wise concatenation (Ho et al., 2020; Saharia et al., 2022).

## 2. Identified bottleneck: slow inference
DDPM generates an image by running the reverse process for all T = 1000 timesteps. Every step is one full forward pass
of the U-Net, so restoring one photograph costs ~1000 network evaluations.

**Why it matters:** latency grows linearly with steps. A restoration tool that takes tens of seconds per 128×128 patch
(and far longer for a full photograph that is tiled) is impractical for an interactive application, and the cost
multiplies for every tile of a larger scan.

## 3. Mathematical foundation

Notation: x₀ clean photo, y damaged photo, ᾱ_t = ∏ᵢ≤ₜ(1 − βᵢ).

**Forward process:** `x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε`,  ε ~ N(0, I)

**Network:** `ε̂ = ε_θ([x_t, y], t)`  (6-channel input = x_t ⊕ y, plus timestep embedding)

**Training loss:** `L = E ‖ ε − ε_θ([x_t, y], t) ‖²`

**Baseline DDPM reverse step (1000 steps):**
`x_{t−1} = μ̃_t(x_t, x̂₀) + σ_t z`, where `μ̃_t = [√ᾱ_{t−1} β_t / (1 − ᾱ_t)] x̂₀ + [√α_t (1 − ᾱ_{t−1}) / (1 − ᾱ_t)] x_t`

## 4. Proposed improvement: DDIM sampling with fewer steps

DDIM (Song et al., 2021) defines a non-Markovian reverse process with the **same marginals** as DDPM, so the
**already-trained network can be reused unchanged**. Choose a sub-sequence of S timesteps τ₁ < … < τ_S ⊂ {0,…,999}.
At each selected step:

1. Estimate the clean image: `x̂₀ = (x_t − √(1 − ᾱ_t) · ε̂) / √ᾱ_t`
2. Jump to the next selected timestep s:
   `x_s = √ᾱ_s · x̂₀ + √(1 − ᾱ_s − σ²) · ε̂ + σ z`,  with `σ = η √((1−ᾱ_s)/(1−ᾱ_t)) √(1 − ᾱ_t/ᾱ_s)`

With **η = 0** (used here) σ = 0 and the update reduces to `x_s = √ᾱ_s x̂₀ + √(1 − ᾱ_s) ε̂`: a deterministic sampler.

**Configuration compared**

| | Baseline | Improved |
|---|---|---|
| Model | Conditional U-Net | Same network, same weights |
| Training timesteps | 1000 | 1000 |
| Sampler | DDPM | DDIM (η = 0) |
| Sampling steps | 1000 | 50 (plus 100 and 200 in extra experiments) |

**Expected reduction in model evaluations:** (1000 − 50)/1000 × 100 = **95 %**. This counts network evaluations, *not*
guaranteed wall-clock time (tiling, data transfer and GPU utilisation add fixed costs) – so latency is measured, not
assumed.

**Implementation detail:** the predicted x̂₀ is clipped to [−1, 1] and ε̂ is recomputed from the clipped x̂₀, which
stabilises few-step sampling.

> **Originality statement:** DDIM is an existing published method. The contribution of this project is applying
> it to a conditional photograph-restoration pipeline and evaluating the speed–quality trade-off in a controlled
> experiment – not inventing DDIM.

## 5. Proposed model architecture
Figure: `results/graphs/architecture_diagram.png` (generate with `python -m evaluation.visualization`).

Input conv → timestep embedding → encoder (residual blocks, self-attention at 16×16, strided-conv downsampling) →
bottleneck (Res–Attn–Res) → decoder with skip connections → output conv (3-channel predicted noise).
Initial configuration: 6 input / 3 output channels, base width 64, 128×128 patches, T = 1000, AdamW, lr 1e-4.

## 6. Experimental plan and hypotheses
Compare DDPM-1000 with DDIM-200 / 100 / 50 on identical held-out synthetic test patches: PSNR, SSIM, LPIPS and
per-image latency (batch size 1, warm-up, GPU synchronisation), mean ± std.

**Hypotheses (to be confirmed or rejected by measurement – no results are claimed here):**
* H1: latency falls roughly in proportion to the number of sampling steps.
* H2: reconstruction quality degrades gradually as steps decrease; the question is *how much* at 50 steps.
* H3: PSNR/SSIM and LPIPS may disagree – deterministic samplers tend to look smoother, which can raise
  PSNR/SSIM while changing perceptual quality. Report all three.

* H4: deterministic sampling (η = 0) is more sensitive to noise-prediction errors than stochastic sampling
  (η > 0) because x̂₀ is recovered by dividing by √ᾱ_t, which is tiny at the first steps. Include an η ablation
  (e.g. η ∈ {0, 0.5, 1}) in the benchmark and report it, whichever way it turns out.

**Risks / limitations:** small 128×128 training patches and a short training budget will limit absolute quality;
real old photographs differ from synthetic damage, so they are evaluated separately and only visually.
