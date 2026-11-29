# Phase 1 – Comparative Study of Generative Architectures

**Project:** ReviveAI – old-photograph restoration with accelerated conditional diffusion
**Architectures studied:** Transformer, GAN, VAE, Diffusion model

> Draft written to match the assignment brief. Check every claim against the cited papers and add your own
> reading notes before submitting – the qualitative ratings below are general tendencies, not measurements.

---

## 1. Introduction

Generative models learn the distribution of images well enough to produce, complete or repair them. Four families
dominate current practice. They differ in *how* they model the data, and that decides how stable they are to
train, how good the samples look, how fast they generate, and whether their internal representation can be inspected.
For photograph restoration we need a model that, given a damaged image **y**, produces a clean image **x** – a
*conditional* generation problem.

## 2. Working principles

### 2.1 Transformer
A Transformer (Vaswani et al., 2017) relates every element of its input to every other through self-attention:

`Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V`

For images the input is split into patches (Vision Transformer, Dosovitskiy et al., 2021) or generated token by token
(autoregressive image models). Restoration networks such as SwinIR (Liang et al., 2021) use windowed attention to
keep cost manageable.

* **Strengths:** long-range dependencies, flexible, scales well with data and compute.
* **Weaknesses:** attention cost grows quadratically with the number of tokens (expensive at high resolution),
  memory-hungry, usually needs large training sets. Autoregressive generation is sequential and therefore slow.

### 2.2 Generative Adversarial Network (GAN)
Goodfellow et al. (2014): a **generator** G maps noise (or a degraded image) to an image; a **discriminator** D
tries to tell generated from real images. They are trained against each other in a minimax game:

`min_G max_D  E[log D(x)] + E[log(1 − D(G(z)))]`

* **Strengths:** one forward pass to generate → very fast; sharp, realistic images; widely used for restoration
  and super-resolution.
* **Weaknesses:** training instability, mode collapse (limited diversity), delicate generator/discriminator
  balance, no explicit likelihood.

### 2.3 Variational Autoencoder (VAE)
Kingma & Welling (2014): an encoder q(z|x) maps an image to a distribution over a latent code, a decoder p(x|z)
reconstructs it. Training maximises the evidence lower bound:

`L_VAE = L_reconstruction + β · KL( q(z|x) ‖ p(z) )`

* **Strengths:** stable training, a smooth and meaningful latent space (interpolation, compact representation),
  fast generation.
* **Weaknesses:** samples tend to be blurry; fine detail is lost; reconstruction quality is limited.

### 2.4 Diffusion model
Sohl-Dickstein et al. (2015); Ho et al. (2020). A fixed **forward process** gradually adds Gaussian noise to an image:

`x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,   ε ~ N(0, I)`

A network ε_θ is trained to predict the added noise, `L = E‖ε − ε_θ(x_t, t)‖²`; the **reverse process** starts from
pure noise and removes it step by step. Conditioning on a damaged photograph (Palette, Saharia et al., 2022) is done
by feeding it to the network alongside x_t.

* **Strengths:** very high sample quality, simple and stable regression-style objective, good diversity, easy
  conditioning.
* **Weaknesses:** slow sampling (hundreds to thousands of network evaluations), high compute, can hallucinate
  plausible but wrong detail.

## 3. Comparison

| Criterion | Transformer | GAN | VAE | Diffusion |
|---|---|---|---|---|
| **Training stability** | Moderate (needs care: warm-up, large data) | Low (adversarial game, mode collapse) | High | High |
| **Output quality** | High | High (sharp) | Moderate (blurry) | Very high |
| **Generation speed** | Fast for a single-pass restorer (ViT/Swin); slow for autoregressive generation | Very fast (one pass) | Very fast (one pass) | Slow (many iterative steps) |
| **Latent-space interpretability** | Moderate (attention maps, no compact latent) | Low (implicit, entangled latent) | High (explicit probabilistic latent) | Moderate (noise-space latents; DDIM gives a deterministic encoding) |
| **Suitability for restoration** | Good | Very good | Good | Very good |

These are general tendencies. Actual behaviour depends on architecture, data and training budget – which is why
Phase 3 *measures* the speed–quality trade-off rather than assuming it.

## 4. Why diffusion was selected

1. Restoration is conditional image-to-image generation, which diffusion models handle naturally (Palette).
2. Training is a stable noise-regression problem – realistic for a student project on Colab/Kaggle GPUs,
   unlike adversarial training.
3. Output quality is excellent, and the weak point is well defined and *measurable*: **inference latency**.
4. That weakness has a published remedy (DDIM) that reuses the trained network, so a fair controlled experiment is
   possible: same weights, different sampler.

## 5. Caveat shared by all generative restorers
A generative model fills in missing information with *plausible* content. Restored faces and large repaired regions
are not a faithful record of the original scene, so outputs must be labelled as AI-restored.

## References
1. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. arXiv:1706.03762
2. Dosovitskiy et al. *An Image is Worth 16x16 Words (ViT).* ICLR 2021. arXiv:2010.11929
3. Liang et al. *SwinIR: Image Restoration Using Swin Transformer.* ICCVW 2021. arXiv:2108.10257
4. Goodfellow et al. *Generative Adversarial Nets.* NeurIPS 2014. arXiv:1406.2661
5. Kingma & Welling. *Auto-Encoding Variational Bayes.* ICLR 2014. arXiv:1312.6114
6. Sohl-Dickstein et al. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics.* ICML 2015. arXiv:1503.03585
7. Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. arXiv:2006.11239
8. Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. arXiv:2010.02502
9. Saharia et al. *Palette: Image-to-Image Diffusion Models.* SIGGRAPH 2022. arXiv:2111.05826
10. Ronneberger et al. *U-Net.* MICCAI 2015. arXiv:1505.04597
11. Agustsson & Timofte. *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study (DIV2K).* CVPRW 2017.
12. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018. arXiv:1801.03924
13. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP 2004.
