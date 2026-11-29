# Deployment guide (Phase 4)

The app loads a **trained checkpoint once at start-up**; it never retrains when someone uploads a photo.

## A. Google Colab (development / demo video)
```python
!python app/gradio_app.py --checkpoint checkpoints/best_model.pth --share
```
`--share` prints a temporary public `*.gradio.live` URL (valid while the cell runs).

## B. Local machine
```bash
pip install -r requirements.txt
python app/gradio_app.py --checkpoint checkpoints/best_model.pth      # http://localhost:7860
```
Works on CPU (slow: expect minutes for DDPM, tens of seconds for DDIM-50 on a small image) and on a CUDA GPU.

## C. Hugging Face Spaces
1. Create a new Space, SDK = **Gradio**.
2. Upload the project (code folders, `requirements.txt`, `spaces_app.py`) and `checkpoints/best_model.pth`
   (use Git LFS for the `.pth`; `best_model.pth` holds only the EMA weights + config).
3. Add this front matter at the top of the Space's `README.md`:
   ```yaml
   ---
   title: ReviveAI
   sdk: gradio
   app_file: spaces_app.py
   ---
   ```
4. Free CPU Spaces are slow and have resource limits: keep **Max image side = 256** and prefer DDIM-50. DDPM-1000
   is intended for comparison on a GPU. Hardware availability may change – check the Spaces documentation.

## App features → assignment checklist
| Requirement | Where |
|---|---|
| Upload image | Left panel |
| Select method (baseline DDPM / improved DDIM) | "Restoration method" radio |
| Select sampling steps (50/100/200) | Dropdown (DDIM) |
| Before/after | "Original" and "AI-restored" panels |
| Latency, method, steps | Table under the images |
| PSNR/SSIM/LPIPS | Only if an optional **clean reference** is uploaded (never for ordinary photos) |
| Download | "Download restored photograph (PNG)" |

## Known limitations (state them in your demo)
* The model sees 128×128 tiles; large photos are down-scaled to *Max image side* and restored tile-by-tile with
  blended seams, so tone can vary slightly between tiles.
* Output is AI-restored: details (especially faces) are plausible, not historically accurate.
* Quality depends on how long you trained and on how similar real damage is to the synthetic damage.

## Demo video checklist
Show: upload → DDIM-50 restore (note latency) → DDPM-1000 restore (note latency) → before/after → download →
benchmark table and graphs from `results/`.
