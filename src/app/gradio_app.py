"""ReviveAI - Old Photograph Restoration Studio (Gradio).

    python app/gradio_app.py --checkpoint checkpoints/best_model.pth            # local
    python app/gradio_app.py --checkpoint checkpoints/best_model.pth --share    # public link (Colab)

The app loads the trained checkpoint once at start-up; nothing is retrained per upload.
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # allow `python app/gradio_app.py`

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from app.inference import Restorer  # noqa: E402

DISCLAIMER = (
    "**AI-restored image.** This is a research prototype. The model can invent *plausible* detail "
    "(especially in faces and in large damaged regions), so the result is **not a historically accurate "
    "reconstruction**. Always keep your original scan."
)
METHOD_DDIM = "Improved: DDIM (fast)"
METHOD_DDPM = "Baseline: DDPM (1000 steps, slow)"
_metric_suite = {}


def get_metric_suite(device):
    if "m" not in _metric_suite:
        from evaluation.metrics import MetricSuite
        _metric_suite["m"] = MetricSuite(device)
    return _metric_suite["m"]


def build_demo(restorer: Restorer) -> gr.Blocks:
    def run(image, method_label, steps, eta, max_side, seed, reference, progress=gr.Progress()):
        if image is None:
            raise gr.Error("Please upload a photograph first.")
        method = "ddpm" if method_label == METHOD_DDPM else "ddim"
        before, after, info = restorer.restore(image, method=method, steps=int(steps), max_side=int(max_side),
                                               seed=int(seed), progress=progress, eta=float(eta))
        out_path = os.path.join(tempfile.mkdtemp(prefix="reviveai_"), "revived_photo_AI_restored.png")
        after.save(out_path)

        lines = [
            "| | |", "|---|---|",
            f"| **Method** | {info['method']} |",
            f"| **Sampling steps** | {info['steps']}" + (f" (η = {info['eta']:g})" if method == "ddim" else "") + " |",
            f"| **Inference latency** | {info['sampling_seconds']:.2f} s (sampling only, {info['tiles']} tile(s)) |",
            f"| **Processed size** | {info['processed_size'][0]} × {info['processed_size'][1]} px |",
            f"| **Device** | {info['device']} |",
        ]
        if reference is not None:    # reference-based metrics only when a ground truth is supplied
            from utils import pil_to_tensor
            ref = reference.convert("RGB").resize(after.size, Image.LANCZOS)
            suite = get_metric_suite(restorer.device)
            r = suite.evaluate(pil_to_tensor(after)[None], pil_to_tensor(ref)[None])
            r0 = suite.evaluate(pil_to_tensor(before)[None], pil_to_tensor(ref)[None])
            lines += [f"| **PSNR (↑)** | {r['psnr'][0]:.2f} dB  (input: {r0['psnr'][0]:.2f} dB) |",
                      f"| **SSIM (↑)** | {r['ssim'][0]:.4f}  (input: {r0['ssim'][0]:.4f}) |",
                      f"| **LPIPS (↓)** | {r['lpips'][0]:.4f}  (input: {r0['lpips'][0]:.4f}) |"]
        else:
            lines.append("| **Quality metrics** | not shown: no clean reference supplied (ordinary photos have no ground truth) |")
        return before, after, "\n".join(lines) + "\n\n" + DISCLAIMER, out_path

    with gr.Blocks(title="ReviveAI - Old Photograph Restoration Studio") as demo:
        gr.Markdown("# ReviveAI – Old Photograph Restoration Studio\n"
                    "Restore scratched, noisy, faded or damaged photographs with a conditional diffusion model. "
                    "Compare the **baseline DDPM** sampler with the **accelerated DDIM** sampler "
                    "(same trained weights, far fewer network evaluations).")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Upload old / damaged photograph", image_mode="RGB")
                method = gr.Radio([METHOD_DDIM, METHOD_DDPM], value=METHOD_DDIM, label="Restoration method")
                steps = gr.Dropdown([50, 100, 200], value=50, label="DDIM sampling steps")
                eta = gr.Slider(0.0, 1.0, value=0.0, step=0.1,
                                label="DDIM η (0 = deterministic; raise toward 1 if the result looks noisy/washed out)")
                max_side = gr.Slider(128, 512, value=256, step=64, label="Max image side (px) – larger = slower")
                seed = gr.Number(value=0, precision=0, label="Random seed")
                ref = gr.Image(type="pil", label="Optional: clean reference (enables PSNR / SSIM / LPIPS)",
                               image_mode="RGB")
                btn = gr.Button("Restore photograph", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    out_before = gr.Image(label="Original (processing size)", interactive=False)
                    out_after = gr.Image(label="AI-restored", interactive=False)
                info = gr.Markdown()
                download = gr.File(label="Download restored photograph (PNG)")
        method.change(lambda m: (gr.update(visible=(m == METHOD_DDIM)),) * 2, method, [steps, eta])
        btn.click(run, [inp, method, steps, eta, max_side, seed, ref], [out_before, out_after, info, download])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("REVIVEAI_CKPT", "checkpoints/best_model.pth"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    restorer = Restorer(args.checkpoint, device=args.device, amp=args.amp)
    build_demo(restorer).queue().launch(share=args.share, server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
