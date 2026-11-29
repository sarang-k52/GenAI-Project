"""Entry point for Hugging Face Spaces (Gradio SDK): `spaces_app.py` (set `app_file: spaces_app.py` in the Space README front matter).

Put the trained checkpoint at checkpoints/best_model.pth (use Git LFS for the .pth file), or set the
REVIVEAI_CKPT environment variable. See docs/DEPLOYMENT.md.
"""
import os

from app.gradio_app import build_demo
from app.inference import Restorer

demo = build_demo(Restorer(os.environ.get("REVIVEAI_CKPT", "checkpoints/best_model.pth")))

if __name__ == "__main__":
    demo.queue().launch()
