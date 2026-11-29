"""End-to-end smoke test on tiny synthetic data (CPU, ~2-4 minutes).  Run from the project root:

    python -m tests.smoke_test

Checks: dataset preparation -> training -> checkpoint loading -> DDPM + DDIM benchmark -> figures.
It does NOT check restoration quality (the model is tiny and trained for a handful of steps).
If LPIPS weights cannot be downloaded (offline machine), a stand-in distance is used for the test only.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run([sys.executable, "-m"] + cmd, check=True)


def make_fake_div2k(root):
    rng = np.random.default_rng(0)
    for sub, n, off in (("DIV2K_train_HR", 14, 0), ("DIV2K_valid_HR", 6, 800)):
        os.makedirs(f"{root}/{sub}", exist_ok=True)
        for i in range(n):
            img = cv2.GaussianBlur(rng.integers(0, 255, (400, 600, 3), dtype=np.uint8), (0, 0), 5)
            cv2.imwrite(f"{root}/{sub}/{off + i + 1:04d}.png", img)


def lpips_available():
    try:
        import lpips
        lpips.LPIPS(net="alex", verbose=False)
        return True
    except Exception:
        return False


def main():
    tmp = tempfile.mkdtemp(prefix="revive_smoke_")
    try:
        div, ds, ck, res = (f"{tmp}/{x}" for x in ("div2k", "dataset", "ckpt", "results"))
        make_fake_div2k(div)
        os.makedirs(ds)
        run(["dataset.prepare_dataset", "--div2k_dir", div, "--out", ds, "--n_val", "3",
             "--train_patches", "4", "--eval_patches", "2"])
        run(["training.train", "--data_root", ds, "--save_dir", ck, "--log_dir", res, "--epochs", "2",
             "--batch_size", "4", "--base_channels", "16", "--channel_mults", "1", "2", "2", "2",
             "--timesteps", "20", "--num_workers", "0", "--max_train_batches", "4", "--sample_every", "2",
             "--warmup_steps", "2"])
        bench = ["evaluation.benchmark", "--checkpoint", f"{ck}/best_model.pth", "--data_root", ds,
                 "--out_dir", res, "--num_images", "4", "--batch_size", "2", "--ddim_steps", "10", "5",
                 "--latency_images", "2", "--warmup", "2", "--eta", "1.0"]
        if lpips_available():
            run(bench)
        else:
            print("[smoke] LPIPS weights unavailable offline -> using a stand-in distance for this test only")
            code = ("import lpips, torch\n"
                    "class Fake(torch.nn.Module):\n"
                    "    def __init__(s,*a,**k): super().__init__()\n"
                    "    def forward(s,a,b): return (a-b).abs().mean((1,2,3),keepdim=True)\n"
                    "lpips.LPIPS = Fake\n"
                    "import sys; sys.argv=['benchmark']+sys.argv[1:]\n"
                    "from evaluation.benchmark import main; main()\n")
            subprocess.run([sys.executable, "-c", code] + bench[1:], check=True)
        run(["evaluation.visualization", "--results", res, "--n_images", "3"])
        for f in ("metrics.csv", "per_image_metrics.csv", "training_log.csv", "graphs/steps_vs_latency.png",
                  "graphs/architecture_diagram.png", "images/comparison_grid.png"):
            assert os.path.exists(f"{res}/{f}"), f"missing {f}"
        print(open(f"{res}/metrics.csv").read())
        print("SMOKE TEST PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
