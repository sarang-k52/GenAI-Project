"""Image-quality metrics: PSNR, SSIM (scikit-image) and LPIPS (AlexNet, `lpips` package).

All metrics are computed on 8-bit images (restored output is quantised first, exactly as it
would be when saved to disk), comparing against the clean reference.
    PSNR  : higher is better (pixel fidelity)
    SSIM  : higher is better (structure)
    LPIPS : lower  is better (perceptual distance)
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from utils import tensor_to_uint8, uint8_to_tensor


def psnr_ssim(pred_u8: np.ndarray, ref_u8: np.ndarray):
    psnr = peak_signal_noise_ratio(ref_u8, pred_u8, data_range=255)
    ssim = structural_similarity(ref_u8, pred_u8, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


class MetricSuite:
    def __init__(self, device="cpu", lpips_net="alex"):
        try:
            import lpips
        except ImportError as e:   # pragma: no cover
            raise ImportError("LPIPS needs `pip install lpips` (it downloads AlexNet weights on first use).") from e
        self.device = torch.device(device)
        self.lpips = lpips.LPIPS(net=lpips_net, verbose=False).to(self.device).eval()

    @torch.no_grad()
    def evaluate(self, pred, ref):
        """pred, ref: (B,3,H,W) tensors in [-1,1]. Returns dict of per-image lists."""
        p_u8, r_u8 = tensor_to_uint8(pred), tensor_to_uint8(ref)
        ps = [psnr_ssim(p, r) for p, r in zip(p_u8, r_u8)]
        pt = torch.stack([uint8_to_tensor(p) for p in p_u8]).to(self.device)
        rt = torch.stack([uint8_to_tensor(r) for r in r_u8]).to(self.device)
        lp = self.lpips(pt, rt).flatten().cpu().tolist()
        return {"psnr": [a for a, _ in ps], "ssim": [b for _, b in ps], "lpips": lp}
