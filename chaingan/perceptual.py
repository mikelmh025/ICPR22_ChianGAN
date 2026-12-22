"""Optional full-reference LPIPS-Alex v0.1 on final RGB8 output."""
import math

import torch

from chaingan.images import tensor


def lpips_alex(device):
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("Install torchvision compatible with torch and lpips==0.1.4 for --lpips") from exc

    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(device)

    @torch.inference_mode()
    def compare(rgb, ref):
        if rgb.size != ref.size or min(rgb.size) < 64:
            raise ValueError("LPIPS requires equal image sizes of at least 64 × 64 here")
        a, b = (tensor(im).unsqueeze(0).to(device) for im in (rgb, ref))
        score = metric(a, b).item()
        if not math.isfinite(score):
            raise ValueError("Non-finite LPIPS score")
        return score

    return compare
