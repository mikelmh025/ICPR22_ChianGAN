"""Optional edge-aware cleanup of enhanced NCHW RGB tensors in [-1, 1]."""
import torch
from torch.nn.functional import avg_pool2d


def denoise(x, strength=4.0, chroma=1.0):
    """Estimate noise from diagonal differences and shrink local residuals."""
    if min(x.shape[-2:]) < 2:
        return x
    y = 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]
    diff = y[..., 1:] - y[..., :-1]
    hh = diff[..., 1:, :] - diff[..., :-1, :]
    # This diagonal filter doubles the standard deviation of white noise.
    samples = hh.abs().flatten(1)
    if x.device.type == "mps":
        samples = samples.cpu()
    sigma = samples.median(dim=1).values.to(x.device).view(-1, 1, 1, 1) / (2 * 0.67449)
    scale = (sigma - 2 / 127.5).clamp_min(0) * strength

    def shrink(z, s):
        def box(v):
            return avg_pool2d(v, 5, 1, 2, count_include_pad=False)
        mean = box(z)
        var = (box(z.square()) - mean.square()).clamp_min(0)
        return z + (mean - z) * (s.square() / (var + s.square() + 1e-12))

    result = shrink(y, scale) + shrink(x - y, scale * chroma)
    return torch.where(scale > 0, result.clamp(-1, 1), x)
