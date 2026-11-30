import torch


def augment(x, strength=1.0):
    """Randomly alter a batch of TRAINING spectra (x: B x 1 x L); labels stay the same.
    Per spectrum: small random scaling and offset; per value: small noise.
    strength=1.0 -> scale sd 5%, offset sd 0.05, noise sd 0.02 (inputs are standardised, ~N(0,1))."""
    B = x.shape[0]
    scale = 1.0 + 0.05 * strength * torch.randn(B, 1, 1, device=x.device)
    offset = 0.05 * strength * torch.randn(B, 1, 1, device=x.device)
    noise = 0.02 * strength * torch.randn_like(x)
    return x * scale + offset + noise
