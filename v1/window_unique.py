"""PFD window-unique decoding for Fast-dLLM v2-style pure diffusion models."""

import torch


def unique_unmask(x_1, scores, mask, threshold):
    """Keep the leftmost new occurrence of a token in one denoising window."""
    scores = torch.where(mask, scores, -torch.inf)
    selected = scores > threshold
    selected.scatter_(1, scores.argmax(dim=-1, keepdim=True), True)
    selected &= mask
    positions = torch.arange(x_1.size(1), device=x_1.device)
    earlier = positions[:, None] > positions[None, :]
    same = x_1[:, :, None] == x_1[:, None, :]
    duplicate = (same & earlier & selected[:, None, :]).any(dim=-1)
    return selected & ~duplicate
