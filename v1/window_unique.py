"""PFD window-unique decoding for Fast-dLLM v2-style pure diffusion models."""

import torch


def unique_unmask(x_1, scores, mask, threshold):
    """Keep the leftmost new occurrence of a token in one denoising window."""
    scores = torch.where(mask, scores, -torch.inf)
    selected = scores > threshold
    highest = scores.argmax(dim=-1)
    selected[torch.arange(x_1.shape[0], device=x_1.device), highest] = True
    selected &= mask
    # A repeated candidate is not independent evidence. Re-mask later
    # duplicates so the next diffusion pass can predict with more context.
    for row in range(x_1.shape[0]):
        seen = set()
        for column in range(x_1.shape[1]):
            if not selected[row, column]:
                continue
            token = int(x_1[row, column])
            if token in seen:
                selected[row, column] = False
            else:
                seen.add(token)
    if not selected.any():
        selected[torch.arange(x_1.shape[0], device=x_1.device), highest] = True
    return selected
