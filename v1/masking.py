"""Noise schedules for progressive-freezing diffusion windows."""

import torch


def positional_mask(
    batch: int,
    width: int,
    half_life: float | None,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent diffusion times and a Gumbel-top-k masked set.

    At low noise (t near zero), unresolved positions concentrate toward the
    right side, matching a progressively frozen left-to-right frontier. With
    ``half_life=None`` all positions have equal probability. Each row has a
    nonzero number of masks, including t=0, to avoid empty training examples.
    """
    t = torch.rand((batch,), device=device, generator=generator)
    if half_life == 0:
        # Diagnostic zero-noise arm: no token is corrupted.
        return torch.zeros((batch, width), dtype=torch.bool, device=device), t
    count = (t * width).round().long().clamp(1, width)
    if half_life is None:
        logits = torch.zeros((batch, width), device=device)
    else:
        if not 0 < half_life <= 1:
            raise ValueError("half_life must be in (0, 1]")
        beta = torch.log(torch.tensor(2.0, device=device)) / (half_life * width)
        positions = torch.arange(width, device=device)
        logits = beta * (1 - t[:, None]) * positions[None]
    noise = torch.rand(
        (batch, width), device=device, generator=generator
    ).clamp_min(1e-8).log().neg().log().neg()
    selected = (logits + noise).argsort(dim=-1, descending=True)
    mask = torch.zeros((batch, width), dtype=torch.bool, device=device)
    mask.scatter_(1, selected[:, :1], True)
    mask.scatter_(1, selected, torch.arange(width, device=device)[None] < count[:, None])
    return mask, t
