from types import SimpleNamespace

import torch
from torch import nn

from v1.masking import positional_mask
from v1.packed import pack_windows, window_layout


def test_mask_counts_and_positions():
    generator = torch.Generator().manual_seed(17)
    mask, t = positional_mask(512, 16, 0.25, torch.device("cpu"), generator)
    counts = mask.sum(1)
    expected = (t * 16).round().long().clamp(1, 16)
    assert torch.equal(counts, expected)
    low = t < 0.1
    assert mask[low, 8:].float().mean() > mask[low, :8].float().mean()


def test_uniform_and_full_masks():
    mask, _ = positional_mask(4, 8, None, torch.device("cpu"))
    assert mask.any(1).all() and mask.sum(1).max() <= 8
    assert mask.dtype == torch.bool


def test_packed_layout_isolates_current_window_targets():
    pos, bias = window_layout(prefix=3, windows=2, width=2, device=torch.device("cpu"))
    assert pos.tolist() == [[0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6]]
    allow = bias[0, 0] == 0
    # First noisy window sees the prompt, itself, and no clean targets.
    assert allow[7].tolist() == [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    # Second noisy window sees prompt + first completed window, never itself clean.
    assert allow[9].tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    # Clean stream retains its original causal behavior.
    assert allow[4, :7].tolist() == [1, 1, 1, 1, 1, 0, 0]


def test_pack_has_no_ar_shift():
    tokens = torch.arange(8)[None]
    corrupted = torch.tensor([[[30, 31], [40, 41]]])
    ids = pack_windows(tokens, corrupted, prefix=3, width=2)
    assert ids.tolist() == [[0, 1, 2, 3, 4, 5, 6, 30, 31, 40, 41]]
