"""Packed clean-prefix, no-shift diffusion-window training for HF causal LMs."""

import torch


def window_layout(prefix: int, windows: int, width: int, device: torch.device):
    """Return positions and a block-causal attention bias.

    Clean inputs occupy prefix + windows*width positions. A copy of every
    noisy window is appended after the clean stream. Noisy rows see the clean
    stream only strictly before their window, and all positions in their own
    noisy window. They do not see any target from that window in the clean
    stream. Outputs predict the token at the *same* input position: no shift.
    """
    # ``prefix`` is the number of clean context tokens before the anchor.
    # Include the anchor as the final clean token; noisy targets start at
    # prefix+1, exactly as in the original training sequence.
    clean_n = prefix + 1
    q = torch.arange(clean_n + windows * width, device=device)
    clean = q < clean_n
    # With only clean prefixes and noisy windows, positions are already the
    # original sequence coordinates. Do not remap noisy positions to zero.
    pos = q
    clean_query = clean[:, None]
    clean_key = clean[None, :]
    block = (pos - prefix) // width
    same = block[:, None] == block[None, :]
    # Noisy queries see only clean prefix keys and their own noisy block.
    # Do not infer this from clean target positions: those rows do not exist.
    before = clean_key & (pos[None, :] < prefix + block[:, None] * width)
    allow = torch.where(
        clean_query,
        clean_key & (pos[None, :] <= pos[:, None]),
        before | ((~clean_key) & same),
    )
    bias = torch.zeros_like(allow, dtype=torch.float32).masked_fill_(~allow, float("-inf"))
    return pos[None], bias[None, None]


def pack_windows(tokens: torch.Tensor, corrupted: torch.Tensor, prefix: int, width: int):
    """Pack clean source and independent current-token noisy windows."""
    if tokens.ndim != 2 or corrupted.ndim != 3:
        raise ValueError("tokens [B,L], corrupted [B,windows,width]")
    batch, windows, w = corrupted.shape
    if width != w or tokens.shape[1] != prefix + windows * width + 1:
        raise ValueError("incompatible token/window dimensions")
    # Keep only the clean prefix and noisy windows. Clean target rows would
    # change the batch geometry relative to generation and are unnecessary.
    noisy = corrupted.reshape(batch, windows * width)
    return torch.cat((tokens[:, : prefix + 1], noisy), dim=1)


def window_logits(model, tokens, corrupted, prefix: int, width: int):
    batch, windows, _ = corrupted.shape
    pos, bias = window_layout(prefix, windows, width, tokens.device)
    if model.dtype != torch.float32:
        bias = bias.to(model.dtype)
    ids = pack_windows(tokens, corrupted, prefix, width)
    result = model(
        input_ids=ids,
        attention_mask=bias,
        position_ids=pos,
        use_cache=False,
    )
    # ``logits_to_keep`` is suffix slicing, not arbitrary window slicing.
    # Select only the appended noisy rows; clean-row outputs are not denoising
    # predictions and must not dilute this loss.
    return result.logits[:, -windows * width :].reshape(batch, windows, width, -1)
