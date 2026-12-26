"""Packed clean/noisy visibility for Qwen4 block diffusion."""

import torch


def qwen4_block_visibility(length, block_size, device=None):
    """Return allowed query/key pairs for packed [noisy, clean] streams.

    Noisy queries see clean keys from preceding blocks and noisy keys in their
    own block. Clean queries are causal over clean keys. No noisy query sees a
    clean token from its own or a future block.
    """
    if length % block_size:
        raise ValueError('length must be divisible by block_size')
    index = torch.arange(2 * length, device=device)
    stream = index >= length
    position = index % length
    block = position // block_size
    noisy_query = ~stream[:, None]
    clean_key = stream[None, :]
    allow = torch.zeros((2 * length, 2 * length), dtype=torch.bool, device=device)
    for query in range(2 * length):
        if query < length:
            block_index = query // block_size
            allow[query, :block_index * block_size] = True
            start = block_index * block_size
            allow[query, start:start + block_size] = True
        else:
            clean_position = query - length
            allow[query, length:length + clean_position + 1] = True
    return allow


def attention_bias(length, block_size, device=None, dtype=torch.float32):
    allow = qwen4_block_visibility(length, block_size, device)
    return torch.zeros_like(allow, dtype=dtype).masked_fill(~allow, -torch.inf)
