"""QSA top-k visibility for a packed Qwen4 PFD block."""

import torch


def pfd_qsa_topk(length, block_size, device=None):
    """Select visible KV indices for a packed noisy/clean Qwen4 block.

    Noisy queries see all noisy positions in their own block and all clean
    positions in earlier blocks. Clean queries see causal clean positions.
    Invalid selections are -1, as expected by the QSA selection-mask builder.
    """
    if length % block_size:
        raise ValueError('length must be divisible by block_size')
    total = 2 * length
    result = torch.full((1, total, length), -1, dtype=torch.long, device=device)
    for query in range(total):
        if query < length:
            block = query // block_size
            clean_count = block * block_size
            if clean_count:
                result[0, query, :clean_count] = torch.arange(
                    length, length + clean_count, device=device)
            result[0, query, clean_count:clean_count + block_size] = torch.arange(
                block * block_size, (block + 1) * block_size, device=device)
        else:
            position = query - length
            result[0, query, :position + 1] = torch.arange(
                length, length + position + 1, device=device)
    return result
