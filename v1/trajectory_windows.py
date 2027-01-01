"""Select fully supervised native windows without hiding prompt context."""

import torch


def supervised_window(row, block_size, window, context, mask_id, device, offset=0):
    """Return a source-clean context prefix and a masked native block.

    All tokens through ``end-1`` are source-supervised. The complete prefix,
    including the prefix within the active block, is known to the decoder;
    only ``start:end`` is a diffusion target. No system/padding token is used
    as a training answer.
    """
    ids = torch.as_tensor(row['ids'])
    supervised = torch.as_tensor(row['supervised'], dtype=torch.bool)
    if ids.ndim != 1 or supervised.shape != ids.shape:
        raise ValueError('window ids and supervision must be aligned 1-D tensors')
    candidates = []
    for start in range(1, len(ids) - window + 2):
        end = start + window - 1
        if end <= len(ids) and supervised[start - 1:end].all():
            candidates.append((start, end))
    if not candidates:
        return None
    start, end = candidates[offset % len(candidates)]
    block_start = start // block_size * block_size
    context_start = max(0, block_start - context // block_size * block_size)
    prefix = ids[context_start:start].to(device=device, dtype=torch.long)[None]
    if (prefix == mask_id).any():
        return None
    block = torch.full((1, block_size), mask_id, dtype=torch.long, device=device)
    prompt_length = start - block_start
    if prompt_length:
        block[:, :prompt_length] = ids[block_start:start].to(device)[None]
    return dict(ids=ids, prefix=prefix, block=block, block_start=block_start,
                context_start=context_start, start=start, end=end,
                prompt_length=prompt_length, active_end=end - block_start)
