"""Official sub-block-cache PFD trajectory with revisable tentative windows."""

import torch


@torch.no_grad()
def denoise_block_cached(model, block, past, mask_id, small_block_size=8,
                         threshold=0.9, max_steps=64, prompt_length=0,
                         active_end=None, trace_hook=None):
    """Use the native sub-block cache without changing its committed semantics."""
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    active_end = block_size if active_end is None else active_end
    working = block.clone()
    block_past = None
    calls = 0
    for step in range(max_steps):
        changed = False
        for start in range(0, active_end, small_block_size):
            end = min(start + small_block_size, active_end)
            window = working[:, start:end]
            if not (window == mask_id).any():
                continue
            calls += 1
            cached = block_past is not None and block[0, start] != mask_id
            if cached:
                logits = model(
                    input_ids=window, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True,
                    block_past_key_values=block_past, replace_position=start,
                ).logits
            else:
                output = model(
                    input_ids=working, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True,
                )
                logits = output.logits
                block_past = output.block_past_key_values
            if cached:
                logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            elif start == 0:
                logits = torch.cat((logits[:, :1], logits[:, start:end - 1]), dim=1)
            else:
                logits = logits[:, start - 1:end - 1]
            confidence, choice = logits.softmax(-1).max(-1)
            masked = window == mask_id
            best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
            ready = masked & (confidence > threshold)
            ready.scatter_(1, best, True)
            window.copy_(torch.where(ready, choice, window))
            changed = True
            if trace_hook is not None:
                trace_hook(dict(step=step, start=start, cached=cached,
                                window=window.clone()))
        if not changed or not (working[:, :active_end] == mask_id).any():
            break
    if (working[:, :active_end] == mask_id).any():
        raise RuntimeError('native cached sub-block did not converge')
    return working, calls, block_past
