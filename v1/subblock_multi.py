"""Native sub-block multi-token commitment without any AR verification."""

import torch


@torch.no_grad()
def denoise_multi(model, block, past, mask_id, small_block_size=8,
                  threshold=0.9, max_steps=64, prompt_length=0,
                  active_end=None, trace_hook=None, max_reveal=None):
    """Commit all high-confidence candidates in one native diffusion pass."""
    block_size = block.shape[1]
    active_end = block_size if active_end is None else active_end
    working = block.clone()
    block_past = None
    calls = 0
    for begin in range(0, active_end, small_block_size):
        start = max(begin, prompt_length)
        end = min(begin + small_block_size, active_end)
        if start >= end:
            continue
        window = working[:, start:end]
        steps = 0
        while (window == mask_id).any():
            steps += 1
            if steps > max_steps:
                raise RuntimeError('multi-token sub-block did not converge')
            calls += 1
            cached = block_past is not None and working[0, start] != mask_id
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
            ready = masked & (confidence > threshold)
            # Unlike the official one-best reveal, this retains every candidate
            # above threshold in the same diffusion pass.
            if not ready.any():
                best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
                ready.scatter_(1, best, True)
            if max_reveal is not None:
                if max_reveal < 1:
                    raise ValueError('max_reveal must be positive')
                allowed = min(max_reveal, int(ready.sum()))
                best = confidence.masked_fill(~ready, -1).topk(allowed, dim=1).indices
                limited = torch.zeros_like(ready)
                limited.scatter_(1, best, True)
                ready = limited
            window.copy_(torch.where(ready, choice, window))
            if trace_hook is not None:
                trace_hook(dict(start=start, steps=steps, ready=ready.clone(),
                                tokens=window.clone()))
    return working, calls, block_past
