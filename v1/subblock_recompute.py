"""Current-state whole-block diffusion control without stale block-cache tokens."""

import torch


@torch.no_grad()
def denoise_recompute(model, block, past, mask_id, small_block_size=8,
                      threshold=0.9, max_steps=64, prompt_length=0,
                      active_end=None, max_reveal=None):
    """Recompute the active block after every diffusion pass.

    Unlike the official cached route, tentative visible tokens are never
    frozen in a block cache. This is an offline pure-diffusion diagnostic,
    not an AR verifier and not a speed claim.
    """
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    active_end = block_size if active_end is None else active_end
    if not 0 <= prompt_length <= active_end:
        raise ValueError('invalid prompt range')
    working = block.clone()
    calls = 0
    for start in range(prompt_length, active_end, small_block_size):
        end = min(start + small_block_size, active_end)
        window = working[:, start:end]
        steps = 0
        while (window == mask_id).any():
            steps += 1
            if steps > max_steps:
                raise RuntimeError('current-state recomputation did not converge')
            calls += 1
            logits = model(
                input_ids=working, use_cache=True, past_key_values=past,
                update_past_key_values=False, block_size=block_size,
            ).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            logits = logits[:, start:end]
            confidence, choice = logits.softmax(-1).max(-1)
            masked = window == mask_id
            confidence = confidence.masked_fill(~masked, -1)
            ready = confidence > threshold
            if max_reveal is None or not ready.any():
                best = confidence.argmax(-1, keepdim=True)
                ready.scatter_(1, best, True)
            if max_reveal is not None:
                if max_reveal < 1:
                    raise ValueError('max_reveal must be positive')
                allowed = min(max_reveal, int(ready.sum()))
                best = confidence.topk(allowed, dim=1).indices
                limited = torch.zeros_like(ready)
                limited.scatter_(1, best, True)
                ready = limited
            window.copy_(torch.where(ready & masked, choice, window))
    return working, calls
