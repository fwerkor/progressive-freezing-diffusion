"""Native cached sub-block diffusion with optional progressive freezing."""

import torch

from v1.cache_isolation import clone_cache


@torch.no_grad()
def denoise_block_cached(model, block, past, mask_id, small_block_size=8,
                         threshold=0.9, max_steps=64, prompt_length=0,
                         active_end=None, consistency_threshold=None,
                         stability_age=2, trace_hook=None):
    """Run the official sub-block trajectory, optionally freezing stable windows."""
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    active_end = block_size if active_end is None else active_end
    working = block.clone()
    stable = torch.zeros_like(working, dtype=torch.bool)
    stable[:, :prompt_length] = True
    stable[:, active_end:] = True
    ages = torch.zeros_like(working)
    block_past = None
    committed_past = None
    calls = 0
    for step in range(max_steps):
        changed = False
        for start in range(0, active_end, small_block_size):
            end = min(start + small_block_size, active_end)
            window = working[:, start:end]
            if consistency_threshold is not None and stable[:, start:end].all():
                continue
            if not (window == mask_id).any() and consistency_threshold is None:
                continue
            calls += 1
            cached = block_past is not None and block[0, start] != mask_id
            if cached:
                tentative_past = clone_cache(committed_past)
                logits = model(
                    input_ids=window, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True,
                    block_past_key_values=tentative_past, replace_position=start,
                ).logits
            else:
                tentative_past = clone_cache(committed_past)
                output = model(
                    input_ids=working, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True,
                    block_past_key_values=tentative_past,
                )
                logits = output.logits
                tentative_past = output.block_past_key_values
            if cached:
                logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            elif start == 0:
                logits = torch.cat((logits[:, :1], logits[:, start:end - 1]), dim=1)
            else:
                logits = logits[:, start - 1:end - 1]
            confidence, choice = logits.softmax(-1).max(-1)
            if consistency_threshold is not None:
                same = (window != mask_id) & (choice == window)
                current_age = ages[:, start:end]
                current_age = torch.where(same, current_age + 1, 0)
                current_age = torch.where(window == mask_id, 0, current_age)
                stable_window = stable[:, start:end] | (
                    (current_age >= stability_age)
                    & (confidence >= consistency_threshold)
                )
                # Stable is a contiguous prefix only; later tentative tokens
                # remain revisable and cannot terminate the block.
                stable_window = stable_window.long().cumprod(1).bool()
                stable[:, start:end] = stable_window
                ages[:, start:end] = current_age
                unresolved = window == mask_id
                ready = unresolved & (confidence > threshold) & ~stable_window
                best = confidence.masked_fill(~unresolved | stable_window, -1).argmax(-1, keepdim=True)
                if not ready.any():
                    ready.scatter_(1, best, True)
                window.copy_(torch.where(ready, choice, window))
                changed = True
            else:
                masked = window == mask_id
                best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
                ready = masked & (confidence > threshold)
                ready.scatter_(1, best, True)
                window.copy_(torch.where(ready, choice, window))
                changed = True
                if not (window == mask_id).any():
                    committed_past = tentative_past
            if trace_hook is not None:
                trace_hook(dict(step=step, start=start, cached=cached,
                                stable=stable[:, start:end].clone(),
                                window=window.clone()))
        if not changed or not (working[:, :active_end] == mask_id).any():
            break
        if consistency_threshold is not None and stable.all():
            break
    if (working[:, :active_end] == mask_id).any():
        raise RuntimeError('native cached sub-block did not converge')
    return working, calls, block_past
