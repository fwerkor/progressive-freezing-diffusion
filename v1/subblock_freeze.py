"""Pure-diffusion tentative reveals and consistency-based block freezing."""

import torch


@torch.no_grad()
def denoise_block_pfd(model, block, past, mask_id, small_block_size=8,
                      threshold=0.9, consistency_threshold=0.8,
                      stability_age=2, max_steps=64, stop_token=None,
                      prompt_length=0, active_end=None, trace_hook=None):
    """Run a native block trajectory with revisable tentative predictions.

    ``stable`` is the only non-revisable prefix. Other visible tokens are
    tentative conditioning and may be remasked on the next diffusion pass.
    No clean target, AR verifier, or speculative acceptance is used.
    """
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    working = block.clone()
    age = torch.zeros_like(working)
    stable = torch.zeros_like(working, dtype=torch.bool)
    stable[:, :prompt_length] = True
    active_end = block_size if active_end is None else active_end
    stable[:, active_end:] = True
    calls = 0
    for step in range(max_steps):
        for start in range(0, block_size, small_block_size):
            end = min(start + small_block_size, block_size)
            if stable[:, start:end].all():
                continue
            calls += 1
            logits = model(
                input_ids=working, use_cache=True, past_key_values=past,
                update_past_key_values=False, use_block_cache=False,
            ).logits
            shifted = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            confidence, choice = shifted[:, start:end].softmax(-1).max(-1)
            window = working[:, start:end]
            same = (window != mask_id) & (choice == window)
            current_age = age[:, start:end]
            current_age = torch.where(same, current_age + 1, 0)
            current_age = torch.where(window == mask_id, 0, current_age)
            generated = ((torch.arange(start, end, device=working.device)[None] >= prompt_length)
                         & (torch.arange(start, end, device=working.device)[None] < active_end))
            stable_window = stable[:, start:end] | (
                (current_age >= stability_age) & (confidence >= consistency_threshold)
                & generated
            )
            # Freeze only a contiguous stable prefix, never a later isolated
            # candidate. Tentative tokens may continue to condition the block.
            prefix = stable_window.long().cumprod(1).bool()
            stable[:, start:end] = prefix
            age[:, start:end] = current_age
            changed = (window != mask_id) & (choice != window) & ~stable[:, start:end]
            window = torch.where(changed, mask_id, window)
            working[:, start:end] = window
            unresolved = window == mask_id
            ready = unresolved & (confidence >= threshold) & ~stable[:, start:end]
            tentative = ready.clone()
            if not tentative.any():
                best = confidence.masked_fill(~unresolved | stable[:, start:end], -1).argmax(-1, keepdim=True)
                tentative.scatter_(1, best, True)
                tentative &= unresolved & ~stable[:, start:end]
            window.copy_(torch.where(tentative, choice, window))
            if trace_hook is not None:
                trace_hook(dict(step=step, start=start, stable=stable[:, start:end].clone(),
                                tentative=tentative.clone(), age=current_age.clone()))
        if stop_token is not None and stable[:, prompt_length:].any():
            positions = (working == stop_token) & stable
            positions[:, :prompt_length] = False
            if positions.any():
                # An EOS is effective only inside the stable prefix; tentative
                # EOS predictions cannot terminate generation.
                first = int(positions[0].nonzero()[0])
                if stable[0, :first].all():
                    return working[:, :first + 1], calls
        if stable.all():
            break
    if not stable.all():
        raise RuntimeError('pure-diffusion sub-block did not converge')
    return working, calls
