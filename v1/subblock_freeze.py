"""Native block-cache pure-diffusion progressive freezing prototype.

Only model predictions are compared across denoising states. No clean target,
AR model, verifier, or speculative acceptance is used.
"""

import torch


@torch.no_grad()
def denoise_block_pfd(model, block, past, mask_id, small_block_size=8,
                      threshold=0.9, consistency_threshold=0.8,
                      max_steps=64, trace_hook=None):
    """Denoise one aligned block with tentative native sub-block reveals.

    A high-confidence proposal that survives the next full-block diffusion pass
    is frozen as part of a contiguous prefix. Rejected proposals return to mask.
    The caller owns committed prefix/cache updates after this function returns.
    """
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    working = block.clone()
    previous = None
    calls = 0
    for step in range(max_steps):
        for start in range(0, block_size, small_block_size):
            end = min(start + small_block_size, block_size)
            window = working[:, start:end]
            if not (window == mask_id).any():
                continue
            calls += 1
            logits = model(
                input_ids=working, use_cache=True, past_key_values=past,
                update_past_key_values=False, use_block_cache=False,
            ).logits
            shifted = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            confidence, choice = shifted[:, start:end].softmax(-1).max(-1)
            masked = window == mask_id
            if previous is not None:
                previous_mask, previous_choice, previous_confidence = previous
                same = previous_mask & (choice == previous_choice)
                stable = same & (confidence >= consistency_threshold)
                # Only a contiguous prefix is allowed to become non-revisable.
                frozen = stable.long().cumprod(1).bool()
                update = masked & (frozen | (confidence >= threshold))
                # Keep a tentative candidate to provide conditioning for the
                # next diffusion pass. It is not globally committed here.
                best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
                update.scatter_(1, best, True)
                window.copy_(torch.where(update, choice, window))
                if trace_hook is not None:
                    trace_hook(dict(step=step, start=start, frozen=frozen.clone(),
                                    candidates=update.clone()))
            else:
                best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
                update = masked & (confidence >= threshold)
                update.scatter_(1, best, True)
                window.copy_(torch.where(update, choice, window))
            previous = (window == mask_id, choice, confidence)
            if not (working == mask_id).any():
                break
        if not (working == mask_id).any():
            break
    if (working == mask_id).any():
        raise RuntimeError('pure-diffusion sub-block did not converge')
    return working, calls
