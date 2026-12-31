"""Progressive freezing within native sub-blocks, preserving cache semantics."""

import torch

from v1.cache_isolation import clone_cache


@torch.no_grad()
def denoise_subblock_prefix(model, block, past, mask_id, small_block_size=8,
                            threshold=0.9, commit_threshold=0.5,
                            max_steps=64, prompt_length=0, active_end=None,
                            trace_hook=None, speculative_commit=True,
                            stable_age=0, capture_states=False):
    """Commit a confident prefix per sub-block without whole-block contamination."""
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
        candidate_age = torch.zeros_like(window)
        previous_choice = torch.full_like(window, -1)
        steps = 0
        while (window == mask_id).any():
            steps += 1
            if steps > max_steps:
                raise RuntimeError('sub-block prefix did not converge')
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
            candidate_age = torch.where(choice == previous_choice,
                                        candidate_age + 1, 0)
            previous_choice = choice.clone()
            masked = window == mask_id
            ready = masked & (confidence > threshold)
            # The native decoder always reveals the best masked token. Keep
            # this behavior to guarantee convergence, then freeze a contiguous
            # high-confidence prefix in this same sub-block.
            best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
            ready.scatter_(1, best, True)
            prefix = (masked & (confidence >= commit_threshold) &
                      (candidate_age >= stable_age)).long().cumprod(1).bool()
            if speculative_commit:
                ready |= prefix
            else:
                # Native-only mode: do not let speculative future tokens enter
                # subsequent computation. This is the exact native reference.
                prefix = torch.zeros_like(masked)
            window.copy_(torch.where(ready, choice, window))
            if trace_hook is not None:
                event = dict(start=start, steps=steps,
                             advance=int(prefix.sum()), tokens=window.clone())
                if capture_states:
                    # Cached forwards mutate their cache in place. Snapshot it
                    # only for trajectory collection, never in normal decoding.
                    event.update(
                        working=working.clone(), block_past=clone_cache(block_past),
                        next_cached=bool(block_past is not None and
                                         working[0, start] != mask_id),
                    )
                trace_hook(event)
    return working, calls, block_past
