"""PFD scheduling for Fast-dLLM v2 with official sub-block ordering.

The baseline's causal sub-block order is preserved. PFD optionally suppresses
repeated new proposals within one sub-block, leaving them masked for the next
pure diffusion pass. No AR target or verifier is used.
"""

import torch

from v1.prefix_trajectory import prefix_step
from v1.window_unique import unique_unmask


@torch.no_grad()
def generate_pfd_fastdllm(
    model,
    input_ids,
    max_new_tokens=128,
    block_size=32,
    small_block_size=8,
    mask_id=None,
    threshold=0.9,
    max_steps=128,
    window_unique=False,
    guard_boundary=False,
    native_seed=False,
    stop_token=None,
    official_blocks=False,
    max_blocks=None,
    use_block_cache=False,
    prefix_commit=False,
    commit_threshold=None,
    return_stats=False,
    tentative_reveal=True,
    clean_commit=False,
    stable_prefix=False,
    stability_age=2,
    trace_hook=None,
    subblock_freeze=False,
    consistency_threshold=0.8,
    multi_commit=False,
    prefix_subblock=False,
    subblock_stability_age=0,
):
    if mask_id is None:
        mask_id = getattr(getattr(model, 'config', None), 'pfd_mask_token_id', 151665)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
        raise ValueError("input_ids must have shape [1, length>=1]")
    if block_size < 1 or small_block_size < 1 or block_size % small_block_size:
        raise ValueError("positive small_block_size must divide block_size")
    if max_new_tokens < 0 or max_steps < 1:
        raise ValueError("max_new_tokens must be nonnegative and max_steps positive")
    if max_new_tokens == 0:
        return input_ids, 0
    output = input_ids

    def finish(value, stats):
        return (value, stats) if return_stats else (value, stats['calls'])

    target_length = input_ids.shape[1] + max_new_tokens
    if max_blocks is not None:
        if max_blocks < 0:
            raise ValueError('max_blocks must be nonnegative')
        # max_new_tokens is the generation budget; max_blocks only caps the
        # number of native blocks. Never silently replace the requested budget.
        target_length = min(target_length, input_ids.shape[1] + max_blocks * block_size)
    aligned = input_ids[:, : input_ids.shape[1] // block_size * block_size]
    past = None
    initial = None
    if aligned.shape[1]:
        initial = model(
            input_ids=aligned, use_cache=True, update_past_key_values=True,
            block_size=block_size,
        )
        past = initial.past_key_values
    calls = int(aligned.shape[1] > 0)
    if output.shape[1] >= target_length:
        return finish(output, dict(calls=calls, advances=[], reveals=[]))
    advances = []
    reveals = []
    if native_seed and aligned.shape[1] == input_ids.shape[1]:
        seed = initial.logits[:, -1:].argmax(-1)
        output = torch.cat((output, seed), dim=1)
        if stop_token is not None and int(seed[0, 0]) == stop_token:
            return finish(output, dict(calls=calls, advances=advances, reveals=reveals))
    while output.shape[1] < target_length:
        if stop_token is not None and stop_token in output[0, input_ids.shape[1]:]:
            break
        prefix_length = output.shape[1] % block_size
        block = torch.full(
            (1, block_size), mask_id, dtype=input_ids.dtype, device=input_ids.device
        )
        if prefix_length:
            block[:, :prefix_length] = output[:, -prefix_length:]
        active_end = min(block_size, target_length - output.shape[1] + prefix_length)
        block_past = None
        if subblock_freeze:
            if prefix_subblock:
                from v1.subblock_prefix import denoise_subblock_prefix as denoise_block_pfd
            elif multi_commit:
                from v1.subblock_multi import denoise_multi as denoise_block_pfd
            elif consistency_threshold is not None:
                from v1.subblock_cached import denoise_block_cached as denoise_block_pfd
            else:
                from v1.subblock_conservative import denoise_conservative as denoise_block_pfd
            if native_seed and not prefix_length and output.shape[1] < target_length:
                seed = model(
                    input_ids=output, use_cache=True, past_key_values=past,
                    update_past_key_values=False, block_size=block_size,
                ).logits[:, -1:].argmax(-1)
                output = torch.cat((output, seed), dim=1)
                prefix_length += 1
                block[:, :prefix_length] = output[:, -prefix_length:]
            block_trace = []
            def capture(event):
                block_trace.append(event)
                if trace_hook is not None:
                    trace_hook(event)
            arguments = dict(
                small_block_size=small_block_size, threshold=threshold,
                max_steps=max_steps, prompt_length=prefix_length,
                active_end=active_end, trace_hook=capture,
            )
            if prefix_subblock:
                arguments.update(
                    commit_threshold=commit_threshold if commit_threshold is not None else .5,
                    stable_age=subblock_stability_age,
                )
            elif not multi_commit:
                arguments.update(
                    consistency_threshold=consistency_threshold,
                    stability_age=stability_age,
                )
            result, block_calls, block_past = denoise_block_pfd(
                model, block, past, mask_id, **arguments)
            calls += block_calls
            if prefix_subblock:
                advances.extend(event.get('advance', 0) for event in block_trace)
            output = torch.cat((output, result[:, prefix_length:active_end]), dim=1)
            if stop_token is not None:
                generated = output[0, input_ids.shape[1]:]
                matches = (generated == stop_token).nonzero()
                if len(matches):
                    end_position = input_ids.shape[1] + int(matches[0]) + 1
                    if (output[0, input_ids.shape[1]:end_position - 1] != mask_id).all():
                        output = output[:, :end_position]
                        break
            block_has_stop = (stop_token is not None and
                              bool((result[0, prefix_length:active_end] == stop_token).any()))
            if output.shape[1] < target_length and not block_has_stop:
                complete = model(
                    input_ids=result, use_cache=True, past_key_values=past,
                    update_past_key_values=True, block_size=block_size,
                )
                past = complete.past_key_values
                calls += 1
                if native_seed:
                    seed = complete.logits[:, -1:].argmax(-1)
                    output = torch.cat((output, seed), dim=1)
                    if stop_token is not None and int(seed[0, 0]) == stop_token:
                        break
            continue
        if prefix_commit:
            active = block[:, prefix_length:active_end]
            stable_age = torch.zeros_like(active)
            steps = 0
            while (active == mask_id).any():
                steps += 1
                if steps > max_steps:
                    raise RuntimeError("PFD prefix commit did not denoise")
                calls += 1
                logits = model(
                    input_ids=block,
                    use_cache=True,
                    past_key_values=past,
                    update_past_key_values=False,
                    block_size=block_size,
                ).logits
                # Whole-block native shift, then restrict to new positions.
                logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                logits = logits[:, prefix_length:active_end]
                logits[..., mask_id] = -torch.inf
                confidence, choice = logits.softmax(-1).max(-1)
                mask = active == mask_id
                candidate_ready = mask & (confidence >= (
                    threshold if commit_threshold is None else commit_threshold
                ))
                ready = candidate_ready
                tentative = torch.zeros_like(mask)
                best = confidence.masked_fill(~mask, -1).argmax(-1, keepdim=True)
                if tentative_reveal:
                    tentative.scatter_(1, best, True)
                if window_unique:
                    ready &= unique_unmask(choice, confidence, mask, threshold)
                    tentative &= unique_unmask(choice, confidence, mask, threshold)
                    updated = torch.where(ready | tentative, choice, active)
                else:
                    updated, _, _ = prefix_step(
                        active, logits, mask_id,
                        threshold if commit_threshold is None else commit_threshold,
                        tentative_reveal,
                    )
                if stable_prefix:
                    # Reveal candidates using the native trajectory, but only
                    # commit a contiguous prefix after its predictions remain
                    # unchanged for several denoising passes.
                    same = (active != mask_id) & (choice == active)
                    stable_age = torch.where(same, stable_age + 1, 0)
                    stable_age = torch.where(active == mask_id, 0, stable_age)
                    ready = (active != mask_id) & (stable_age >= stability_age)
                    advance = int(ready.long().cumprod(1).sum())
                    advances.append(advance)
                    reveals.append(int((ready | tentative).sum()))
                    active = updated
                    continue
                # Do not force an arbitrary high-confidence token. Freeze only
                # a contiguous confident prefix; if none qualifies, reveal the
                # highest-confidence position tentatively for another pass.
                advance = int(ready.long().cumprod(1).sum())
                if clean_commit and advance > 0:
                    # Recompute the candidate prefix against the committed
                    # context without allowing later draft tokens to condition
                    # it. This is still the same diffusion block prediction,
                    # not an AR token-by-token verifier.
                    check = block.clone()
                    check[:, prefix_length:] = mask_id
                    check[:, prefix_length:prefix_length + advance] = active[:, :advance]
                    check_logits = model(
                        input_ids=check,
                        use_cache=True,
                        past_key_values=past,
                        update_past_key_values=False,
                        block_size=block_size,
                    ).logits
                    check_logits = torch.cat((check_logits[:, :1], check_logits[:, :-1]), dim=1)
                    check_logits = check_logits[:, prefix_length:active_end]
                    check_choice = check_logits.argmax(-1)
                    advance = int((check_choice[:, :advance] == active[:, :advance]).long().cumprod(1).sum())
                advances.append(advance)
                reveals.append(int((ready | tentative).sum()))
                if trace_hook is not None:
                    trace_hook(updated.clone(), advance)
                active = updated
            block[:, prefix_length:active_end] = active
        else:
            block_past = None
        for begin in range(0, active_end, small_block_size):
            if prefix_commit:
                break
            end = min(begin + small_block_size, active_end)
            start = max(begin, prefix_length)
            if start >= end:
                continue
            window = block[:, start:end]
            steps = 0
            while (window == mask_id).any():
                steps += 1
                if steps > max_steps:
                    raise RuntimeError("PFD sub-block did not denoise")
                calls += 1
                cached_window = use_block_cache and block_past is not None and not (
                    block[0, start] == mask_id
                )
                if cached_window:
                    logits = model(
                        input_ids=window,
                        use_cache=True,
                        past_key_values=past,
                        update_past_key_values=False,
                        block_size=block_size,
                        use_block_cache=True,
                        block_past_key_values=block_past,
                        replace_position=start,
                    ).logits
                else:
                    arguments = dict(
                        input_ids=block,
                        use_cache=True,
                        past_key_values=past,
                        update_past_key_values=False,
                        block_size=block_size,
                    )
                    if use_block_cache:
                        arguments['use_block_cache'] = True
                    model_output = model(**arguments)
                    logits = model_output.logits
                    if use_block_cache:
                        block_past = model_output.block_past_key_values
                if start == 0 and end > start:
                    # Official Fast-dLLM slices before shifting. At a window
                    # boundary, discard the preceding-window prediction and
                    # use row zero's own same-position distribution.
                    if cached_window:
                        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                    else:
                        logits = torch.cat((logits[:, :1], logits[:, start:end - 1]), dim=1)
                else:
                    if cached_window:
                        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                    else:
                        logits = logits[:, start - 1:end - 1]
                logits[..., mask_id] = -torch.inf
                confidence, choice = logits.softmax(-1).max(-1)
                mask = window == mask_id
                confidence = confidence.masked_fill(~mask, -1)
                ready = confidence > threshold
                if window_unique:
                    ready = unique_unmask(choice, confidence, mask, threshold)
                else:
                    ready.scatter_(1, confidence.argmax(-1, keepdim=True), True)
                if guard_boundary and start == 0 and window.shape[1] > 1:
                    # The shifted head shares row zero across positions zero
                    # and one. Do not commit both from the same masked row.
                    ready[:, 1] &= ~mask[:, 0]
                    ready[:, 0] |= mask[:, 0]
                window.copy_(torch.where(ready & mask, choice, window))
                if stop_token is not None and stop_token in window:
                    # The official loop stops as soon as the first EOS has no
                    # unresolved mask to its left. Mirror that check here,
                    # before proceeding to another sub-block.
                    position = int((window[0] == stop_token).nonzero()[0])
                    absolute = start + position
                    if (block[0, prefix_length:absolute] != mask_id).all():
                        output = torch.cat(
                            (output, block[:, prefix_length:absolute + 1]), dim=1
                        )
                        return finish(output, dict(calls=calls, advances=advances, reveals=reveals))
        output = torch.cat((output, block[:, prefix_length:active_end]), dim=1)
        block_has_stop = (stop_token is not None and
                          bool((block[0, prefix_length:active_end] == stop_token).any()))
        if stop_token is not None:
            generated = output[0, input_ids.shape[1]:]
            matches = (generated == stop_token).nonzero()
            if len(matches):
                end_position = input_ids.shape[1] + int(matches[0]) + 1
                if (output[0, input_ids.shape[1]:end_position - 1] != mask_id).all():
                    output = output[:, :end_position]
                    break
        if output.shape[1] < target_length and not block_has_stop:
            complete = model(
                input_ids=block,
                use_cache=True,
                past_key_values=past,
                update_past_key_values=True,
                block_size=block_size,
            )
            past = complete.past_key_values
            calls += 1
            if native_seed:
                seed = complete.logits[:, -1:].argmax(-1)
                output = torch.cat((output, seed), dim=1)
                if stop_token is not None and int(seed[0, 0]) == stop_token:
                    break
    if stop_token is not None:
        generated = output[0, input_ids.shape[1]:]
        matches = (generated == stop_token).nonzero()
        if len(matches):
            output = output[:, : input_ids.shape[1] + int(matches[0]) + 1]
    if return_stats:
        return output, dict(calls=calls, advances=advances, reveals=reveals)
    return output, calls
