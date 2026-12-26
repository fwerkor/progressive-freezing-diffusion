"""PFD whole-block progressive freezing for Fast-dLLM v2.

Unlike the baseline's small-block loop, every denoising pass can update all
unresolved positions in the current block. Only a contiguous confident prefix
is frozen. This remains pure diffusion generation without AR verification.
"""

import torch


@torch.no_grad()
def generate_pfd_fastdllm(
    model,
    input_ids,
    max_new_tokens=128,
    block_size=32,
    mask_id=151665,
    threshold=0.9,
    max_steps=128,
    window_unique=False,
):
    if max_new_tokens % block_size:
        raise ValueError("max_new_tokens must be divisible by block_size")
    output = input_ids
    aligned = input_ids[:, : input_ids.shape[1] // block_size * block_size]
    past = None
    if aligned.shape[1]:
        past = model(
            input_ids=aligned,
            use_cache=True,
            update_past_key_values=True,
            block_size=block_size,
        ).past_key_values
    calls = 1
    for _ in range(max_new_tokens // block_size):
        current_length = output.shape[1]
        suffix_length = block_size - current_length % block_size
        block = torch.full(
            (1, suffix_length), mask_id, dtype=torch.long, device=input_ids.device
        )
        x_t = torch.cat((output, block), dim=1)
        for _ in range(max_steps):
            calls += 1
            logits = model(
                input_ids=x_t[:, -block_size:],
                use_cache=True,
                past_key_values=past,
                update_past_key_values=False,
            ).logits
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            logits = logits[:, -suffix_length:]
            confidence, choice = logits.softmax(-1).max(-1)
            mask = block == mask_id
            confidence = confidence.masked_fill(~mask, -1)
            ready = confidence > threshold
            if window_unique:
                from v1.window_unique import unique_unmask
                ready = unique_unmask(choice, confidence, mask, threshold)
            if not ready.any():
                ready[torch.arange(1, device=input_ids.device), confidence.argmax(-1)] = True
            block[ready] = choice[ready]
            x_t[:, -suffix_length:] = block
            if not (block == mask_id).any():
                break
        if (block == mask_id).any():
            raise RuntimeError("PFD block did not denoise within max_steps")
        result = model(
            input_ids=block,
            use_cache=True,
            past_key_values=past,
            update_past_key_values=True,
            block_size=block_size,
        )
        past = result.past_key_values
        output = x_t
        calls += 1
    return output, calls
