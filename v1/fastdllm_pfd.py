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
    past = model(
        input_ids=input_ids,
        use_cache=True,
        update_past_key_values=True,
        block_size=block_size,
    ).past_key_values
    calls = 1
    for _ in range(max_new_tokens // block_size):
        block = torch.full(
            (1, block_size), mask_id, dtype=torch.long, device=input_ids.device
        )
        for _ in range(max_steps):
            calls += 1
            logits = model(
                input_ids=block,
                use_cache=True,
                past_key_values=past,
                update_past_key_values=False,
            ).logits
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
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
        output = torch.cat((output, block), dim=1)
        calls += 1
    return output, calls
