"""PFD scheduling for Fast-dLLM v2 with official sub-block ordering.

The baseline's causal sub-block order is preserved. PFD optionally suppresses
repeated new proposals within one sub-block, leaving them masked for the next
pure diffusion pass. No AR target or verifier is used.
"""

import torch

from v1.window_unique import unique_unmask


@torch.no_grad()
def generate_pfd_fastdllm(
    model,
    input_ids,
    max_new_tokens=128,
    block_size=32,
    small_block_size=8,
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
            input_ids=aligned, use_cache=True, update_past_key_values=True,
            block_size=block_size,
        ).past_key_values
    calls = int(aligned.shape[1] > 0)
    for _ in range(max_new_tokens // block_size):
        current_length = output.shape[1]
        suffix_length = block_size - current_length % block_size
        block = torch.full(
            (1, suffix_length), mask_id, dtype=torch.long, device=input_ids.device
        )
        x_t = torch.cat((output, block), dim=1)
        for sub in range(block_size // small_block_size):
            begin = sub * small_block_size
            end = min(begin + small_block_size, suffix_length)
            if begin >= suffix_length:
                break
            steps = 0
            while (block[:, begin:end] == mask_id).any():
                steps += 1
                if steps > max_steps:
                    raise RuntimeError("PFD sub-block did not denoise")
                calls += 1
                logits = model(
                    input_ids=x_t[:, -block_size:],
                    use_cache=True,
                    past_key_values=past,
                    update_past_key_values=False,
                ).logits
                logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
                start = -block_size + begin
                stop = None if end == block_size else -block_size + end
                logits = logits[:, start:stop]
                confidence, choice = logits.softmax(-1).max(-1)
                mask = block[:, begin:end] == mask_id
                confidence = confidence.masked_fill(~mask, -1)
                ready = confidence > threshold
                if window_unique:
                    ready = unique_unmask(choice, confidence, mask, threshold)
                elif not ready.any():
                    ready[torch.arange(1, device=input_ids.device), confidence.argmax(-1)] = True
                block[:, begin:end][ready] = choice[ready]
                x_t[:, -suffix_length:] = block
        result = model(
            input_ids=x_t[:, -block_size:],
            use_cache=True,
            past_key_values=past,
            update_past_key_values=True,
            block_size=block_size,
        )
        past = result.past_key_values
        output = x_t
        calls += 1
    return output, calls
