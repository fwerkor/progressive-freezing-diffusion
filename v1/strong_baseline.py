"""Progressive-freezing sampler for pretrained pure block-diffusion models.

The model does all predictions. No autoregressive target, token verifier, or
fallback is used. Uncommitted visible candidates remain revisable.
"""

import torch


@torch.no_grad()
def generate_pfd_block_diff(
    model,
    prompt,
    gen_length=128,
    block_length=32,
    max_steps_per_block=32,
    mask_id=None,
    threshold=0.9,
    fill_threshold=0.2,
    edit_margin=0.1,
):
    if gen_length % block_length:
        raise ValueError("gen_length must be divisible by block_length")
    mask_id = model.mask_token_id if mask_id is None else mask_id
    x = prompt.clone()
    past = model(prompt, use_cache=True).past_key_values
    calls = 1
    for block in range(gen_length // block_length):
        tentative = torch.full(
            (prompt.shape[0], block_length), mask_id, dtype=prompt.dtype, device=prompt.device
        )
        age = torch.zeros_like(tentative)
        frozen = 0
        for _ in range(max_steps_per_block):
            if frozen == block_length:
                break
            calls += 1
            logits = model(tentative, past_key_values=past, use_cache=False).logits
            confidence, choice = logits.softmax(-1).max(-1)
            visible = tentative != mask_id
            old_logit = logits.gather(-1, tentative.clamp_max(mask_id - 1).unsqueeze(-1)).squeeze(-1)
            revise = visible & ((logits.amax(-1) - old_logit) > edit_margin * age)
            fill = ~visible & (confidence >= fill_threshold)
            tentative = torch.where(revise | fill, choice, tentative)
            age = torch.where(
                tentative == mask_id, 0, torch.where(tentative == choice, age + 1, 1)
            )
            ready = (tentative == choice) & (confidence >= threshold)
            ready &= torch.arange(block_length, device=prompt.device)[None] >= frozen
            # Freeze only a contiguous left prefix. Later tentative tokens are
            # not cache-visible and can still be revised on the next pass.
            advance = int(ready.long().cumprod(1).min().item())
            frozen = min(block_length, frozen + advance)
            if advance == 0 and frozen < block_length:
                # At least one unresolved position must eventually be proposed;
                # this does not freeze it until its confidence is sufficient.
                first = tentative[:, frozen]
                tentative[:, frozen] = torch.where(
                    first == mask_id, choice[:, frozen], first
                )
        if frozen < block_length:
            raise RuntimeError("pure diffusion block did not reach its confidence gate")
        block_ids = tentative
        x = torch.cat((x, block_ids), dim=1)
        past = model(block_ids, past_key_values=past, use_cache=True).past_key_values
        calls += 1
    return x, calls
