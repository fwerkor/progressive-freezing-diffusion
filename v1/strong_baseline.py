"""Progressive freezing on pretrained pure block-diffusion models.

Only the diffusion model produces tokens. There is no AR target, verifier, or
fallback. Revealed tokens remain revisable until their age threshold freezes
them; the cache changes only after a complete block is denoised.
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
    freeze_age=2,
    edit_margin=0.1,
    dynamic_schedule=False,
    **kwargs,
):
    if gen_length % block_length:
        raise ValueError("gen_length must be divisible by block_length")
    if prompt.shape[0] != 1:
        raise ValueError("the initial PFD adapter supports batch size one")
    mask_id = model.mask_token_id if mask_id is None else mask_id
    x = prompt.clone()
    past = model(prompt, use_cache=True).past_key_values
    calls = 1
    edits = 0
    for _ in range(gen_length // block_length):
        tentative = torch.full(
            (1, block_length), mask_id, dtype=prompt.dtype, device=prompt.device
        )
        age = torch.zeros_like(tentative)
        old_confidence = torch.zeros_like(tentative, dtype=torch.float32)
        frozen = torch.zeros_like(tentative, dtype=torch.bool)
        schedule = [block_length // max_steps_per_block] * max_steps_per_block
        for i in range(block_length % max_steps_per_block):
            schedule[i] += 1
        for step, reveal_count in enumerate(schedule):
            calls += 1
            if int((~frozen).sum()) == 0:
                break
            logits = model(tentative, past_key_values=past, use_cache=False).logits
            confidence, choice = logits.softmax(-1).max(-1)
            visible = tentative != mask_id
            old_logit = logits.gather(-1, tentative.clamp_max(mask_id - 1).unsqueeze(-1)).squeeze(-1)
            revise = (
                visible
                & ~frozen
                & (old_confidence < threshold)
                & (confidence > old_confidence + edit_margin)
            )
            remaining = ~visible & ~frozen
            score = confidence.masked_fill(~remaining, -1)
            count = min(reveal_count, int(remaining.sum()))
            fill = torch.zeros_like(visible)
            if count:
                fill.scatter_(1, score.topk(count, dim=1).indices, True)
            if dynamic_schedule and step + 1 < len(schedule):
                # Reallocate the next pass's reveal budget to the current
                # pass when many positions are already confident. This keeps
                # the total NFE fixed while spending updates on hard tokens.
                bonus = min(reveal_count, int((confidence >= threshold).sum()))
                if bonus:
                    extra = score.topk(count + bonus, dim=1).indices
                    fill.scatter_(1, extra, True)
                    schedule[step + 1] = max(0, schedule[step + 1] - bonus)
            tentative = torch.where(revise | fill, choice, tentative)
            edits += int(revise.sum())
            old_confidence = torch.where(revise | fill, confidence, old_confidence)
            age = torch.where(
                tentative == mask_id,
                0,
                torch.where(revise, 1, torch.where(visible, age + 1, 1)),
            )
            # Freeze contiguous confident old positions, not arbitrary holes.
            # This is the PFD commitment rule inside the pure diffusion block.
            for position in range(block_length):
                if frozen[0, position]:
                    continue
                if tentative[0, position] == mask_id:
                    break
                if confidence[0, position] >= threshold and age[0, position] >= freeze_age:
                    frozen[0, position] = True
                else:
                    break
        if (tentative == mask_id).any():
            raise RuntimeError("pure diffusion block ended with unresolved masks")
        x = torch.cat((x, tentative), dim=1)
        past = model(tentative, past_key_values=past, use_cache=True).past_key_values
        calls += 1
    return x, calls, edits
