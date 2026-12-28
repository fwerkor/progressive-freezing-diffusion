"""Pure-diffusion generation with a trained tentative remasking head."""

import torch


@torch.no_grad()
def denoise_with_remask(model, block, past, head, mask_id,
                        threshold=0.9, remask_threshold=0.5,
                        max_steps=64, prompt_length=0, active_end=None,
                        trace_hook=None):
    """Revise tentative candidates using the diffusion-side remasking head."""
    if block.ndim != 2 or block.shape[0] != 1:
        raise ValueError('expected one block')
    block_size = block.shape[1]
    active_end = block_size if active_end is None else active_end
    working = block.clone()
    calls = 0
    for step in range(max_steps):
        if not (working[:, :active_end] == mask_id).any():
            break
        calls += 1
        out = model.model(
            input_ids=working, use_cache=True, past_key_values=past,
            update_past_key_values=False,
        )
        hidden = out.last_hidden_state
        logits = model.lm_head(hidden)
        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        confidence, choice = logits.softmax(-1).max(-1)
        masked = working == mask_id
        candidate = torch.where(masked, choice, working)
        score = head(hidden, candidate, model.model.embed_tokens.weight)
        remask = (score > remask_threshold) & masked
        # Do not accept a high-confidence candidate merely because it is
        # high-confidence; the learned diffusion head can send it back to mask.
        candidate = torch.where(remask, mask_id, candidate)
        best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
        reveal = torch.zeros_like(masked)
        reveal.scatter_(1, best, True)
        reveal &= masked & ~remask
        ready = masked & (confidence >= threshold) & ~remask
        updated = torch.where(ready | reveal, candidate, working)
        if trace_hook is not None:
            trace_hook(dict(step=step, remasked=int(remask.sum()),
                            revealed=int((ready | reveal).sum()),
                            masked=int((updated == mask_id).sum())))
        working = updated
    if (working[:, :active_end] == mask_id).any():
        raise RuntimeError('remasking diffusion did not converge')
    return working, calls
