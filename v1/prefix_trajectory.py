"""Native prefix-commit state transitions for pure-diffusion training."""

import torch


def prefix_step(noisy, logits, mask_id, commit_threshold=0.5,
                tentative_reveal=True):
    """Select candidates from position-aligned logits without reading targets."""
    if noisy.shape != logits.shape[:2]:
        raise ValueError('noisy and logits must have the same batch/length')
    logits[..., mask_id] = -torch.inf
    confidence, choice = logits.softmax(-1).max(-1)
    masked = noisy == mask_id
    ready = masked & (confidence >= commit_threshold)
    tentative = torch.zeros_like(masked)
    if tentative_reveal:
        best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
        tentative.scatter_(1, best, True)
        tentative &= masked
    return torch.where(ready | tentative, choice, noisy), \
        int(ready.long().cumprod(1).sum()), int(masked.sum())


prefix_proposals = prefix_step


@torch.no_grad()
def collect_prefix_state(model, clean, mask_id, steps=1, commit_threshold=0.5,
                         tentative_reveal=True, *, prompt_length, past_key_values=None,
                         active_end=None):
    """Collect the state seen after exactly ``steps`` decoder transitions."""
    if clean.ndim != 2 or clean.shape[0] != 1 or not 0 < prompt_length < clean.shape[1]:
        raise ValueError('expected one block with a nonempty prompt and suffix')
    if steps < 0:
        raise ValueError('steps must be nonnegative')
    active_end = clean.shape[1] if active_end is None else active_end
    if not prompt_length <= active_end <= clean.shape[1]:
        raise ValueError('active_end must cover the prompt and fit the block')
    was_training = model.training
    model.eval()
    noisy = clean.clone()
    active = noisy[:, prompt_length:active_end]
    active.fill_(mask_id)
    trace = []
    try:
        for _ in range(steps):
            logits = model(
                input_ids=noisy, use_cache=True, past_key_values=past_key_values,
                update_past_key_values=False, block_size=clean.shape[1]).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            logits = logits[:, prompt_length:active_end]
            updated, advance, masked = prefix_proposals(
                active, logits, mask_id, commit_threshold, tentative_reveal)
            active.copy_(updated)
            visible = active != mask_id
            trace.append(dict(
                advance=advance,
                masked=masked, revealed=int(visible.sum()),
                correct=int(((active == clean[:, prompt_length:active_end]) & visible).sum()),
            ))
            if visible.all():
                break
        return noisy, trace
    finally:
        model.train(was_training)
