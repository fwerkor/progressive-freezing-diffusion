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
    return confidence, choice, masked, ready, tentative


prefix_proposals = prefix_step


@torch.no_grad()
def collect_prefix_state(model, clean, mask_id, steps=1, commit_threshold=0.5,
                         tentative_reveal=True, *, prompt_length):
    """Collect the state seen after exactly ``steps`` decoder transitions."""
    if clean.ndim != 2 or clean.shape[0] != 1 or not 0 < prompt_length < clean.shape[1]:
        raise ValueError('expected one block with a nonempty prompt and suffix')
    if steps < 0:
        raise ValueError('steps must be nonnegative')
    was_training = model.training
    model.eval()
    noisy = clean.clone()
    active = noisy[:, prompt_length:]
    active.fill_(mask_id)
    trace = []
    try:
        for _ in range(steps):
            logits = model(input_ids=noisy, use_cache=True, past_key_values=None,
                           update_past_key_values=False, block_size=clean.shape[1]).logits
            logits = logits[:, prompt_length - 1:-1]
            _, choice, masked, ready, tentative = prefix_proposals(
                active, logits, mask_id, commit_threshold, tentative_reveal)
            active.copy_(torch.where(ready | tentative, choice, active))
            visible = active != mask_id
            trace.append(dict(
                advance=int(ready.long().cumprod(1).sum()),
                masked=int(masked.sum()), revealed=int(visible.sum()),
                correct=int(((active == clean[:, prompt_length:]) & visible).sum()),
            ))
            if visible.all():
                break
        return noisy, trace
    finally:
        model.train(was_training)
