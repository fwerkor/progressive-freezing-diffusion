"""Prefix-safe cached inference. Each step calls only the converted denoiser."""

import torch
from transformers import DynamicCache
from core import W, mask_id


def window(model, prefix, z, cache=None):
    # Keep exactly the states preceding the last clean anchor. A newly
    # committed run enters the clean cache during the NEXT denoising pass.
    n = prefix.size(1) - 1
    past = cache.get_seq_length() if cache is not None else 0
    assert past <= n
    x = torch.cat([prefix[:, past:], z[:, :-1]], 1)
    k = torch.arange(n + W, device=x.device)
    q = k[past:, None]
    allow = (q >= n) | (k[None, :] <= q)
    bias = torch.zeros_like(allow, dtype=model.dtype).masked_fill_(~allow, -torch.inf)
    out = model(
        x,
        attention_mask=bias[None, None],
        past_key_values=cache,
        use_cache=cache is not None,
        logits_to_keep=W,
    )
    if cache is not None:
        # Transformers >=5.27 crops by number of removed tokens, not absolute
        # length. Preserve the PFD invariant that only immutable prefix states
        # survive; tentative window states are discarded after every pass.
        current_length = cache.get_seq_length()
        cache.crop(n - current_length)
    return out.logits[:, :, : mask_id(model)].float()


def ar(model, prefix, cache=None):
    start = 0 if cache is None else cache.get_seq_length()
    o = model(
        prefix[:, start:], past_key_values=cache, use_cache=cache is not None, logits_to_keep=1
    )
    return o.logits[:, -1:, : mask_id(model)].float()


@torch.inference_mode()
def decode(model, prompt, count, mode, threshold=0.55, use_cache=True, window_unique=False, reject_last=False):
    m = mask_id(model)
    cache = DynamicCache() if use_cache else None
    prefix = prompt
    old = prompt.new_full((1, W), m)
    age = torch.zeros_like(old)
    calls = edits = 0
    positions = torch.arange(W, device=prompt.device)[None]
    total = 0
    while total < count:
        calls += 1
        if calls > max(128, count * 16):
            raise RuntimeError("pure diffusion failed to resolve a tentative window")
        if mode == "ar":
            emitted = ar(model, prefix, cache).argmax(-1)
        else:
            logits = window(model, prefix, old, cache)
            prob = logits.softmax(-1)
            conf, choice = prob.max(-1)
            if mode.startswith("block"):
                # Eight positions, fixed number of updates per non-overlapping block.
                stride = int(mode[5:])
                assert W % stride == 0
                ix = conf.masked_fill(old != m, -1).topk(stride, 1).indices
                old.scatter_(1, ix, choice.gather(1, ix))
                if calls % (W // stride):
                    continue
                emitted = old
                old = torch.full_like(old, m)
            else:
                assert mode in ("rolling", "age", "fixed", "single", "ratio", "eager")
                visible = old != m
                # Replacing an old draft requires more evidence than filling a hole.
                min_conf = (
                    0.35 if mode == "fixed" else 0.25 + 0.50 * age.float() / (age.float() + 1)
                )
                revise = visible & (choice != old) & (conf >= min_conf)
                if mode in ("rolling", "single"):
                    revise.zero_()
                fill = (~visible) & ((conf >= threshold * 0.45) | (positions == 0))
                if mode in ("ratio", "eager"):
                    # The first token must be emitted. Do not count its
                    # uncertainty against the extra positions a second time.
                    previous = logits.gather(-1, old.clamp_max(m - 1).unsqueeze(-1)).squeeze(-1)
                    margin = logits.amax(-1) - previous
                    revise = visible & (margin > 0.15 * age.float())
                    fill = (~visible) & ((conf >= 0.06) | (positions == 0))
                new = torch.where(revise | fill, choice, old)
                if window_unique:
                    fresh = (revise | fill) & ~visible
                    same = new[:, :, None] == new[:, None, :]
                    earlier = torch.ones(
                        (W, W), dtype=torch.bool, device=new.device
                    ).tril(-1)
                    duplicate = (same & fresh[:, None, :] & earlier[None]).any(-1)
                    new = torch.where(fresh & duplicate, m, new)
                if reject_last and prefix.shape[1] > 0:
                    # A newly proposed token identical to the last frozen
                    # token would otherwise repeat across adjacent windows.
                    # Remask only new candidates; never alter the clean prefix.
                    new = torch.where(
                        (revise | fill) & (new == prefix[:, -1:]), m, new
                    )
                ready = (new == choice) & (conf >= threshold)
                # Never commit right of a hole. Always advance the first position.
                if mode in ("ratio", "eager"):
                    ready[:, 0] = True
                    if mode == "ratio":
                        ready &= torch.where(positions == 0, 1.0, conf).cumprod(1) >= threshold
                k = 1 if mode == "single" else max(1, int(ready.long().cumprod(1).sum()))
                # Never freeze an unresolved mask, even when the sampler has
                # a forced-progress rule. A rejected first candidate needs
                # another denoising pass instead of emitting <|pfd_mask|>.
                if new[0, 0].item() == m:
                    continue
                k = min(k, count - total)
                edits += int(revise.sum())
                emitted = new[:, :k]
                age = torch.where(new == m, 0, torch.where(new == old, age + 1, 1))
                old = torch.cat([new[:, k:], old.new_full((1, k), m)], 1)
                age = torch.cat([age[:, k:], age.new_zeros((1, k))], 1)
        emitted = emitted[:, : count - total]
        prefix = torch.cat([prefix, emitted], 1)
        total += emitted.size(1)
    return prefix[:, prompt.size(1) :], calls, edits
