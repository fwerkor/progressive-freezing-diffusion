"""Pure diffusion rolling-window generation with progressive prefix freezing."""

import time
from dataclasses import dataclass

import torch


@dataclass
class DiffusionStats:
    denoising_calls: int = 0
    edits: int = 0
    seconds: float = 0.0


class RollingDiffusion:
    """Iterative denoising only; this class has no AR generation or verifier."""

    def __init__(self, model, width=8, floor=0.2, joint=0.2, edit_margin=0.15, shift=None, force_first=True, repeat_penalty=0.0, window_unique=False):
        self.model = model
        self.width = width
        self.floor = floor
        self.joint = joint
        self.edit_margin = edit_margin
        configured_shift = getattr(model.config, "pfd_shift", False)
        self.shift = bool(configured_shift if shift is None else shift)
        self.force_first = force_first
        self.repeat_penalty = repeat_penalty
        self.window_unique = window_unique
        self.stats = DiffusionStats()

    def attention_bias(self, length, committed, device):
        """Causal frozen context, bidirectional tentative window, no future leakage."""
        q = torch.arange(length, device=device)
        start = committed - int(self.shift)
        stop = min(length, start + self.width)
        clean_key = q[None, :] < start
        query_window = (q[:, None] >= start) & (q[:, None] < stop)
        key_window = (q[None, :] >= start) & (q[None, :] < stop)
        # Match packed training exactly: clean queries are causal; a noisy
        # query sees clean keys strictly before its anchor and its own noisy
        # block, but no clean target from that block.
        allow = (q[:, None] < start) & (q[None, :] <= q[:, None])
        allow |= query_window & (clean_key | key_window)
        bias = torch.zeros((length, length), device=device, dtype=self.model.dtype)
        return bias.masked_fill(~allow, -torch.inf)[None, None]

    @torch.inference_mode()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int):
        if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] < 1:
            raise ValueError("prompt must have shape [1, length>=1]")
        mask_id = self.model.config.mask_token_id
        width = self.width
        ids = torch.full((1, prompt.shape[1] + max_new_tokens), mask_id, device=prompt.device, dtype=torch.long)
        ids[:, : prompt.shape[1]] = prompt
        ages = torch.zeros_like(ids)
        committed = prompt.shape[1]
        calls = 0
        started = time.perf_counter()
        while committed < ids.shape[1]:
            start = committed - int(self.shift)
            positions = torch.arange(start, min(start + width, ids.shape[1]), device=ids.device)
            current = ids[:, positions]
            embedding = getattr(self.model, "pfd_mask_embedding", None)
            model_inputs = {"input_ids": ids}
            position_ids = torch.arange(ids.shape[1], device=ids.device)[None]
            if embedding is not None:
                model_inputs = {"inputs_embeds": embedding(ids, position_ids)}
            logits = self.model(
                **model_inputs,
                attention_mask=self.attention_bias(ids.shape[1], committed, ids.device),
                position_ids=position_ids,
                use_cache=False,
            ).logits[:, -len(positions) :].float()
            if self.repeat_penalty > 0:
                # Pure-diffusion anti-degeneration: discourage tokens already
                # overrepresented in the tentative/frozen local context.
                recent = ids[:, max(0, committed - 32) : committed]
                for token in recent.unique():
                    count = (recent == token).sum()
                    if count >= 2:
                        logits[..., token] -= self.repeat_penalty * count.float().log()
            confidence, choice = logits.softmax(-1).max(-1)
            visible = current != mask_id
            old_logit = logits.gather(-1, current.clamp_max(mask_id - 1).unsqueeze(-1)).squeeze(-1)
            margin = logits.amax(-1) - old_logit
            # Frozen positions are never revised. Only tentative visible
            # tokens may be revised; mask positions remain eligible for fill.
            revise = visible & (margin > self.edit_margin * ages[:, positions].float())
            offset = torch.arange(len(positions), device=ids.device)[None]
            first = committed
            # Shifted models keep one immutable anchor; no-shift queries start
            # at the first uncommitted target, exactly as in packed training.
            revise &= positions[None] >= first + int(self.shift)
            fill = (~visible) & ((confidence >= self.floor) | (self.force_first & (positions[None] == first)))
            update = (revise | fill) & (positions[None] >= first)
            new = torch.where(update, choice, current)
            if self.window_unique:
                # A repeated proposal in one denoising pass is not independent
                # evidence. Keep only its leftmost *new* candidate and remask
                # later duplicates for another denoising pass.
                fresh = update & ~visible & (positions[None] >= first)
                new, _ = remask_duplicate_proposals(new, mask_id, fresh)
            self.stats.edits += int(revise.sum())
            ages[:, positions] = torch.where(new == mask_id, 0, torch.where(new == current, ages[:, positions] + 1, 1))
            ids[:, positions] = new
            # Commit a contiguous high-confidence prefix, not the product of
            # all eight independent confidences. Later positions stay masked
            # and receive another denoising pass with more clean context.
            joint = confidence
            valid = (new == choice) & (joint >= self.joint)
            valid |= (positions[None] == first) & self.force_first
            advance = int(valid.long().cumprod(1).sum()) - int(self.shift)
            if advance == 0 and not self.force_first:
                # Make progress by allowing one additional denoising pass;
                # do not commit an uncertain token merely to advance.
                committed = committed
            else:
                committed += max(1, min(advance, ids.shape[1] - committed))
            calls += 1
            self.stats.denoising_calls += 1
            if calls > max_new_tokens * 16:
                raise RuntimeError("diffusion frontier failed to advance")
        torch.cuda.synchronize()
        self.stats.seconds += time.perf_counter() - started
        return ids


def remask_duplicate_proposals(tokens: torch.Tensor, mask_id: int, eligible=None):
    """Keep only the leftmost occurrence of each eligible proposed token."""
    if eligible is None:
        eligible = torch.ones_like(tokens, dtype=torch.bool)
    same = tokens[:, :, None] == tokens[:, None, :]
    earlier = torch.ones(
        (tokens.shape[1], tokens.shape[1]), dtype=torch.bool, device=tokens.device
    ).tril(-1)
    duplicate = (same & eligible[:, None, :] & earlier[None]).any(-1)
    return torch.where(eligible & duplicate, mask_id, tokens), eligible & duplicate
