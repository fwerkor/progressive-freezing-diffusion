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
    """Generate only by iterative denoising; no AR model or verifier is used."""

    def __init__(self, model, width=8, floor=0.2, joint=0.2, edit_margin=0.15):
        self.model = model
        self.width = width
        self.floor = floor
        self.joint = joint
        self.edit_margin = edit_margin
        self.stats = DiffusionStats()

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
        started = time.perf_counter()
        while committed < ids.shape[1]:
            positions = torch.arange(committed - 1, committed - 1 + width, device=ids.device)
            current = ids[:, positions]
            position_ids = positions[None]
            keys = torch.arange(ids.shape[1], device=ids.device)
            allow = keys[None] <= (committed - 1 + width - 1)
            bias = torch.zeros((1, 1, width, ids.shape[1]), device=ids.device, dtype=self.model.dtype)
            bias = bias.masked_fill(~allow[None, None], -torch.inf)
            logits = self.model(
                input_ids=current,
                attention_mask=bias,
                position_ids=position_ids,
                use_cache=False,
            ).logits.float()
            confidence, choice = logits.softmax(-1).max(-1)
            visible = current != mask_id
            old_logit = logits.gather(-1, current.clamp_max(mask_id - 1).unsqueeze(-1)).squeeze(-1)
            margin = logits.amax(-1) - old_logit
            revise = visible & (margin > self.edit_margin * ages[:, positions].float())
            fill = (~visible) & ((confidence >= self.floor) | (torch.arange(width, device=ids.device) == 0)[None])
            update = revise | fill
            new = torch.where(update, choice, current)
            self.stats.edits += int(revise.sum())
            ages[:, positions] = torch.where(new == mask_id, 0, torch.where(new == current, ages[:, positions] + 1, 1))
            ids[:, positions] = new
            joint = torch.where(torch.arange(width, device=ids.device) == 0, 1.0, confidence).cumprod(1)
            valid = (torch.arange(width, device=ids.device) == 0)[None] | ((new == choice) & (joint >= self.joint))
            advance = int(valid.long().cumprod(1).sum())
            committed += min(advance, ids.shape[1] - committed)
            self.stats.denoising_calls += 1
            if self.stats.denoising_calls > max_new_tokens * 4:
                raise RuntimeError("diffusion frontier failed to advance")
        torch.cuda.synchronize()
        self.stats.seconds += time.perf_counter() - started
        return ids
