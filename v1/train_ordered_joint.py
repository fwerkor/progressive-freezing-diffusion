"""Ordered joint loss for masked block continuations, without AR decoding."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def ordered_joint_loss(model, clean, masked, mask_id, weight=2.0):
    """Weight a contiguous masked suffix more strongly than isolated masks."""
    packed, labels = explicit_packed(
        clean, masked[None], masked[None], mask_id=mask_id)
    out = model.model(input_ids=packed, labels=labels, use_cache=False)
    hidden = out.last_hidden_state[:, : packed.shape[1] // 2]
    logits = model.lm_head(hidden)
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    losses = torch.nn.functional.cross_entropy(
        shift_logits.flatten(0, 1), shift_labels.flatten(),
        ignore_index=-100, reduction='none').view_as(shift_labels)
    valid = shift_labels != -100
    positions = torch.arange(masked.shape[1], device=masked.device)
    # Later positions in a masked suffix are exactly the failure mode of
    # multi-token prefix proposals. No clean target is used by the sampler.
    order = positions[None, :] / max(1, masked.shape[1] - 1)
    weights = 1.0 + weight * order
    return (losses * weights * valid).sum() / (weights * valid).sum().clamp_min(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=5)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        row = rows[step % len(rows)]
        clean = torch.tensor(row['ids'], device='cuda')[None]
        supervised = torch.tensor(row['supervised'], device='cuda')
        if not supervised.any():
            continue
        start = int(supervised.nonzero()[0])
        prefix = start % args.block
        block = clean[:, start - prefix:start - prefix + args.block]
        masked = torch.zeros(args.block, dtype=torch.bool, device='cuda')
        masked[prefix + 1:] = True
        masked &= torch.ones(args.block, dtype=torch.bool, device='cuda')
        loss = ordered_joint_loss(model, block, masked, args.mask_id)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  masked=int(masked.sum()))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
