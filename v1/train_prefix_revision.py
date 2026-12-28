"""Train native diffusion on stable-prefix revision states without AR verification."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


@torch.no_grad()
def stable_prefix_state(model, clean, mask_id, threshold=0.9, age_target=2):
    """Collect a revisable prefix state using only model predictions."""
    was_training = model.training
    model.eval()
    noisy = torch.full_like(clean, mask_id)
    age = torch.zeros_like(clean)
    for _ in range(4):
        logits = model(noisy, use_cache=False).logits
        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        confidence, choice = logits.softmax(-1).max(-1)
        masked = noisy == mask_id
        same = (noisy != mask_id) & (choice == noisy)
        age = torch.where(same, age + 1, 0)
        age = torch.where(masked, 0, age)
        stable = (age >= age_target) & (confidence >= threshold)
        # Reveal a candidate for conditioning, but do not freeze the prefix.
        best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
        reveal = torch.zeros_like(masked)
        reveal.scatter_(1, best, True)
        reveal &= masked
        noisy = torch.where(reveal, choice, noisy)
    model.train(was_training)
    return noisy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=10)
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
        if block.shape[1] != args.block:
            continue
        noisy = stable_prefix_state(model, block, args.mask_id)
        masked = noisy == args.mask_id
        if not masked.any():
            continue
        packed, labels = explicit_packed(
            block, masked, masked, mask_id=args.mask_id)
        packed[:1, :args.block] = noisy
        optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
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
