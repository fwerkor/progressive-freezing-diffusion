"""Train a diffusion block to revise tentative prefixes without an AR verifier."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


@torch.no_grad()
def revision_state(model, clean, mask_id, threshold=0.5):
    """Build a model-generated tentative prefix and a masked continuation."""
    was_training = model.training
    model.eval()
    noisy = clean.clone()
    noisy[:, 1:] = mask_id
    for _ in range(3):
        logits = model(noisy, use_cache=False).logits
        logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        confidence, choice = logits.softmax(-1).max(-1)
        masked = noisy == mask_id
        ready = masked & (confidence >= threshold)
        best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
        ready.scatter_(1, best, True)
        noisy = torch.where(ready, choice, noisy)
    model.train(was_training)
    return noisy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=20)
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
        noisy = revision_state(model, block, args.mask_id)
        masked = noisy == args.mask_id
        if not masked.any():
            continue
        packed, labels = explicit_packed(
            block, masked, masked, mask_id=args.mask_id)
        # Keep the tentative prefix as context, but never supervise it as a
        # target. The model must learn the continuation despite draft errors.
        packed[:1, :args.block] = noisy
        optimizer.zero_grad(set_to_none=True)
        loss, logits = native_loss(model, packed, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            pred = logits[:, :-1].argmax(-1)
            target = labels[:, 1:]
            valid = target != -100
            acc = ((pred == target) & valid).sum() / valid.sum().clamp_min(1)
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=acc.item(), masked=int(masked.sum()))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
