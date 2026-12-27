"""Pure diffusion same-position masked-token prediction for block modeling."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def same_position_loss(model, clean, masked, mask_id):
    noisy = clean.clone()
    noisy[masked] = mask_id
    packed = torch.cat((noisy, clean), dim=1)
    out = model.model(input_ids=packed, labels=clean, use_cache=False)
    logits = model.lm_head(out.last_hidden_state[:, :clean.shape[1]])
    labels = clean.clone()
    labels[~masked] = -100
    return torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100)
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
        masked = torch.zeros(args.block, dtype=torch.bool, device='cuda')
        masked[prefix:] = True
        if not masked.any():
            continue
        loss = same_position_loss(model, block, masked[None], args.mask_id)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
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
