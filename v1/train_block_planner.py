"""Train a bidirectional block planner on native diffusion trajectories."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.block_planner import BlockPlanner
from v1.subblock_conservative import denoise_conservative


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=100)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    planner = BlockPlanner(model.config.hidden_size, model.config.vocab_size,
                           block=args.window).cuda()
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(planner.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        row = rows[step % len(rows)]
        ids = torch.tensor(row['ids'], device='cuda')
        supervised = torch.tensor(row['supervised'], device='cuda')
        if not supervised.any():
            continue
        start = int(supervised.nonzero()[0])
        block_start = start - start % args.window
        begin = max(0, block_start - args.context)
        clean = ids[begin:block_start + args.window][None]
        noisy = clean.clone()
        noisy[:, -args.window + 1:] = args.mask_id
        with torch.no_grad():
            teacher, _, _ = denoise_conservative(
                model, noisy, None, args.mask_id,
                small_block_size=args.window,
                prompt_length=clean.shape[1] - args.window + 1,
                active_end=clean.shape[1], max_steps=32)
            out = model.model(input_ids=noisy, use_cache=False)
            hidden = out.last_hidden_state[:, -args.window:]
        labels = teacher[:, -args.window:].clone()
        labels[:, :1] = -100
        loss, logits = planner(hidden, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            pred = logits.argmax(-1)
            valid = labels != -100
            acc = ((pred == labels) & valid).sum() / valid.sum().clamp_min(1)
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=acc.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(planner.state_dict(), args.output / 'planner.pt')


if __name__ == '__main__':
    main()
