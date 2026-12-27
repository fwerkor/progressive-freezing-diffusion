"""Distill a diffusion model's own multi-token skip trajectory."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.subblock_multi import denoise_multi


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--max-reveal', type=int, default=4)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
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
            teacher, _, _ = denoise_multi(
                teacher_model, noisy, None, args.mask_id,
                small_block_size=args.window,
                prompt_length=clean.shape[1] - args.window + 1,
                active_end=clean.shape[1], threshold=.9, max_steps=32,
                max_reveal=args.max_reveal)
        was_training = model.training
        model.eval()
        out = model.model(input_ids=noisy, use_cache=False)
        model.train(was_training)
        logits = model.lm_head(out.last_hidden_state)
        labels = teacher.clone()
        labels[:, :-args.window + 1] = -100
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten(),
            ignore_index=-100)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            pred = logits[:, :-1].argmax(-1)
            target = labels[:, 1:]
            valid = target != -100
            acc = ((pred == target) & valid).sum() / valid.sum().clamp_min(1)
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=acc.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
