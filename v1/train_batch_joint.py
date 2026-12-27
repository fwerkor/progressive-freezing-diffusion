"""Batch joint block training for parallel masked suffix prediction."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.subblock_conservative import denoise_conservative


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=100)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        packed_rows = []
        for index in range(args.batch):
            row = rows[(step * args.batch + index) % len(rows)]
            ids = torch.tensor(row['ids'], device='cuda')
            supervised = torch.tensor(row['supervised'], device='cuda')
            if not supervised.any():
                continue
            start = int(supervised.nonzero()[0])
            block_start = start - start % args.window
            if start < args.window - 1:
                continue
            begin = max(0, block_start - args.context)
            clean = ids[begin:block_start + args.window][None]
            if clean.shape[1] < args.window:
                continue
            noisy = clean.clone()
            noisy[:, -args.window + 1:] = args.mask_id
            with torch.no_grad():
                teacher, _, _ = denoise_conservative(
                    teacher_model, noisy, None, args.mask_id,
                    small_block_size=args.window,
                    prompt_length=clean.shape[1] - args.window + 1,
                    active_end=clean.shape[1], max_steps=32)
            packed_rows.append((noisy, teacher))
        if not packed_rows:
            continue
        # Use a fixed context length so the batch is a real joint batch, not
        # an average of unrelated loss values.
        max_length = max(noisy.shape[1] for noisy, _ in packed_rows)
        noisy_batch = torch.full((len(packed_rows), max_length), args.mask_id,
                                 device='cuda', dtype=torch.long)
        teacher_batch = torch.full_like(noisy_batch, -100)
        for i, (noisy, teacher) in enumerate(packed_rows):
            length = noisy.shape[1]
            noisy_batch[i, :length] = noisy[0]
            teacher_batch[i, :length] = teacher[0]
        was_training = model.training
        model.eval()
        out = model.model(input_ids=noisy_batch, use_cache=False)
        model.train(was_training)
        logits = model.lm_head(out.last_hidden_state)
        labels = teacher_batch.clone()
        labels[:, :labels.shape[1] - args.window + 1] = -100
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
                                  accuracy=acc.item(), batch=len(packed_rows))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
