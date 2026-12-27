"""Batch joint block training for parallel masked suffix prediction."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.subblock_conservative import denoise_conservative


def make_window(row, block_size, window, context, mask_id, device):
    ids = torch.as_tensor(row['ids'])
    supervised = torch.as_tensor(row['supervised'], dtype=torch.bool)
    if ids.ndim != 1 or supervised.shape != ids.shape:
        raise ValueError('window ids and supervision must be aligned 1-D tensors')
    indices = supervised.nonzero().flatten()
    if not len(indices):
        return None
    start = max(0, (int(indices[0]) + window - 2) // window * window) + 1
    end = start + window - 1
    if end > len(supervised) or not supervised[torch.arange(start, end)].all():
        return None
    block_start = start // block_size * block_size
    begin = max(0, block_start - context // block_size * block_size)
    prefix = torch.as_tensor(row['ids'][begin:start], device=device, dtype=torch.long)[None]
    if (prefix == mask_id).any():
        return None
    noisy = torch.full((1, block_start - begin + block_size), mask_id,
                       device=device, dtype=torch.long)
    noisy[:, :prefix.shape[1]] = prefix
    return noisy, block_start - begin, start - begin, end - begin


@torch.no_grad()
def teacher_sample(teacher, row, block_size, args):
    sample = make_window(row, block_size, args.window, args.context, args.mask_id, 'cuda')
    if sample is None:
        return None
    noisy, block_start, start, end = sample
    past = None
    if block_start:
        past = teacher(input_ids=noisy[:, :block_start], use_cache=True,
                       update_past_key_values=True, block_size=block_size).past_key_values
    target, _, _ = denoise_conservative(
        teacher, noisy[:, block_start:], past, args.mask_id,
        small_block_size=args.window, prompt_length=start - block_start,
        active_end=end - block_start, threshold=args.teacher_threshold)
    return noisy[0].cpu(), start, target[0, start - block_start:end - block_start].cpu()


def score_batch(model, samples, block_size, mask_id):
    length = max(sample[0].numel() for sample in samples)
    noisy = torch.full((len(samples), length), mask_id, dtype=torch.long)
    positions, targets = [], []
    for index, (tokens, start, target) in enumerate(samples):
        noisy[index, :tokens.numel()] = tokens
        positions.append(torch.arange(start - 1, start - 1 + target.numel()))
        targets.append(target)
    hidden = model.model(input_ids=noisy.cuda(), use_cache=False,
                         block_size=block_size).last_hidden_state
    logits = model.lm_head(hidden[torch.arange(len(samples), device=hidden.device)[:, None],
                                  torch.stack(positions).to(hidden.device)]).float()
    targets = torch.stack(targets).to(logits.device)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
    return loss, logits.argmax(-1) == targets


@torch.no_grad()
def evaluate(model, samples, block_size, args, stage):
    results = [score_batch(model, samples[index:index + args.batch], block_size, args.mask_id)[1]
               for index in range(0, len(samples), args.batch)]
    correct = torch.cat(results)
    print(json.dumps(dict(stage=stage, windows=len(samples), token_accuracy=correct.float().mean().item(),
                          exact_windows=int(correct.all(dim=1).sum()),
                          correct_prefix=correct.long().cumprod(1).sum(1).float().mean().item())), flush=True)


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
    p.add_argument('--holdout', type=int, default=128)
    p.add_argument('--teacher-threshold', type=float, default=.9)
    args = p.parse_args()
    if min(args.batch, args.steps, args.holdout) < 1 or args.context < 0:
        p.error('batch, steps, and holdout must be positive and context nonnegative')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher_model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    if not 2 <= args.window <= block_size or block_size % args.window:
        p.error('window must be at least 2 and divide the native block size')
    if args.holdout >= len(rows):
        p.error('holdout must be smaller than the dataset')
    training_rows = rows[:-args.holdout]
    heldout = [sample for row in rows[-args.holdout:]
               if (sample := teacher_sample(teacher_model, row, block_size, args)) is not None]
    if not heldout:
        raise ValueError('no valid held-out windows')
    evaluate(model, heldout, block_size, args, 'initial')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    cursor = 0
    for step in range(1, args.steps + 1):
        samples = []
        for _ in range(len(training_rows)):
            row = training_rows[cursor % len(training_rows)]
            cursor += 1
            sample = teacher_sample(teacher_model, row, block_size, args)
            if sample is not None:
                samples.append(sample)
            if len(samples) == args.batch:
                break
        if len(samples) != args.batch:
            raise ValueError('not enough valid training windows to form a batch')
        optimizer.zero_grad(set_to_none=True)
        loss, correct = score_batch(model, samples, block_size, args.mask_id)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=correct.float().mean().item(),
                                  exact_windows=int(correct.all(dim=1).sum()),
                                  batch=len(samples))), flush=True)
    evaluate(model, heldout, block_size, args, 'final')
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
