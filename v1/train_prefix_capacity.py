"""Train joint future prediction with an explicit contiguous-prefix objective.

The native diffusion model supplies offline targets. No AR model or generated
future token is used as a target, and no verifier is added to generation.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_batch_joint import evaluate, make_window, score_batch, teacher_sample


def prefix_score_batch(model, samples, block_size, mask_id, prefix_weight):
    """Apply the same whole-window native targets with ordered prefix weights."""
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
    losses = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), reduction='none').view_as(targets)
    # Emphasize future positions that must be predicted before native would
    # reveal them. All positions remain supervised, so this is not an AR loss.
    weights = torch.linspace(1.0, prefix_weight, targets.shape[1], device=targets.device)
    loss = (losses * weights).sum() / weights.sum() / targets.shape[0]
    return loss, logits.argmax(-1) == targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--holdout', type=int, default=64)
    parser.add_argument('--log-every', type=int, default=25)
    parser.add_argument('--prefix-weight', type=float, default=3.0)
    parser.add_argument('--teacher-threshold', type=float, default=.9)
    args = parser.parse_args()
    if args.prefix_weight < 1:
        parser.error('prefix weight must be >= 1')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    if args.holdout >= len(rows):
        parser.error('holdout must be smaller than dataset')
    heldout = [sample for row in rows[-args.holdout:]
               if (sample := teacher_sample(teacher, row, block_size, args)) is not None]
    if not heldout:
        raise ValueError('no valid held-out windows')
    evaluate(model, heldout, block_size, args, 'initial')
    training_rows = rows[:-args.holdout]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    cursor = 0
    for step in range(1, args.steps + 1):
        samples = []
        for _ in range(len(training_rows)):
            row = training_rows[cursor % len(training_rows)]
            cursor += 1
            sample = teacher_sample(teacher, row, block_size, args)
            if sample is not None:
                samples.append(sample)
            if len(samples) == args.batch:
                break
        if len(samples) != args.batch:
            raise ValueError('not enough valid windows')
        optimizer.zero_grad(set_to_none=True)
        loss, correct = prefix_score_batch(
            model, samples, block_size, args.mask_id, args.prefix_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item())), flush=True)
            evaluate(model, heldout, block_size, args, f'step-{step}')
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / 'training.json').write_text(
        json.dumps(vars(args), default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
