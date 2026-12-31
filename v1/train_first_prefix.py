"""Optimize native-unrevealed first-forward prefix candidates.

The target is the final token of the same diffusion model's native trajectory.
Only the contiguous prefix beyond native's own reveal is upweighted; there is
no AR target, generation-time verifier, or token-by-token fallback.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_batch_joint import make_window


@torch.no_grad()
def native_teacher(teacher, row, block_size, args):
    sample = make_window(row, block_size, args.window, args.context, args.mask_id, 'cuda')
    if sample is None:
        return None
    noisy, block_start, start, end = sample
    past = None
    if block_start:
        past = teacher(input_ids=noisy[:, :block_start], use_cache=True,
                       update_past_key_values=True, block_size=block_size).past_key_values
    block = noisy[:, block_start:]
    local_start, local_end = start - block_start, end - block_start
    window = block[:, local_start:local_end].clone()
    first_logits = None
    native_reveal = None
    block_past = None
    for _ in range(64):
        masked = window == args.mask_id
        if not masked.any():
            break
        cached = block_past is not None and window[0, 0] != args.mask_id
        if cached:
            logits = teacher(
                input_ids=window, use_cache=True, past_key_values=past,
                update_past_key_values=False, use_block_cache=True,
                block_past_key_values=block_past,
                replace_position=local_start).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
        else:
            output = teacher(
                input_ids=block, use_cache=True, past_key_values=past,
                update_past_key_values=False, use_block_cache=True)
            logits = output.logits
            block_past = output.block_past_key_values
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            logits = logits[:, local_start:local_end]
        confidence, choice = logits.softmax(-1).max(-1)
        ready = masked & (confidence > args.teacher_threshold)
        best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
        ready.scatter_(1, best, True)
        if first_logits is None:
            first_logits = logits
            native_reveal = ready.clone()
        window.copy_(torch.where(ready, choice, window))
    else:
        raise RuntimeError('native teacher did not converge')
    return dict(
        block=block.cpu(), start=local_start, end=local_end,
        target=window[0].cpu(), first_logits=first_logits.cpu(),
        native_reveal=native_reveal[0].cpu(),
        first_masked=torch.ones_like(window[0], dtype=torch.bool).cpu(),
    )


def forward(model, sample, block_size):
    block = sample['block'].cuda()
    start, end = sample['start'], sample['end']
    past = None
    # This trainer focuses on the native first forward within the sampled
    # block. The clean preceding blocks are part of the fixed input window,
    # not future targets or an AR verifier.
    aligned = start // block_size * block_size
    if aligned:
        past = model(input_ids=block[:, :aligned], use_cache=True,
                     update_past_key_values=True, block_size=block_size).past_key_values
    logits = model(input_ids=block[:, aligned:], use_cache=True,
                   past_key_values=past, update_past_key_values=False,
                   block_size=block_size).logits
    logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
    return logits[:, start - aligned:end - aligned]


def extra_prefix(sample, logits, mask_id):
    confidence, choice = logits.softmax(-1).max(-1)
    native = sample['native_reveal'].to(logits.device)[None]
    # Reproduce the decoder's masked-position prefix before adding native's
    # own reveals. The native mask is not a substitute for the masked input.
    masked = sample['first_masked'].to(logits.device)[None]
    prefix = (masked & (confidence >= .5)).long().cumprod(1).bool()
    ready = native | prefix
    extra = ready & ~native
    return extra, choice, confidence


@torch.no_grad()
def evaluate(model, samples, block_size, mask_id, stage):
    records = []
    for sample in samples:
        logits = forward(model, sample, block_size)
        extra, choice, confidence = extra_prefix(sample, logits, mask_id)
        target = sample['target'].cuda()[None]
        records.append(dict(
            native_reveal=int(sample['native_reveal'].sum()),
            extra=int(extra.sum()),
            correct=int((extra & (choice == target)).sum()),
            prefix=int((choice == target).long().cumprod(1).sum()),
            exact=int((choice == target).all()),
        ))
    print(json.dumps(dict(
        stage=stage, windows=len(records),
        native_reveals=sum(row['native_reveal'] for row in records),
        extra_candidates=sum(row['extra'] for row in records),
        correct_extra=sum(row['correct'] for row in records),
        exact_extra=sum(row['extra'] == row['correct'] for row in records),
        correct_prefix=sum(row['prefix'] for row in records) / len(records),
        exact_windows=sum(row['exact'] for row in records),
    )), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--holdout', type=int, default=64)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--extra-weight', type=float, default=8.0)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--teacher-threshold', type=float, default=.9)
    parser.add_argument('--log-every', type=int, default=25)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    heldout = [sample for row in rows[-args.holdout:]
               if (sample := native_teacher(teacher, row, block_size, args)) is not None]
    if not heldout:
        raise ValueError('no valid held-out windows')
    evaluate(model, heldout, block_size, args.mask_id, 'initial')
    training_rows = rows[:-args.holdout]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    cursor = 0
    for step in range(1, args.steps + 1):
        samples = []
        for _ in range(len(training_rows)):
            row = training_rows[cursor % len(training_rows)]
            cursor += 1
            sample = native_teacher(teacher, row, block_size, args)
            if sample is not None:
                samples.append(sample)
            if len(samples) == args.batch:
                break
        if len(samples) != args.batch:
            raise ValueError('not enough valid windows')
        optimizer.zero_grad(set_to_none=True)
        for sample in samples:
            logits = forward(model, sample, block_size).float()
            target = sample['target'].cuda()[None]
            extra, _, _ = extra_prefix(sample, logits, args.mask_id)
            losses = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), target.flatten(), reduction='none').view_as(target)
            weights = torch.ones_like(losses) + args.extra_weight * extra
            loss = (losses * weights).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {step}')
            (loss / len(samples)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item())), flush=True)
            evaluate(model, heldout, block_size, args.mask_id, f'step-{step}')
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / 'training.json').write_text(
        json.dumps(vars(args), default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
