"""Train on native partially denoised sub-block trajectories.

The teacher is the same diffusion model. No AR verifier or target-derived
position labels are used: only the currently masked positions are supervised.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

from v1.subblock_conservative import denoise_conservative
from v1.train_batch_joint import make_window, score_batch


@torch.no_grad()
def trajectory_sample(teacher, row, block_size, args):
    sample = make_window(row, block_size, args.window, args.context, args.mask_id, 'cuda')
    if sample is None:
        return None
    noisy, block_start, start, end = sample
    past = None
    if block_start:
        past = teacher(input_ids=noisy[:, :block_start], use_cache=True,
                       update_past_key_values=True,
                       block_size=block_size).past_key_values
    traces = []
    target, _, _ = denoise_conservative(
        teacher, noisy[:, block_start:], past, args.mask_id,
        small_block_size=args.window, prompt_length=start - block_start,
        active_end=end - block_start, threshold=args.teacher_threshold,
        trace_hook=lambda event: traces.append(event))
    target = target[0, start - block_start:end - block_start].cpu()
    if not traces or args.trajectory_steps == 0:
        return noisy[0].cpu(), start, target
    event = traces[(row['ids'][0] + args.trajectory_steps) % len(traces)]
    partial = noisy.clone()
    partial[0, block_start + event['start']:block_start + event['start'] + args.window] = event['tokens'][0].cuda()
    return partial[0].cpu(), start, target


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--holdout', type=int, default=32)
    p.add_argument('--teacher-threshold', type=float, default=.9)
    p.add_argument('--trajectory-steps', type=int, default=0)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    heldout = [s for row in rows[-args.holdout:]
               if (s := trajectory_sample(teacher, row, block_size, args)) is not None]
    training_rows = rows[:-args.holdout]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    evaluate_args = SimpleNamespace(batch=args.batch, mask_id=args.mask_id)
    cursor = 0
    for step in range(1, args.steps + 1):
        samples = []
        for _ in range(len(training_rows)):
            row = training_rows[cursor % len(training_rows)]
            cursor += 1
            sample = trajectory_sample(teacher, row, block_size, args)
            if sample is not None:
                samples.append(sample)
            if len(samples) == args.batch:
                break
        if len(samples) != args.batch:
            raise ValueError('not enough valid windows')
        optimizer.zero_grad(set_to_none=True)
        loss, correct = score_batch(model, samples, block_size, args.mask_id)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            correct_holdout = [score_batch(model, heldout[i:i + args.batch], block_size, args.mask_id)[1]
                               for i in range(0, len(heldout), args.batch)]
            correct_holdout = torch.cat(correct_holdout)
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=correct_holdout.float().mean().item(),
                                  exact_windows=int(correct_holdout.all(1).sum()),
                                  correct_prefix=correct_holdout.long().cumprod(1).sum(1).float().mean().item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
