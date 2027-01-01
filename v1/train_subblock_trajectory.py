"""Train on actual partially denoised PFD sub-block trajectories.

The teacher is the same diffusion model. No AR verifier or target-derived
position labels are used: only currently masked positions are supervised.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.cache_isolation import clone_cache
from v1.subblock_conservative import denoise_conservative
from v1.subblock_prefix import denoise_subblock_prefix
from v1.trajectory_windows import supervised_window


def score_trajectory(model, sample, block_size, mask_id):
    """Run the exact next decoder forward for one recorded trajectory state.

    A sample is ``(working, target, state)``. ``working`` is the block-local
    state, including its prompt. ``state`` records either a full-block forward
    or the immutable past/block caches and window bounds for a cached forward.
    No clean token is read during the forward; targets are used only for loss.
    """
    working, target, state = sample
    was_training = model.training
    model.eval()
    device = model.device
    working = working.to(device).clone()
    state = state.copy()
    # Clone only when needed: cached decoder forwards mutate block cache.
    # Cloning also gives recorded states the same device as the live model.
    for key in ('past', 'block_past'):
        if state.get(key) is not None:
            state[key] = clone_cache(state[key], device=device)
    try:
        if state['next_cached']:
            window = working[:, state['start']:state['end']]
            logits = model(
                input_ids=window, use_cache=True,
                past_key_values=state['past'],
                update_past_key_values=False, use_block_cache=True,
                block_past_key_values=state['block_past'],
                replace_position=state['start'],
            ).logits
            # Match the official cached decoder: shift at every sub-block
            # boundary, including zero (the boundary seed uses a separate head).
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            start = 0
        else:
            cache_length = (state['past'].get_seq_length()
                            if state.get('past') is not None else 0)
            attention_mask = None
            if hasattr(model, 'model') and hasattr(model.model, 'eval_mask'):
                attention_mask = model.model.eval_mask(
                    working.shape[1], block_size, cache_length).to(device)
            logits = model(
                input_ids=working, use_cache=True,
                past_key_values=state['past'], update_past_key_values=False,
                use_block_cache=True, block_size=block_size,
                attention_mask=attention_mask,
            ).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            logits = logits[:, state['start']:state['end']]
            start = 0
        active = working[0, state['start']:state['end']] == mask_id
        if not active.any():
            raise ValueError('trajectory supervision requires a masked token')
        target = target.to(logits.device)
        if target.numel() != active.numel():
            raise ValueError(
                f'trajectory target length {target.numel()} does not match '
                f'active window {active.numel()}'
            )
        selected = logits[0, start:start + target.numel()][active].float()
        loss = torch.nn.functional.cross_entropy(selected, target[active])
        return loss, (selected.argmax(-1) == target[active]).detach().cpu()
    finally:
        model.train(was_training)


@torch.no_grad()
def trajectory_sample(teacher, row, block_size, args):
    window = supervised_window(
        row, block_size, args.window, args.context, args.mask_id, 'cuda',
        offset=getattr(args, 'window_offset', 0))
    if window is None:
        return None
    block = window['block']
    past = None
    if window['context_start'] < window['block_start']:
        past_length = window['block_start'] - window['context_start']
        past = teacher(input_ids=window['prefix'][:, :past_length],
                       use_cache=True, update_past_key_values=True,
                       block_size=block_size).past_key_values
    local_start = window['prompt_length']
    local_end = window['active_end']
    if getattr(args, 'target_source', 'native') == 'data':
        if args.trajectory_steps:
            raise ValueError(
                'source-data targets are only defined on clean source states; '
                'use native targets for actual generated trajectories'
            )
        target = window['ids'][window['start']:window['end']].cpu()
        if getattr(args, 'state_policy', 'first') == 'errors':
            raise ValueError(
                'source-data targets require an explicit aligned source window, '
                'not an error selected from a drifting generated trajectory'
            )
    else:
        target, _, _ = denoise_conservative(
            teacher, block, past, args.mask_id,
            small_block_size=args.window, prompt_length=local_start,
            active_end=local_end, threshold=args.teacher_threshold)
        target = target[0, local_start:local_end].cpu()
    if args.trajectory_steps == 0:
        working = block.clone()
        state = dict(next_cached=False, past=past,
                     start=local_start, end=local_end)
        return working.cpu(), target, state
    traces = []
    denoise_subblock_prefix(
        teacher, block, past, args.mask_id,
        small_block_size=args.window, prompt_length=local_start,
        active_end=local_end, threshold=args.teacher_threshold,
        commit_threshold=args.commit_threshold, stable_age=args.stable_age,
        trace_hook=traces.append, capture_states=True)
    candidates = []
    for recorded in traces:
        if recorded['start'] != local_start:
            continue
        # The trace hook records window views that later denoising mutates.
        # Snapshot the selected state before reading its visible tokens.
        event = recorded.copy()
        event['working'] = recorded['working'].clone()
        if 'tokens' in recorded:
            event['tokens'] = recorded['tokens'].clone()
        masked = event['working'][0, local_start:local_end] == args.mask_id
        if not masked.any():
            continue
        current = event['working'][0, local_start:local_end]
        if current.numel() != target.numel():
            continue
        native = target.to(current.device)
        has_error = bool(((current != args.mask_id) & (current != native)).any())
        if ((args.state_policy == 'first' and event['steps'] == args.trajectory_steps)
                or (args.state_policy == 'errors' and has_error)
                or args.state_policy == 'all'):
            candidates.append(event)
    if not candidates:
        return None
    index = (0 if args.state_policy == 'first' else
             (int(row['ids'][0]) + args.trajectory_steps) % len(candidates))
    event = candidates[index]
    state = dict(
        next_cached=event['next_cached'], past=past,
        block_past=event['block_past'], start=local_start, end=local_end,
        trajectory_step=event['steps'], advance=event['advance'],
    )
    return event['working'].cpu(), target, state


@torch.no_grad()
def evaluate(model, samples, block_size, args, stage):
    """Report one-step native agreement, not full-trajectory recovery."""
    total_loss = 0.0
    masked_count = 0
    masked_correct = 0
    revealed_count = 0
    revealed_correct = 0
    comparisons = []
    exact = []
    prefixes = []
    cached = 0
    for working, target, state in samples:
        loss, next_correct = score_trajectory(model, (working, target, state),
                                             block_size, args.mask_id)
        current = working[0, state['start']:state['end']]
        masked = current == args.mask_id
        full_next = torch.zeros_like(masked)
        full_next[masked] = next_correct
        comparison = torch.where(masked, full_next, current == target)
        total_loss += loss.item() * int(masked.sum())
        masked_count += int(masked.sum())
        masked_correct += int(next_correct.sum())
        revealed_count += int((~masked).sum())
        revealed_correct += int((current[~masked] == target[~masked]).sum())
        cached += int(state['next_cached'])
        comparisons.append(comparison)
        exact.append(comparison.all())
        prefixes.append(comparison.long().cumprod(0).sum().float())
    if not exact:
        raise ValueError('no valid windows to evaluate')
    exact = torch.stack(exact)
    print(json.dumps(dict(
        stage=stage, windows=len(samples), cached=cached,
        loss=total_loss / max(1, masked_count), masked=masked_count,
        masked_accuracy=masked_correct / max(1, masked_count),
        revealed=revealed_count,
        revealed_accuracy=(revealed_correct / revealed_count
                           if revealed_count else None),
        one_step_native_accuracy=torch.cat(comparisons).float().mean().item(),
        one_step_native_exact_windows=int(exact.sum()),
        one_step_native_exact_window_rate=exact.float().mean().item(),
        one_step_native_correct_prefix=torch.stack(prefixes).mean().item(),
    )), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-6)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--holdout', type=int, default=32)
    p.add_argument('--teacher-threshold', type=float, default=.9)
    p.add_argument('--target-source', choices=('native', 'data'), default='native',
                   help='native final reveals or original source tokens; both are diffusion-only supervision')
    p.add_argument('--trajectory-steps', type=int, default=0)
    p.add_argument('--state-policy', choices=('first', 'errors', 'all'), default='first')
    p.add_argument('--commit-threshold', type=float, default=.5)
    p.add_argument('--stable-age', type=int, default=0)
    args = p.parse_args()
    if min(args.steps, args.batch, args.holdout) < 1 or args.trajectory_steps < 0:
        p.error('steps, batch, and holdout must be positive; trajectory steps nonnegative')
    if args.state_policy != 'first' and args.trajectory_steps < 1:
        p.error('partial trajectory policies require trajectory steps >= 1')
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    if not 2 <= args.window <= block_size or block_size % args.window:
        p.error('window must be at least 2 and divide the native block size')
    if args.holdout >= len(rows):
        p.error('holdout must be smaller than the dataset')
    heldout = [sample for row in rows[-args.holdout:]
               if (sample := trajectory_sample(teacher, row, block_size, args)) is not None]
    training_rows = rows[:-args.holdout]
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
            sample = trajectory_sample(teacher, row, block_size, args)
            if sample is not None:
                samples.append(sample)
            if len(samples) == args.batch:
                break
        if len(samples) != args.batch:
            raise ValueError('not enough valid windows')
        optimizer.zero_grad(set_to_none=True)
        for sample in samples:
            loss, _ = score_trajectory(model, sample, block_size, args.mask_id)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at {step}')
            (loss / len(samples)).backward()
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
