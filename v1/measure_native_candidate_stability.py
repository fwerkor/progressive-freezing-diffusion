"""Measure whether native diffusion revises its own confident future candidates.

This runs the same diffusion model on native whole-block trajectories. No AR
model, target tokens, or generation-time verifier is used. The comparison is
between each provisional native prediction and the final native reveal.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_batch_joint import make_window


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--context', type=int, default=128)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--threshold', type=float, default=.9)
    p.add_argument('--commit-threshold', type=float, default=.5)
    p.add_argument('--max-prefix', type=int, default=0,
                   help='optional cap for diagnostic future-prefix candidates')
    p.add_argument('--no-cumprod', action='store_true',
                   help='include every high-confidence future position for capacity analysis')
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    records = []
    for row in rows[-args.rows:]:
        sample = make_window(row, block_size, args.window, args.context, args.mask_id, 'cuda')
        if sample is None:
            continue
        noisy, block_start, start, end = sample
        past = None
        if block_start:
            past = model(input_ids=noisy[:, :block_start], use_cache=True,
                         update_past_key_values=True, block_size=block_size).past_key_values
        block = noisy[:, block_start:]
        local_start, local_end = start - block_start, end - block_start
        window = block[:, local_start:local_end].clone()
        block_past = None
        events = []
        for step in range(1, 65):
            masked = window == args.mask_id
            if not masked.any():
                break
            cached = block_past is not None and window[0, 0] != args.mask_id
            if cached:
                logits = model(
                    input_ids=window, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True,
                    block_past_key_values=block_past,
                    replace_position=local_start).logits
                logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            else:
                output = model(
                    input_ids=block, use_cache=True, past_key_values=past,
                    update_past_key_values=False, use_block_cache=True)
                logits = output.logits
                block_past = output.block_past_key_values
                if local_start == 0:
                    logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                else:
                    logits = logits[:, local_start - 1:local_end - 1]
            confidence, choice = logits.softmax(-1).max(-1)
            ready = masked & (confidence > args.threshold)
            best = confidence.masked_fill(~masked, -1).argmax(-1, keepdim=True)
            ready.scatter_(1, best, True)
            # Match PFD's provisional contiguous prefix exactly, including
            # native-ready positions. Keep this native control masked wherever
            # native itself would not reveal, so later predictions can revise.
            pending = masked & (confidence >= args.commit_threshold)
            if not args.no_cumprod:
                pending = pending.long().cumprod(1).bool()
            if args.max_prefix:
                pending[:, args.max_prefix:] = False
            if pending.any():
                positions = pending[0].nonzero().flatten()
                events.append(dict(
                    step=step, cached=bool(cached),
                    native_reveal=int(ready.sum()),
                    provisional_prefix=int(pending.sum()),
                    positions=positions.cpu().tolist(),
                    choices=choice[0, positions].cpu().tolist(),
                    confidence=confidence[0, positions].float().cpu().tolist(),
                ))
            window.copy_(torch.where(ready, choice, window))
        else:
            raise RuntimeError('native window did not converge')
        for event in events:
            positions = torch.tensor(event['positions'])
            event['final'] = window[0, positions].cpu().tolist()
            event['stable'] = [candidate == final for candidate, final in
                               zip(event['choices'], event['final'])]
            event['future_native'] = window[0].cpu().tolist()
            event['masked_before_reveal'] = int(masked.sum())
            event['prefix_length'] = int(pending.sum())
        records.append(dict(start=start, events=events))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + '\n')
    candidates = [event for row in records for event in row['events']]
    first = [event for event in candidates if event['step'] == 1]
    later = [event for event in candidates if event['step'] > 1]
    for name, subset in [('all', candidates), ('first', first), ('later', later)]:
        print(json.dumps(dict(
            group=name, events=len(subset), candidates=sum(len(event['choices']) for event in subset),
            stable=sum(sum(event['stable']) for event in subset),
            changed=sum(len(event['stable']) - sum(event['stable']) for event in subset),
        )), flush=True)
    print(json.dumps(dict(commit_threshold=args.commit_threshold,
                          candidate_lengths=[len(event['choices']) for event in candidates],
                          changed=[event['stable'] for event in candidates
                                   if not all(event['stable'])])), flush=True)


if __name__ == '__main__':
    main()
