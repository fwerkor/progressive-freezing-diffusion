"""Measure actual PFD trajectory-state eligibility and native-prefix errors."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.subblock_conservative import denoise_conservative
from v1.subblock_prefix import denoise_subblock_prefix
from v1.train_batch_joint import make_window


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=16)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--threshold', type=float, default=.9)
    parser.add_argument('--commit-threshold', type=float, default=.5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    records = []
    for row in rows[-args.rows:]:
        sample = make_window(
            row, block_size, args.window, args.context, args.mask_id, 'cuda')
        if sample is None:
            continue
        noisy, block_start, start, end = sample
        past = None
        if block_start:
            past = model(
                input_ids=noisy[:, :block_start], use_cache=True,
                update_past_key_values=True, block_size=block_size,
            ).past_key_values
        target, _, _ = denoise_conservative(
            model, noisy[:, block_start:], past, args.mask_id,
            small_block_size=args.window, prompt_length=start - block_start,
            active_end=end - block_start, threshold=args.threshold)
        target = target[0, start - block_start:end - block_start]
        traces = []
        denoise_subblock_prefix(
            model, noisy[:, block_start:], past, args.mask_id,
            small_block_size=args.window, prompt_length=start - block_start,
            active_end=end - block_start, threshold=args.threshold,
            commit_threshold=args.commit_threshold,
            trace_hook=traces.append, capture_states=True)
        events = []
        all_events = []
        for trace in traces:
            current = trace['working'][0, start - block_start:end - block_start]
            masked = current == args.mask_id
            all_events.append(dict(
                trace_start=int(trace['start']), advance=int(trace['advance']),
                next_cached=trace['next_cached'], masked=int(masked.sum()),
                revealed=int((~masked).sum()),
            ))
            if not masked.any() or masked.all():
                continue
            visible_correct = current[~masked] == target[~masked]
            events.append(dict(
                trace_start=int(trace['start']),
                next_cached=trace['next_cached'],
                masked=int(masked.sum()),
                revealed=int((~masked).sum()),
                revealed_correct=int(visible_correct.sum()),
                current_window=trace['start'] == start - block_start,
                first_reveal=trace['steps'] == 1,
                has_advance=trace['advance'] > 1,
            ))
        records.append(dict(start=start, end=end, events=events, all_events=all_events))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + '\n')
    events = [event for record in records for event in record['events']]
    current = [event for event in events if event['current_window']]
    uncached = [event for event in current if not event['next_cached']]
    cached = [event for event in current if event['next_cached']]
    summary = dict(
        rows=len(records), partial_events=len(events), current_events=len(current),
        uncached_events=len(uncached), cached_events=len(cached),
        eligible_rows=sum(any(not event['next_cached'] for event in record['events']
                              if event['current_window']) for record in records),
        revealed=sum(event['revealed'] for event in events),
        revealed_errors=sum(event['revealed'] - event['revealed_correct']
                            for event in events),
        advances=[int(event['advance']) for record in records
                  for event in record['all_events']],
        multi_token_steps=sum(event['advance'] > 1 for record in records
                              for event in record['all_events']),
        single_pass_windows=sum(len(record['all_events']) == 1 for record in records),
    )
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
