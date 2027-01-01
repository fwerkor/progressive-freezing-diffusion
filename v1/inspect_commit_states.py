"""Inspect native versus prefix commits on the same diffusion state."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.subblock_conservative import denoise_conservative
from v1.subblock_prefix import denoise_subblock_prefix


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', default='Write a Python function to reverse a string.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--commit-threshold', type=float, default=.5)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': args.prompt}], tokenize=False,
        add_generation_prompt=True)
    ids = tokenizer(text, return_tensors='pt').input_ids.cuda()
    aligned = ids.shape[1] // 32 * 32
    prefix = ids.shape[1] % 32
    past = model(ids[:, :aligned], use_cache=True,
                 update_past_key_values=True, block_size=32).past_key_values
    block = torch.cat((ids[:, aligned:], torch.full(
        (1, 32 - prefix), 151665, dtype=torch.long, device='cuda')), dim=1)
    reference, native_calls, _ = denoise_conservative(
        model, block, past, 151665, prompt_length=prefix, active_end=32)
    events = []
    denoise_subblock_prefix(
        model, block, past, 151665, prompt_length=prefix, active_end=32,
        commit_threshold=args.commit_threshold, capture_states=True,
        trace_hook=events.append)
    records = []
    for event in events:
        working = event['working']
        start = event['start']
        end = min(start + 8, 32)
        window = working[:, start:end]
        expected = reference[:, start:end]
        native_ready = (window == 151665) & (expected != 151665)
        extra = native_ready & (window == expected)
        wrong = native_ready & (window != expected)
        if not extra.any() and not wrong.any():
            continue
        records.append({
            'start': start,
            'step': event['steps'],
            'advance': event['advance'],
            'masked': int((window == 151665).sum()),
            'native_reveals': int(native_ready.sum()),
            'correct_extra_commits': int(extra.sum()),
            'wrong_extra_commits': int(wrong.sum()),
            'window_text': tokenizer.decode(window[0].tolist()),
            'native_window_text': tokenizer.decode(expected[0].tolist()),
            'working_text': tokenizer.decode(working[0].tolist()),
        })
    result = {
        'model': args.model,
        'prompt': args.prompt,
        'commit_threshold': args.commit_threshold,
        'native_calls': native_calls,
        'native_text': tokenizer.decode(reference[0].tolist()),
        'records': records,
        'wrong_extra_commits': sum(r['wrong_extra_commits'] for r in records),
        'correct_extra_commits': sum(r['correct_extra_commits'] for r in records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
