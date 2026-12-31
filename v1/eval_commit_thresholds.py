"""Compare PFD commit thresholds under identical native-cache generation."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.fastdllm_pfd import generate_pfd_fastdllm


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--new-tokens', type=int, default=64)
    parser.add_argument('--thresholds', type=float, nargs='+', default=[.5, .7, .9])
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--prompt-set', choices=('three', 'eight'), default='three')
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True)
    prompts = [
        'List ten colors.',
        'Give me a short introduction to large language models.',
        'Write a short poem about the moon.',
    ]
    if args.prompt_set == 'eight':
        prompts += [
            'Explain quantum computing in simple terms.',
            'Write a Python function to reverse a string.',
            'Describe a peaceful forest in three sentences.',
            'Give three tips for learning a new language.',
            'What are the main causes of climate change?',
        ]
    records = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True)
        ids = tokenizer(text, return_tensors='pt').input_ids.cuda()
        runs = {}
        for label in ['native'] + [str(value) for value in args.thresholds]:
            timings = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                output, stats = generate_pfd_fastdllm(
                    model, ids, max_new_tokens=args.new_tokens,
                    block_size=32, small_block_size=8, mask_id=151665,
                    threshold=.9, commit_threshold=float(label)
                    if label != 'native' else .5, max_steps=64,
                    subblock_freeze=label != 'native',
                    prefix_subblock=label != 'native', use_block_cache=True,
                    native_seed=True, stop_token=None, max_blocks=2,
                    return_stats=True)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
            raw = output[0, ids.shape[1]:].tolist()
            runs[label] = dict(
                ids=raw, text=tokenizer.decode(raw, skip_special_tokens=True),
                calls=stats['calls'], seconds=sorted(timings)[len(timings) // 2],
                advances=stats['advances'], tokens=len(raw))
        native = runs['native']
        for label in args.thresholds:
            run = runs[str(label)]
            records.append(dict(
                prompt=prompt, commit_threshold=label,
                same_tokens=run['ids'] == native['ids'],
                native_calls=native['calls'], pfd_calls=run['calls'],
                native_seconds=native['seconds'], pfd_seconds=run['seconds'],
                native_ids=native['ids'], pfd_ids=run['ids'],
                native_text=native['text'], pfd_text=run['text'],
                advances=run['advances'], tokens=run['tokens']))
        print(json.dumps(dict(
            prompt=prompt, native_calls=native['calls'],
            comparisons=[dict(threshold=label, same=runs[str(label)]['ids'] == native['ids'],
                              calls=runs[str(label)]['calls'],
                              seconds=runs[str(label)]['seconds'])
                         for label in args.thresholds])), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        model=args.model, new_tokens=args.new_tokens, use_block_cache=True,
        native_seed=True, repeats=args.repeats, prompt_set=args.prompt_set,
        records=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
