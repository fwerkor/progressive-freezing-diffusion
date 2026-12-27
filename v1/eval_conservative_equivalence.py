"""Evaluate exact native versus conservative PFD generation equivalence."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.fastdllm_pfd import generate_pfd_fastdllm


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--new-tokens', type=int, default=128)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True)
    prompts = [
        'Give me a short introduction to large language models.',
        'List ten colors.',
        'Write a short poem about the moon.',
        'Explain quantum computing in simple terms.',
        'Write a Python function to reverse a string.',
    ]
    records = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True)
        input_ids = tokenizer(text, return_tensors='pt').input_ids.cuda()
        result = {}
        for freeze in [False, True]:
            times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                output, stats = generate_pfd_fastdllm(
                    model, input_ids, max_new_tokens=args.new_tokens,
                    block_size=32, small_block_size=8, mask_id=151665,
                    threshold=.9, max_steps=args.new_tokens,
                    subblock_freeze=freeze, use_block_cache=True,
                    native_seed=True, stop_token=None, max_blocks=4,
                    return_stats=True)
                times.append(time.perf_counter() - start)
            result['pfd' if freeze else 'native'] = dict(
                ids=output[0, input_ids.shape[1]:].tolist(), stats=stats,
                median_seconds=sorted(times)[len(times) // 2])
        native, pfd = result['native'], result['pfd']
        records.append(dict(prompt=prompt, identical=native['ids'] == pfd['ids'],
                            native_calls=native['stats']['calls'],
                            pfd_calls=pfd['stats']['calls'],
                            native_seconds=native['median_seconds'],
                            pfd_seconds=pfd['median_seconds']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2))
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
