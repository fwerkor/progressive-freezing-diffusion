"""Compare native diffusion and sub-block PFD on held-out prompts."""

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
    p.add_argument('--new-tokens', type=int, default=96)
    p.add_argument('--repeats', type=int, default=2)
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
        outputs = {}
        for mode in ['native', 'subblock']:
            timings = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                output, stats = generate_pfd_fastdllm(
                    model, ids, max_new_tokens=args.new_tokens,
                    block_size=32, small_block_size=8, mask_id=151665,
                    threshold=.9, commit_threshold=.5, max_steps=64,
                    subblock_freeze=mode == 'subblock', prefix_subblock=mode == 'subblock',
                    native_seed=True, stop_token=None, max_blocks=3,
                    return_stats=True)
                timings.append(time.perf_counter() - start)
            text_out = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
            outputs[mode] = dict(text=text_out, calls=stats['calls'],
                                 seconds=sorted(timings)[len(timings) // 2],
                                 tokens=output.shape[1] - ids.shape[1],
                                 ids=output[0, ids.shape[1]:].tolist())
        native, sub = outputs['native'], outputs['subblock']
        same = native['ids'] == sub['ids']
        records.append(dict(prompt=prompt, same_tokens=same,
                            native_calls=native['calls'], subblock_calls=sub['calls'],
                            native_seconds=native['seconds'], subblock_seconds=sub['seconds'],
                            native_tokens=native['tokens'], subblock_tokens=sub['tokens'],
                            native_text=native['text'], subblock_text=sub['text']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2))
    print(json.dumps(dict(prompts=len(records), identical=sum(r['same_tokens'] for r in records),
                          native_calls=sum(r['native_calls'] for r in records),
                          subblock_calls=sum(r['subblock_calls'] for r in records))), flush=True)


if __name__ == '__main__':
    main()
