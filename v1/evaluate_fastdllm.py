"""Paired official Fast-dLLM and PFD decoding evaluation."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.fastdllm_pfd import generate_pfd_fastdllm


def repeat4(tokens):
    grams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return 1 - len(set(grams)) / max(1, len(grams))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    prompts = [
        'Give me a short introduction to large language models.',
        'Explain why the sky is blue.',
        'Write a short poem about the moon.',
        'Explain photosynthesis to a high-school student.',
        'What is the difference between TCP and UDP?',
        'Give three tips for learning a new language.',
        'Describe how a rainbow forms.',
        'Why do we have seasons on Earth?',
    ]
    records = []
    for prompt in prompts:
        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=False,
            add_generation_prompt=True)
        x = tokenizer(text, return_tensors='pt').input_ids.cuda()
        modes = ['official', 'pfd', 'pfd-unique']
        outputs = {}
        for round_index in range(args.repeats):
            for mode in modes if round_index % 2 == 0 else modes[::-1]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == 'official':
                    y = model.generate(
                        x, tokenizer=tokenizer, max_new_tokens=args.tokens,
                        small_block_size=8, threshold=.9)
                    calls = None
                else:
                    y, calls = generate_pfd_fastdllm(
                        model, x, max_new_tokens=args.tokens, block_size=32,
                        small_block_size=8, threshold=.9, max_steps=64,
                        window_unique=mode == 'pfd-unique', native_seed=True,
                        stop_token=151645, official_blocks=True,
                        max_blocks=args.tokens // 32)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                generated = y[0, x.shape[1]:].tolist()
                outputs[mode] = y
                records.append(dict(
                    prompt=prompt, round=round_index, mode=mode,
                    tokens=len(generated), calls=calls, seconds=seconds,
                    repeat4=repeat4(generated),
                    sha256=hashlib.sha256(str(generated).encode()).hexdigest(),
                    text=tokenizer.decode(generated, skip_special_tokens=True),
                ))
        for mode in ['pfd', 'pfd-unique']:
            a = outputs['official'][0, x.shape[1]:]
            b = outputs[mode][0, x.shape[1]:]
            print(json.dumps(dict(prompt=prompt, mode=mode,
                                  token_identical=torch.equal(a, b),
                                  official_tokens=a.numel(), pfd_tokens=b.numel())), flush=True)
    result = dict(model=args.model, tokens=args.tokens, repeats=args.repeats,
                  records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    for mode in ['official', 'pfd', 'pfd-unique']:
        rows = [r for r in records if r['mode'] == mode]
        print(mode, 'seconds', statistics.median(r['seconds'] for r in rows),
              'tok/s', sum(r['tokens'] for r in rows) / sum(r['seconds'] for r in rows),
              'repeat4', statistics.mean(r['repeat4'] for r in rows),
              'calls', statistics.mean([r['calls'] for r in rows if r['calls'] is not None])
              if any(r['calls'] is not None for r in rows) else None)


if __name__ == '__main__':
    main()
