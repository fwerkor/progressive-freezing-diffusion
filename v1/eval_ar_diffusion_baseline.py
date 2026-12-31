"""Matched original-AR versus native-diffusion generation baseline.

AR is used only as the original model baseline, never inside PFD inference.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.fastdllm_pfd import generate_pfd_fastdllm


def repeat4(tokens):
    grams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return 1 - len(set(grams)) / max(1, len(grams))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ar-model', required=True)
    parser.add_argument('--diffusion-model', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('ar', 'diffusion'), required=True)
    parser.add_argument('--new-tokens', type=int, default=128)
    parser.add_argument('--max-blocks', type=int,
                        help='optional cap on native blocks, independent of token budget')
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--stop-eos', action='store_true',
                        help='enable native EOS stopping for both model families')
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True)
    path = args.ar_model if args.mode == 'ar' else args.diffusion_model
    model = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    prompts = [
        'List ten colors.',
        'Give me a short introduction to large language models.',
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
        timings = []
        with torch.no_grad():
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                if args.mode == 'ar':
                    output = model.generate(
                        ids, max_new_tokens=args.new_tokens, do_sample=False,
                        eos_token_id=tokenizer.eos_token_id if args.stop_eos else None,
                        temperature=None, top_p=None, top_k=None,
                        use_cache=True, pad_token_id=tokenizer.eos_token_id)
                    stats = {}
                else:
                    output, stats = generate_pfd_fastdllm(
                        model, ids, max_new_tokens=args.new_tokens,
                        block_size=32, small_block_size=8, mask_id=151665,
                        threshold=.9, native_seed=True,
                        stop_token=tokenizer.eos_token_id if args.stop_eos else None,
                        use_block_cache=True, max_blocks=args.max_blocks, return_stats=True)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
        raw = output[0, ids.shape[1]:].tolist()
        seconds = sorted(timings)[len(timings) // 2]
        records.append(dict(
            prompt=prompt, mode=args.mode, ids=raw,
            text=tokenizer.decode(raw, skip_special_tokens=True),
            tokens=len(raw), seconds=seconds, tokens_per_second=len(raw) / seconds,
            repeat4=repeat4(raw), calls=stats.get('calls')))
        print(json.dumps(dict(prompt=prompt, mode=args.mode, seconds=seconds,
                              tokens_per_second=len(raw) / seconds,
                              repeat4=repeat4(raw), calls=stats.get('calls'))), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        ar_model=args.ar_model, diffusion_model=args.diffusion_model,
        new_tokens=args.new_tokens, repeats=args.repeats,
        greedy=True, use_cache=True, stop_eos=args.stop_eos, max_blocks=args.max_blocks,
        records=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
