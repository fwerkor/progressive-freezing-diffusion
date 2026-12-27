"""Tokenize Alpaca instruction responses for native diffusion training."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', type=int, default=52002)
    p.add_argument('--length', type=int, default=256)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True)
    if args.input.suffix == '.jsonl':
        rows = [json.loads(line) for line in args.input.open()][: args.rows]
    else:
        rows = json.loads(args.input.read_text())[: args.rows]
    packed = []
    for row in rows:
        if 'input' in row and isinstance(row['input'], list):
            messages = row['input']
            response = row['output']
        else:
            messages = [{'role': 'user', 'content': row['instruction'] + (
                '\n\n' + row['input'] if row['input'] else '')}]
            response = row['output']
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        response_ids = tokenizer(
            response + '<|im_end|>', add_special_tokens=False).input_ids
        ids = (prompt_ids + response_ids)[: args.length]
        if len(ids) < args.length:
            ids += [tokenizer.pad_token_id] * (args.length - len(ids))
        real_length = min(len(prompt_ids) + len(response_ids), args.length)
        supervised = [False] * min(len(prompt_ids), args.length)
        supervised += [True] * max(0, real_length - len(supervised))
        supervised += [False] * (args.length - len(supervised))
        packed.append(dict(ids=ids, supervised=supervised))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, args.output)
    print(args.output, len(packed), args.length)


if __name__ == '__main__':
    main()
