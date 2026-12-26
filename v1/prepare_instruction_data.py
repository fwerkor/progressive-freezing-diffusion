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
    rows = json.loads(args.input.read_text())[: args.rows]
    packed = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': row['instruction'] + (
                '\n\n' + row['input'] if row['input'] else '')}],
            tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        response_ids = tokenizer(
            row['output'] + '<|im_end|>', add_special_tokens=False).input_ids
        ids = (prompt_ids + response_ids)[: args.length]
        if len(ids) < args.length:
            ids += [tokenizer.pad_token_id] * (args.length - len(ids))
        supervised = [False] * min(len(prompt_ids), args.length)
        supervised += [True] * (args.length - len(supervised))
        packed.append(dict(ids=ids, supervised=supervised))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, args.output)
    print(args.output, len(packed), args.length)


if __name__ == '__main__':
    main()
