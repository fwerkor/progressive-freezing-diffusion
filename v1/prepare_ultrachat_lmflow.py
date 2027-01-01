"""Prepare ordinary multi-turn UltraChat for the official LMFlow recipe."""

import argparse
import glob
import json
import time
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-glob', default='data/ultrachat/data/*.parquet')
    parser.add_argument('--output', type=Path,
                        default=Path('data/ultrachat/lmflow/train_conversation'))
    parser.add_argument('--rows', type=int, default=0,
                        help='optional cap for a smoke set; zero keeps every row')
    args = parser.parse_args()
    paths = sorted(glob.glob(args.input_glob))
    if not paths:
        raise ValueError('no UltraChat parquet files found')
    dataset = load_dataset('parquet', data_files=paths, split='train')
    if args.rows:
        dataset = dataset.select(range(min(args.rows, len(dataset))))
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / 'train.json'
    started = time.time()
    assistant_chars = 0
    think_rows = 0
    licenses = set()
    with output.open('w') as stream:
        stream.write('{\n  "type": "conversation",\n  "instances": [\n')
        for index, row in enumerate(dataset):
            messages = row['messages']
            if not messages or messages[0]['role'] != 'user':
                raise ValueError(f'row {index} does not start with a user turn')
            if any(message['role'] not in ('user', 'assistant')
                   for message in messages):
                raise ValueError(f'unsupported role in row {index}')
            text = ''.join(message['content'] for message in messages
                           if message['role'] == 'assistant')
            assistant_chars += len(text)
            think_rows += int('<think>' in text)
            record = {'messages': messages, 'prompt_id': row['prompt_id']}
            if index:
                stream.write(',\n')
            stream.write(json.dumps(record, ensure_ascii=False))
            if (index + 1) % 25000 == 0:
                print(json.dumps({'rows': index + 1,
                                  'seconds': time.time() - started}), flush=True)
        stream.write('\n  ]\n}\n')
    metadata = {
        'source': 'HuggingFaceH4/ultrachat_200k',
        'revision': '8049631c405ae6576f93f445c6b8166f76f5505a',
        'license': 'mit',
        'splits': ['train_sft'],
        'rows': len(dataset),
        'assistant_characters': assistant_chars,
        'think_tag_rows': think_rows,
        'system_prompt': 'dataset default via fast_dllm_v2 template',
        'assistant_mask': 'every assistant turn, supervised by LMFlow',
        'seconds': time.time() - started,
    }
    (args.output / '_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
