"""Collect native Fast-dLLM denoising states for PFD trajectory distillation."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rows', type=int, default=512)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--mask-id', type=int, default=151665)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    rows = torch.load(args.input, weights_only=True)
    records = []
    with torch.inference_mode():
        for row in rows[: args.rows]:
            clean = torch.tensor(row['ids'], device='cuda')
            supervised = torch.tensor(row['supervised'], device='cuda')
            for begin in range(0, args.length, args.block):
                if not supervised[begin:begin + args.block].any():
                    continue
                for reveal in range(0, args.block + 1, 4):
                    mask = torch.zeros(args.length, dtype=torch.bool, device='cuda')
                    mask[begin + reveal:begin + args.block] = True
                    mask &= supervised
                    if not mask.any():
                        continue
                    packed = clean.clone()
                    packed[mask] = args.mask_id
                    out = model(
                        input_ids=packed[None], use_cache=False,
                        update_past_key_values=False, block_size=args.block)
                    shifted = torch.cat((out.logits[:, :1], out.logits[:, :-1]), dim=1)
                    confidence, choice = shifted.softmax(-1).max(-1)
                    valid = mask[None]
                    accuracy = (choice[valid] == clean[None][valid]).float().mean()
                    records.append(dict(
                        ids=packed.cpu(), targets=clean.cpu(),
                        supervised=supervised.cpu(), mask=mask.cpu(),
                        confidence=confidence[valid].mean().cpu(),
                        accuracy=accuracy.cpu(), block_begin=begin, reveal=reveal))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, args.output)
    if records:
        print('records', len(records), 'accuracy', torch.stack([r['accuracy'] for r in records]).mean().item(),
              'confidence', torch.stack([r['confidence'] for r in records]).mean().item())


if __name__ == '__main__':
    main()
