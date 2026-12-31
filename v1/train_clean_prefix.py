"""Train a native block-diffusion model on clean-prefix/noisy-suffix text."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--text', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--instruction-data', action='store_true',
                   help='sample {ids, supervised} rows and supervise response tokens only')
    p.add_argument('--log-every', type=int, default=100)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    data = torch.load(args.text, weights_only=True)
    rows = data if args.instruction_data else None
    ids = None if rows is not None else data.long()
    if ids is not None and ids.numel() < args.length:
        raise ValueError('text token stream is shorter than training length')
    if rows is not None and len(rows) < 2:
        raise ValueError('instruction data requires multiple rows')
    block = model.model.bd_size
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(91)
    for step in range(1, args.steps + 1):
        if rows is None:
            start = int(torch.randint(ids.numel() - args.length + 1, (), generator=generator))
            clean = ids[start:start + args.length][None].cuda()
            supervised = torch.arange(args.length, device='cuda') >= block
        else:
            row = rows[int(torch.randint(len(rows), (), generator=generator))]
            clean = torch.as_tensor(row['ids'], device='cuda')[None]
            supervised = torch.as_tensor(row['supervised'], device='cuda',
                                         dtype=torch.bool)[None]
            if clean.shape[1] < args.length or not supervised.any():
                continue
            start = int(torch.randint(clean.shape[1] - args.length + 1, (), generator=generator))
            clean = clean[:, start:start + args.length]
            supervised = supervised[:, start:start + args.length]
            if not supervised.any():
                continue
        reveal = int(torch.randint(0, block, (), generator=generator))
        mask = torch.arange(args.length, device='cuda') % block >= reveal
        mask &= supervised[0]
        packed, labels = explicit_packed(clean, mask[None], supervised)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), reveal=reveal,
                                  grad=norm.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
