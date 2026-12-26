"""On-policy PFD adaptation of a pretrained block-diffusion model."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_fastdllm_boundary import attach
from v1.train_native_trajectory import native_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--mask-id', type=int, default=151665)
    args = p.parse_args()
    torch.manual_seed(2027)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    params = attach(model, args.rank)
    ids = torch.load(args.train, weights_only=True).long()
    block = model.model.bd_size
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - args.length + 1, ()))
        clean = ids[start:start + args.length][None].cuda()
        supervised = torch.arange(args.length, device='cuda') >= block
        # Native generation-like state: previous blocks clean, one current
        # block has a contiguous revealed prefix and masked suffix.
        reveal = int(torch.randint(0, block, ()))
        current = int(torch.randint(1, args.length // block, ()))
        mask = torch.zeros(args.length, dtype=torch.bool, device='cuda')
        mask[current * block + reveal:(current + 1) * block] = True
        mask &= supervised
        packed, labels = explicit_packed(clean, mask[None], supervised[None])
        optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), reveal=reveal,
                                  block=current, grad=norm.item())), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    adapter={k: v.detach().cpu() for k, v in params.items()}), args.output)


if __name__ == '__main__':
    main()
