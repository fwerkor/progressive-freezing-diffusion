"""Train a tiny Qwen4 PFD model on clean-prefix text windows."""

import argparse
import json
from pathlib import Path

import torch

from v1.qwen4_tiny_pfd import Qwen4TinyPFD, tiny_config
from v1.qwen4_two_layer import forward_two_layer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--text', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(33)
    model = Qwen4TinyPFD(tiny_config()).cuda().train()
    model.install(8)
    ids = torch.load(args.text, weights_only=True).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - 8 + 1, ()))
        clean = ids[start:start + 8][None].cuda()
        noisy = clean.clone()
        noisy[:, 4:] = 151662
        optimizer.zero_grad(set_to_none=True)
        logits = forward_two_layer(model.model, noisy, clean, model.config)
        target = clean[:, 4:]
        assert not torch.equal(target, noisy[:, 4:])
        assert torch.equal(target, clean[:, 4:])
        loss = torch.nn.functional.cross_entropy(
            logits[:, 3:7].float().reshape(-1, model.config.vocab_size), target.reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
