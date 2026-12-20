"""Greedy byte-level research demo. Output is known to be repetitive."""

import argparse
from pathlib import Path

import torch
from pilot import MASK, P, W, Net


@torch.inference_mode()
def generate(net, prompt, size, survival):
    device = next(net.parameters()).device
    context = torch.tensor(list(prompt.encode()), device=device, dtype=torch.long)
    if context.numel() < P:
        raise ValueError(f"provide at least {P} UTF-8 bytes")
    if not 0 <= survival <= 1 or size < 0:
        raise ValueError("invalid survival threshold or size")
    window = torch.full((W,), MASK, device=device)
    threshold = torch.linspace(0.8, 0.2, W, device=device)
    steps = 0
    while size:
        logits, h = net(context[-P:][None], window[None])
        c, a = logits[0].softmax(-1).max(-1)
        next_window = torch.where((window == MASK) | (c >= threshold), a, window)
        ready = (next_window == window) & ((1 - h[0].sigmoid()).cumprod(0) >= survival)
        n = min(size, max(int(ready.long().cumprod(0).sum()), int(window[0] != MASK)))
        steps += 1
        window = next_window
        if n:
            assert not (window[:n] == MASK).any()
            yield steps, bytes(window[:n].tolist())
            context = torch.cat([context, window[:n]])[-P:]
            window = torch.cat([window[n:], window.new_full((n,), MASK)])
            size -= n


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--survival", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    net = Net()
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    net.to(args.device).eval()
    for step, chunk in generate(net, args.prompt, args.size, args.survival):
        print(step, repr(chunk))
