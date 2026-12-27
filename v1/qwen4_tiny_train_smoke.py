"""Train a tiny Qwen4 hybrid PFD model for a short stability check."""

import json

import torch

from v1.qwen4_tiny_pfd import Qwen4TinyPFD, tiny_config
from v1.qwen4_two_layer import forward_two_layer


def main():
    torch.manual_seed(19)
    model = Qwen4TinyPFD(tiny_config()).cuda().train()
    model.install(8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for step in range(1, 21):
        clean = torch.randint(0, 4095, (1, 8), device='cuda')
        noisy = clean.clone()
        noisy[:, 2:6] = 151662
        optimizer.zero_grad(set_to_none=True)
        logits = forward_two_layer(model.model, noisy, clean, model.config)
        # Native causal next-token objective on the noisy stream only.
        target = noisy[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits[:, :7].float().reshape(-1, 4096), target.reshape(-1))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item())), flush=True)
    print('qwen4 hybrid PFD training smoke passed')


if __name__ == '__main__':
    main()
