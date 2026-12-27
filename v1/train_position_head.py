"""Learn a position-conditioned head for long masked block prediction."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


class PositionHead(torch.nn.Module):
    def __init__(self, hidden, vocab, block):
        super().__init__()
        self.position = torch.nn.Embedding(block, hidden)
        self.proj = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(self, hidden, labels):
        hidden = hidden + self.position.weight[None]
        logits = self.proj(hidden)
        return torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100), logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=100)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    head = PositionHead(model.config.hidden_size, model.config.vocab_size, args.block).cuda()
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr)
    for step in range(1, args.steps + 1):
        row = rows[step % len(rows)]
        clean = torch.tensor(row['ids'], device='cuda')[None]
        supervised = torch.tensor(row['supervised'], device='cuda')
        if not supervised.any():
            continue
        start = int(supervised.nonzero()[0])
        prefix = start % args.block
        block = clean[:, start - prefix:start - prefix + args.block]
        if block.shape[1] != args.block:
            continue
        masked = torch.zeros(args.block, dtype=torch.bool, device='cuda')
        masked[1:] = True
        noisy = block.clone()
        noisy[masked[None]] = args.mask_id
        packed = torch.cat((noisy, block), dim=1)
        out = model.model(input_ids=packed, labels=block, use_cache=False)
        hidden = out.last_hidden_state[:, :args.block]
        labels = block.clone()
        labels[:, :1] = -100
        loss, logits = head(hidden, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            pred = logits.argmax(-1)
            valid = labels != -100
            acc = ((pred == labels) & valid).sum() / valid.sum().clamp_min(1)
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=acc.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    torch.save(head.state_dict(), args.output / 'position_head.pt')


if __name__ == '__main__':
    main()
