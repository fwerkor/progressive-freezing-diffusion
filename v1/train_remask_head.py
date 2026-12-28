"""Train a diffusion-side revision head for tentative candidates."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.remask_head import RemaskHead


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=20)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = RemaskHead(model.config.hidden_size, model.config.vocab_size).cuda()
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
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
        noisy = block.clone()
        noisy[:, 1:] = args.mask_id
        with torch.no_grad():
            out = model.model(input_ids=noisy, use_cache=False)
            logits = model.lm_head(out.last_hidden_state)
            candidate = logits.argmax(-1)
        # Train on all currently masked positions; the clean target is only
        # offline supervision for whether the candidate is correct.
        labels = (candidate != block).float()
        score = head(out.last_hidden_state, candidate, model.model.embed_tokens.weight)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            score, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            pred = score > 0
            accuracy = (pred == labels.bool()).float().mean()
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  accuracy=accuracy.item(),
                                  remask_rate=labels.mean().item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), args.output / 'remask_head.pt')


if __name__ == '__main__':
    main()
