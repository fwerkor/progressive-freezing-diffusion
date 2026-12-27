"""Pure-diffusion revision trajectories for tentative noisy prefixes."""

import argparse
import json
from pathlib import Path

import torch

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def revise_prefix(model, clean, mask_id, revisions):
    """Generate and revise a prefix using only the diffusion model."""
    noisy = torch.full_like(clean, mask_id)
    for _ in range(revisions):
        with torch.no_grad():
            logits = model(noisy, use_cache=False).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            choice = logits.argmax(-1)
            confidence = logits.softmax(-1).max(-1).values
        masked = noisy == mask_id
        # Reveal the leftmost masked token, then allow a low-confidence
        # tentative prefix token to be revised on the next pass.
        if masked.any():
            position = masked.float().argmax(-1)
            noisy = noisy.clone()
            noisy.scatter_(1, position.view(-1, 1), choice.gather(1, position.view(-1, 1)))
        else:
            noisy = torch.where((confidence < 0.8) & (noisy != mask_id), mask_id, noisy)
    return noisy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--log-every', type=int, default=10)
    args = p.parse_args()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    ids = torch.load(args.train, weights_only=True).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - args.block - 1, ()))
        clean = ids[start:start + args.block][None].cuda()
        was_training = model.training
        model.eval()
        noisy = revise_prefix(model, clean, args.mask_id, revisions=1 + step % 5)
        model.train(was_training)
        supervised = noisy == args.mask_id
        if not supervised.any():
            continue
        packed, labels = explicit_packed(
            clean, supervised, supervised, mask_id=args.mask_id)
        packed[:1, :args.block] = noisy
        optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            print(json.dumps(dict(step=step, loss=loss.item(), grad=norm.item(),
                                  masked=int(supervised.sum()))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
