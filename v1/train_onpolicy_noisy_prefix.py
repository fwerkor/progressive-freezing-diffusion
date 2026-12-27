"""Train on model-generated noisy-prefix diffusion states, without AR verification."""

import argparse
import json
from pathlib import Path

import torch

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def make_noisy_prefix_state(model, clean, block_size, mask_id, reveals):
    """Produce an on-policy prefix state from pure diffusion predictions."""
    was_training = model.training
    model.eval()
    noisy = clean.clone()
    noisy[:, :] = mask_id
    for _ in range(reveals):
        with torch.no_grad():
            logits = model(noisy, use_cache=False).logits
            logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            choice = logits.argmax(-1)
            choice = torch.where(noisy == mask_id, choice, noisy)
        masked = noisy == mask_id
        ready = masked.clone()
        # Reveal only the leftmost still-masked position in each pass. This
        # creates model-generated noisy prefixes without any AR target check.
        indices = masked.float().cumsum(-1)
        ready &= indices == 1
        noisy = torch.where(ready, choice, noisy)
        if not ready.any():
            break
    model.train(was_training)
    return noisy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--log-every', type=int, default=20)
    args = p.parse_args()
    model = __import__('transformers').AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    ids = torch.load(args.train, weights_only=True).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - args.block - 1, ()))
        clean = ids[start:start + args.block][None].cuda()
        noisy = make_noisy_prefix_state(
            model, clean, args.block, args.mask_id, reveals=step % 4)
        # Supervise only the still-masked continuation, not the noisy prefix.
        supervised = (noisy == args.mask_id)
        if not supervised.any():
            continue
        assert int(supervised.sum()) < args.block or step % 4 == 0
        # The primary stream retains the model-generated prefix. Only its
        # remaining masked suffix is supervised; the prefix is context.
        primary = noisy.clone()
        packed, labels = explicit_packed(
            clean, supervised, supervised, mask_id=args.mask_id)
        packed[:1, :args.block] = primary
        optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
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
