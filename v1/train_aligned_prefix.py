"""Train on the exact noisy states produced by pure PFD prefix decoding."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.native_trajectory import explicit_packed
from v1.prefix_trajectory import collect_prefix_state
from v1.train_native_trajectory import native_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--log-every', type=int, default=5)
    args = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=True, local_files_only=True)
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        row = rows[step % len(rows)]
        clean = torch.tensor(row['ids'], device='cuda')[None]
        supervised = torch.tensor(row['supervised'], device='cuda')
        if not supervised.any():
            continue
        start = int(torch.nonzero(supervised, as_tuple=False)[0])
        prompt_length = start % args.block
        block_start = start - prompt_length
        clean_block = clean[:, block_start:block_start + args.block]
        if clean_block.shape[1] < args.block:
            continue
        with torch.no_grad():
            aligned = clean[:, :block_start]
            past = None
            was_training = model.training
            model.eval()
            if aligned.shape[1]:
                past = model(input_ids=aligned, use_cache=True,
                             update_past_key_values=True,
                             block_size=args.block).past_key_values
            model.train(was_training)
        noisy, trace = collect_prefix_state(
            model, clean_block, args.mask_id, steps=1 + step % 3,
            commit_threshold=0.5, prompt_length=prompt_length,
            past_key_values=past,
        )
        masked = noisy == args.mask_id
        if not masked.any():
            continue
        packed, labels = explicit_packed(
            clean_block, masked, masked, mask_id=args.mask_id)
        # Preserve the model-generated prefix in the primary noisy stream.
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
                                  masked=int(masked.sum()), trace=trace)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)


if __name__ == '__main__':
    main()
