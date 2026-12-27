"""On-policy duplicate-remasking LoRA for a native Fast-dLLM model."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed, remask_duplicate_predictions
from v1.train_fastdllm_boundary import attach


def native_loss(model, packed, labels):
    out = model.model(input_ids=packed, labels=labels, use_cache=False)
    hidden = out.last_hidden_state[:, : packed.shape[1] // 2]
    logits = model.lm_head(hidden)
    # Match the native causal language-model shift. The final position is not
    # trained as a target because its successor is outside the sequence.
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.float().flatten(0, 1), shift_labels.flatten(),
        ignore_index=-100,
    ), logits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--every', type=int, default=4)
    p.add_argument('--trajectory-weight', type=float, default=1.0)
    p.add_argument('--mask-id', type=int, default=151665)
    p.add_argument('--instruction-data', action='store_true')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    params = attach(model, args.rank)
    rows = None
    if args.instruction_data:
        rows = torch.load(args.train, weights_only=True)
        ids = torch.arange(len(rows))
    else:
        ids = torch.load(args.train, weights_only=True).long()
    starts = torch.randint(ids.numel() - args.length + 1, (args.steps,),
                           generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    block = model.model.bd_size
    supervised = torch.zeros(args.length, dtype=torch.bool)
    supervised[block:] = True
    for step, start in enumerate(starts.tolist(), 1):
        if rows is not None:
            row = rows[start % len(rows)]
            clean = torch.tensor(row['ids'], device='cuda')[None]
            current_supervised = torch.tensor(row['supervised'], device='cuda')[None]
        else:
            clean = ids[start:start + args.length][None].cuda()
            current_supervised = supervised.cuda()[None]
        mask = torch.rand((args.length // block, block), device='cuda') < 0.5
        mask = mask.reshape(1, args.length)
        mask &= current_supervised
        packed, labels = explicit_packed(
            clean, mask, current_supervised, mask_id=args.mask_id)
        optimizer.zero_grad(set_to_none=True)
        loss, logits = native_loss(model, packed, labels)
        extra = torch.zeros((), device='cuda')
        duplicates = 0
        if step % args.every == 0:
            with torch.no_grad():
                primary = packed[:1, :args.length]
                updated, duplicate = remask_duplicate_predictions(
                    primary, logits[:1], args.mask_id, block)
                # The on-policy state is supervised on every currently masked
                # position; visible candidates remain unlabelled.
                updated_mask = updated == args.mask_id
                updated_packed, updated_labels = explicit_packed(
                    clean, updated_mask, current_supervised, mask_id=args.mask_id)
            extra, _ = native_loss(model, updated_packed, updated_labels)
            duplicates = int(duplicate.sum())
        total = loss + args.trajectory_weight * extra
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, native=loss.item(), trajectory=extra.item(),
                                  duplicates=duplicates, grad=norm.item())), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    torch.save(dict(config=config, adapter={
        name: value.detach().cpu() for name, value in params.items()}), args.output)


if __name__ == '__main__':
    main()
