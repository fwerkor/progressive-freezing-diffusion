"""Fit native noisy-window states produced by the PFD sampler itself."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_fastdllm_boundary import attach


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--text', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--rank', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--direct-suffix', action='store_true')
    p.add_argument('--joint-weight', type=float, default=0.0)
    args = p.parse_args()
    torch.manual_seed(331)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    params = attach(model, args.rank)
    ids = torch.load(args.text, weights_only=True).long()
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    block = model.model.bd_size
    mask_id = 151665
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - args.length + 1, ()))
        clean = ids[start:start + args.length][None].cuda()
        # Select a real current block and reveal a random subset of its native
        # model proposals, leaving all other response positions clean.
        current = int(torch.randint(1, args.length // block, ()))
        begin, end = current * block, (current + 1) * block
        noisy = clean.clone()
        with torch.inference_mode():
            logits = model(input_ids=noisy, use_cache=False,
                           update_past_key_values=False, block_size=block).logits
            shifted = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
            proposal = shifted.argmax(-1)
            confidence = shifted.softmax(-1).max(-1).values
        # Model-generated tentative prefix, exactly as in PFD. It is not a
        # ground-truth target and is never used as a clean label.
        reveal = 0 if args.direct_suffix else int(torch.randint(0, block, ()))
        noisy[:, begin:begin + reveal] = proposal[:, begin:begin + reveal]
        noisy[:, begin + reveal:end] = mask_id
        # Recompute on the actual tentative state and supervise masked targets
        # with the original clean continuation using native shifted CE.
        out = model(input_ids=noisy, use_cache=False,
                    update_past_key_values=False, block_size=block).logits
        shifted = torch.cat((out[:, :1], out[:, :-1]), dim=1)
        target = clean[:, 1:]
        valid = torch.zeros_like(clean, dtype=torch.bool)
        valid[:, begin + reveal:end] = True
        valid = valid[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(
            shifted[:, :-1].float()[valid], target[valid], reduction='mean')
        if args.joint_weight:
            # Penalize joint errors in short contiguous suffix spans. This
            # targets coherent multi-token jumps rather than isolated token
            # accuracy, while remaining a pure diffusion training objective.
            probs = shifted[:, :-1].float().softmax(-1)
            target_prob = probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            joint = 0.0
            count = 0
            for offset in range(0, block, 4):
                left, right = begin + offset, min(begin + offset + 4, end)
                if right <= left:
                    continue
                segment = target_prob[:, left - 1:right - 1]
                joint = joint - segment.clamp_min(1e-6).log().sum(-1).mean()
                count += 1
            loss = loss + args.joint_weight * joint / max(1, count)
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
