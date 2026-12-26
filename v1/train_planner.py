"""Train a block-level joint planner without changing the AR backbone."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from v1.planner import WindowPlanner
from v1.train_fastdllm_boundary import attach


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--text', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--length', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    args = p.parse_args()
    torch.manual_seed(712)
    backbone = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    hidden = backbone.config.hidden_size
    planner = WindowPlanner(hidden, width=backbone.model.bd_size).cuda().to(torch.bfloat16)
    bias = nn.Linear(hidden, backbone.config.vocab_size, bias=False).cuda().to(torch.bfloat16)
    nn.init.zeros_(bias.weight)
    optimizer = torch.optim.AdamW(list(planner.parameters()) + list(bias.parameters()), lr=args.lr)
    ids = torch.load(args.text, weights_only=True).long()
    block = backbone.model.bd_size
    for step in range(1, args.steps + 1):
        start = int(torch.randint(ids.numel() - args.length + 1, ()))
        clean = ids[start:start + args.length][None].cuda()
        current = int(torch.randint(1, args.length // block, ()))
        begin, end = current * block, (current + 1) * block
        noisy = clean.clone()
        noisy[:, begin:end] = 151665
        optimizer.zero_grad(set_to_none=True)
        out = backbone.model(input_ids=noisy, use_cache=False,
                             update_past_key_values=False, block_size=block)
        prefix_hidden = out.last_hidden_state[:, :begin]
        plan = planner(prefix_hidden)
        logits = backbone.lm_head(out.last_hidden_state)
        corrected = logits.clone()
        corrected[:, begin:end] = corrected[:, begin:end] + bias(plan)
        shifted = torch.cat((corrected[:, :1], corrected[:, :-1]), dim=1)
        target = clean[:, 1:]
        valid = torch.zeros_like(clean, dtype=torch.bool)
        valid[:, begin:end] = True
        valid = valid[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shifted[:, :-1].float()[valid], target[valid], reduction='mean')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(planner.parameters()) + list(bias.parameters()), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, loss=loss.item(), block=current,
                                  grad=norm.item())), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(planner=planner.state_dict(), bias=bias.state_dict(),
                    config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}), args.output)


if __name__ == '__main__':
    main()
