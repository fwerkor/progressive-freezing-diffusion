"""Matched LoRA pilot: native Fast-dLLM loss vs masked block-start supervision."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM


class LoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x.float())).to(x.dtype)


def attach(model, rank):
    model.requires_grad_(False)
    for layer in model.model.layers:
        for name in ('q_proj', 'v_proj'):
            attention = layer.self_attn
            setattr(attention, name, LoRA(getattr(attention, name), rank))
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def boundary_loss(logits, packed_ids, clean, block_size, mask_id, prefix):
    positions = torch.arange(prefix, clean.size(1), block_size, device=clean.device)
    targets = clean[:, positions].repeat(2, 1)
    targets = targets.masked_fill(packed_ids[:, positions] != mask_id, -100)
    selected = logits[:, positions].float().flatten(0, 1)
    # Each eligible token is masked in exactly one complementary view.
    return F.cross_entropy(selected, targets.flatten(), reduction='sum') / (
        clean.size(0) * positions.numel()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--weight', type=float, default=0.0)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--length', type=int, default=128)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16
    ).cuda().train()
    params = attach(model, args.rank)
    block_size = model.model.bd_size
    if args.length <= block_size or args.length % block_size:
        p.error('--length must be a block multiple larger than one block')
    mask_id = 151665
    ids = torch.load(args.train, weights_only=True).long()
    if ids.ndim != 1 or ids.numel() < args.length or (ids == mask_id).any():
        p.error('expected a one-dimensional clean token stream without mask tokens')
    starts = torch.randint(ids.numel() - args.length + 1, (args.steps,),
                           generator=torch.Generator().manual_seed(args.seed))
    opt = torch.optim.AdamW(params.values(), lr=args.lr)
    def capture(_module, _args, kwargs):
        packed[0] = kwargs['input_ids']
    packed = [None]
    handle = model.model.register_forward_pre_hook(capture, with_kwargs=True)
    for step, start in enumerate(starts.tolist(), 1):
        x = ids[start:start + args.length][None].cuda()
        labels = x.clone()
        labels[:, :block_size] = -100
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=labels, use_cache=False, mask_id=mask_id)
        aux = boundary_loss(out.logits, packed[0], x, block_size, mask_id, block_size)
        loss = out.loss + args.weight * aux
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps(dict(step=step, native=out.loss.item(), boundary=aux.item(),
                                  grad=norm.item(), peak_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)
    handle.remove()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    torch.save(dict(config=vars(args) | {'train': str(args.train), 'output': str(args.output)},
                    adapter={name: param.detach().cpu() for name, param in params.items()}), temp)
    temp.replace(args.output)


if __name__ == '__main__':
    main()
