"""Convert an AR checkpoint to block diffusion with offline AR soft targets.

All future positions in a masked block are predicted jointly. The original AR
model is used only to provide conditional distributions on clean prefixes;
it is never called by the resulting diffusion decoder.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def forward_eval(model, noisy):
    was_training = model.training
    model.eval()
    try:
        mask = model.model.eval_mask(noisy.shape[1], model.model.bd_size, 0).to(noisy.device)
        hidden = model.model(input_ids=noisy, use_cache=False,
                             attention_mask=mask,
                             block_size=model.model.bd_size).last_hidden_state
        return model.lm_head(hidden).float()
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--ar-teacher', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--length', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-6)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    teacher = AutoModelForCausalLM.from_pretrained(
        args.ar_teacher, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    rows = torch.load(args.train, weights_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(1701)
    block = model.model.bd_size
    for step in range(1, args.steps + 1):
        row = rows[int(torch.randint(len(rows), (), generator=generator))]
        clean = torch.as_tensor(row['ids'], device='cuda')[None]
        supervised = torch.as_tensor(row['supervised'], device='cuda', dtype=torch.bool)[None]
        if clean.shape[1] < args.length or not supervised.any():
            continue
        start = int(torch.randint(clean.shape[1] - args.length + 1, (), generator=generator))
        clean = clean[:, start:start + args.length]
        supervised = supervised[:, start:start + args.length]
        if not supervised.any():
            continue
        # Keep each clean block prefix and mask the suffix jointly. This is a
        # diffusion training state, not a sequence of AR decoding calls.
        noisy = clean.clone()
        reveal = int(torch.randint(0, block, (), generator=generator))
        mask = (torch.arange(args.length, device='cuda') % block >= reveal) & supervised[0]
        noisy[mask[None]] = args.mask_id
        with torch.no_grad():
            teacher_logits = teacher(clean, use_cache=False).logits[:, :-1].float()
        student_logits = forward_eval(model, noisy)[:, :-1]
        valid = supervised[:, 1:]
        if not valid.any():
            continue
        student = torch.nn.functional.log_softmax(
            student_logits[valid] / args.temperature, dim=-1)
        teacher_probs = torch.nn.functional.softmax(
            teacher_logits[valid] / args.temperature, dim=-1)
        # Stable soft-label cross entropy. The teacher entropy is constant for
        # this sample and does not affect gradients; report full KL for logging.
        cross_entropy = -(teacher_probs * student).sum(-1).mean()
        entropy = -(teacher_probs * teacher_probs.clamp_min(1e-12).log()).sum(-1).mean()
        loss = cross_entropy - entropy.detach()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            accuracy = (student_logits[valid].argmax(-1) == teacher_logits[valid].argmax(-1)).float().mean()
            print(json.dumps(dict(step=step, kl=loss.item(), grad=norm.item(),
                                  teacher_argmax_agreement=accuracy.item(),
                                  reveal=reveal)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / 'training.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
