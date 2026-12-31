"""Joint diffusion conversion with an offline original-AR retention loss.

The original AR model only supplies conditional distributions on clean source
prefixes during training. It is absent from generation and never verifies PFD.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def retention_loss(model, teacher, clean, supervised, mask_id, temperature=1.0):
    """Distill AR next-token conditionals on the same clean source prefix."""
    with torch.no_grad():
        teacher_logits = teacher(clean, use_cache=False).logits[:, :-1].float()
    # Use the diffusion eval forward on a clean block sequence. This is not AR
    # generation; all source positions are predicted jointly in one forward.
    noisy = clean.clone()
    noisy[supervised] = mask_id
    was_training = model.training
    model.eval()
    try:
        attention_mask = model.model.eval_mask(
            clean.shape[1], model.model.bd_size, 0).to(clean.device)
        hidden = model.model(input_ids=noisy, use_cache=False,
                             attention_mask=attention_mask,
                             block_size=model.model.bd_size).last_hidden_state
    finally:
        model.train(was_training)
    student_logits = model.lm_head(hidden)[:, :-1].float()
    valid = supervised[:, 1:]
    if not valid.any():
        return None
    log_student = torch.nn.functional.log_softmax(student_logits[valid] / temperature, dim=-1)
    teacher_probs = torch.nn.functional.softmax(teacher_logits[valid] / temperature, dim=-1)
    # Compute the KL as nonnegative cross-entropy minus teacher entropy in
    # float32; the low-level KL kernel can produce unstable gradients when
    # teacher probabilities underflow across a large vocabulary.
    cross_entropy = -(teacher_probs * log_student).sum(-1).mean()
    entropy = -(teacher_probs * teacher_probs.clamp_min(1e-12).log()).sum(-1).mean()
    return (cross_entropy - entropy).clamp_min(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--ar-teacher', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--length', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--retention-weight', type=float, default=.1)
    parser.add_argument('--mask-id', type=int, default=151665)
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
        probability = torch.rand((args.length + block - 1) // block, device='cuda') * .999 + .001
        mask = (torch.rand((len(probability), block), device='cuda') < probability[:, None]).reshape(-1)[:args.length]
        mask &= supervised[0]
        packed, labels = explicit_packed(clean, mask[None], supervised, mask_id=args.mask_id)
        optimizer.zero_grad(set_to_none=True)
        diffusion_loss, _ = native_loss(model, packed, labels)
        retention = retention_loss(model, teacher, clean, supervised, args.mask_id)
        if retention is None:
            continue
        loss = diffusion_loss + args.retention_weight * retention
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, diffusion=diffusion_loss.item(),
                                  retention=retention.item(), total=loss.item(),
                                  grad=norm.item())), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / 'training.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
