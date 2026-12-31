"""Native AR-to-PFD training with progressive-prefix masking."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.native_trajectory import explicit_packed
from v1.train_native_trajectory import native_loss


def progressive_mask(length, block, supervised, progress, device):
    """Reveal a prefix in each response block and mask its suffix."""
    masked = torch.zeros(length, dtype=torch.bool)
    blocks = torch.arange(length, device=device) // block
    # Larger revealed prefixes become more common as training progresses.
    maximum = max(1, int(1 + progress * (block - 1)))
    reveals = torch.randint(0, maximum + 1, (int(blocks.max()) + 1,), device=device)
    positions = torch.arange(length, device=device) % block
    return (positions >= reveals[blocks]) & supervised


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=1701)
    p.add_argument('--instruction-data', action='store_true')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--native-mask', action='store_true')
    p.add_argument('--progressive-probability', type=float, default=1.0)
    p.add_argument('--resume', type=Path)
    p.add_argument('--reset-scheduler', action='store_true',
                   help='start a fresh optimizer and lr schedule when branching from a checkpoint')
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--accumulate', type=int, default=1)
    p.add_argument('--warmup', type=int, default=0)
    p.add_argument('--mask-id', type=int, default=None,
                   help='must match the mask token used during decoding')
    p.add_argument('--tokenizer', type=Path,
                   help='tokenizer for optional deterministic native quality probes')
    p.add_argument('--quality-every', type=int, default=0,
                   help='run three pure-diffusion quality probes every N steps; 0 disables')
    p.add_argument('--quality-tokens', type=int, default=64)
    p.add_argument('--quality-keep-best', type=Path,
                   help='save a standalone model whenever the quality probe improves')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().train()
    if args.mask_id is None:
        args.mask_id = getattr(model.config, 'pfd_mask_token_id', 151665)
    model.gradient_checkpointing_enable()
    rows = None
    if args.instruction_data:
        rows = torch.load(args.train, weights_only=True)
        ids = torch.arange(len(rows))
    else:
        ids = torch.load(args.train, weights_only=True).long()
    starts = torch.randint(len(ids) - (1 if rows is not None else args.length) + 1,
                           (args.steps,), generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: min(1.0, (update + 1) / max(1, args.warmup))
        if args.warmup and update < args.warmup else 1.0)
    start_step = 0
    if args.resume and args.resume.exists():
        checkpoint = torch.load(args.resume, weights_only=True)
        model.load_state_dict(checkpoint['model'])
        if not args.reset_scheduler:
            optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint and not args.reset_scheduler:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start_step = checkpoint['step']
        if start_step >= args.steps:
            raise ValueError(
                f'resume step {start_step} >= total steps {args.steps}; '
                'use a larger --steps value for continuation'
            )
        print(json.dumps(dict(resume=str(args.resume), step=start_step)), flush=True)
    quality_tokenizer = None
    if args.quality_every:
        if args.tokenizer is None:
            p.error('--quality-every requires --tokenizer')
        from transformers import AutoTokenizer
        quality_tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer, trust_remote_code=True, local_files_only=True)
    best_quality = float('inf')
    block = model.model.bd_size
    for step, start in enumerate(starts.tolist(), 1):
        if step <= start_step:
            continue
        if rows is not None:
            row = rows[start % len(rows)]
            if len(row['ids']) != args.length or len(row['supervised']) != args.length:
                raise ValueError(
                    f'instruction row {start % len(rows)} has lengths '
                    f'{len(row["ids"])}/{len(row["supervised"])}, expected {args.length}'
                )
            clean = torch.tensor(row['ids'], device='cuda')[None]
            supervised = torch.tensor(row['supervised'], device='cuda')
        else:
            clean = ids[start:start + args.length][None].cuda()
            supervised = torch.arange(args.length, device='cuda') >= block
        if args.native_mask or torch.rand((), device=clean.device) >= args.progressive_probability:
            count = (args.length + block - 1) // block
            probability = torch.rand(count, device=clean.device) * 0.999 + 0.001
            mask = (torch.rand((count, block), device=clean.device) < probability[:, None]).reshape(-1)[:args.length]
            mask &= supervised
        else:
            mask = progressive_mask(args.length, block, supervised, step / args.steps, clean.device)
        if not supervised.any():
            continue
        packed, labels = explicit_packed(
            clean, mask[None], supervised[None], mask_id=args.mask_id)
        if (step - 1) % args.accumulate == 0:
            optimizer.zero_grad(set_to_none=True)
        loss, _ = native_loss(model, packed, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite diffusion loss at step {step}')
        (loss / args.accumulate).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step % args.accumulate == 0:
            optimizer.step()
            scheduler.step()
        update = step // args.accumulate
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(json.dumps(dict(step=step, update=update, loss=loss.item(), grad=norm.item(),
                                  lr=optimizer.param_groups[0]['lr'],
                                  revealed=int((~mask & supervised).sum()),
                                  supervised=int(supervised.sum()),
                                  memory_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)
        if (quality_tokenizer is not None
                and (step % args.quality_every == 0 or step == args.steps)):
            from v1.fastdllm_pfd import generate_pfd_fastdllm
            was_training = model.training
            model.eval()
            quality = []
            with torch.no_grad():
                for prompt in ('List ten colors.', 'Write a short poem about the moon.',
                               'Describe a peaceful forest in three sentences.'):
                    text = quality_tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': prompt}], tokenize=False,
                        add_generation_prompt=True)
                    prompt_ids = quality_tokenizer(text, return_tensors='pt').input_ids.cuda()
                    generated, stats = generate_pfd_fastdllm(
                        model, prompt_ids, max_new_tokens=args.quality_tokens,
                        block_size=block, small_block_size=8, mask_id=args.mask_id,
                        threshold=.9, native_seed=True, stop_token=None,
                        use_block_cache=True, max_blocks=2, return_stats=True)
                    raw = generated[0, prompt_ids.shape[1]:].tolist()
                    grams = list(zip(raw, raw[1:], raw[2:], raw[3:]))
                    repeat4 = 1 - len(set(grams)) / max(1, len(grams))
                    quality.append(dict(prompt=prompt, repeat4=repeat4,
                                        calls=stats['calls']))
            mean_repeat4 = sum(item['repeat4'] for item in quality) / len(quality)
            if args.quality_keep_best is not None and mean_repeat4 < best_quality:
                best_quality = mean_repeat4
                args.quality_keep_best.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(args.quality_keep_best, safe_serialization=True)
                (args.quality_keep_best / 'quality.json').write_text(json.dumps(dict(
                    step=step, update=update, mean_repeat4=mean_repeat4,
                    quality=quality), indent=2) + '\n')
            model.train(was_training)
            print(json.dumps(dict(step=step, update=update, quality=quality,
                                  mean_repeat4=mean_repeat4,
                                  best_quality=best_quality,
                                  quality_calls=sum(item['calls'] for item in quality))), flush=True)
        if step % args.save_every == 0 and step != args.steps:
            checkpoint = args.output.with_suffix(f'.checkpoint-{step}.pt')
            torch.save(dict(step=step, update=update, model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict()), checkpoint)
            # Keep only the two newest resumable states. Final model artifacts
            # are saved separately and are never deleted by this rotation.
            previous = args.output.with_suffix(f'.checkpoint-{step - 2 * args.save_every}.pt')
            if previous.exists():
                previous.unlink()
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True)
    (args.output / 'training.json').write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == '__main__':
    main()
