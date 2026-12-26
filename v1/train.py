"""Short-budget pure-diffusion conversion ablations; no AR inference verifier."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# The shared research machines may contain an expired cached HF OAuth token.
# Public model downloads must not send it implicitly; publication uses an
# explicit, separately validated credential instead.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
from datasets import load_dataset
from transformers import AutoTokenizer

from v1.masking import positional_mask
from v1.model import attach_mask_position_embedding, freeze_backbone_for_diffusion, load_base, save_checkpoint
from v1.packed import pack_windows, window_layout, window_logits


def prepare_data(base: str, revision: str | None, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    for split in ("train", "validation", "test"):
        path = root / f"{split}.pt"
        if path.exists():
            continue
        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
        text = "\n".join(rows)
        ids = tokenizer(text, add_special_tokens=False).input_ids
        torch.save(torch.tensor(ids, dtype=torch.int32), path)
    return {s: torch.load(root / f"{s}.pt", weights_only=True).long().cuda() for s in ("train", "validation", "test")}


def sample_batch(data, batch, prefix, windows, width, generator):
    length = prefix + windows * width + 1
    starts = torch.randint(len(data) - length, (batch,), device=data.device, generator=generator)
    return data[starts[:, None] + torch.arange(length, device=data.device)]


def shifted_logits(model, tokens, corrupted, prefix, width, pos, bias):
    """Pilot-compatible shift control, within the same packed architecture."""
    batch, windows, w = corrupted.shape
    anchors = tokens[:, prefix : prefix + windows * width : width]
    shifted = torch.cat((anchors[:, :, None], corrupted[:, :, :-1]), dim=-1)
    ids = pack_windows(tokens, shifted, prefix, width)
    result = model(
        input_ids=ids,
        attention_mask=bias.to(model.dtype),
        position_ids=pos,
        use_cache=False,
        logits_to_keep=windows * width,
    )
    return result.logits.reshape(batch, windows, w, -1)


def train(args):
    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    run = Path(args.output)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    data = prepare_data(args.base, args.revision, Path(args.data))["train"]
    model = load_base(args.base, args.revision, train=True)
    if args.mask_position:
        model = attach_mask_position_embedding(model)
    if args.adapter_only:
        model = freeze_backbone_for_diffusion(model)
    teacher_model = None
    if args.teacher_loss:
        from transformers import AutoModelForCausalLM
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.teacher or args.base,
            revision=args.revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda().eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, args.steps, pct_start=0.05, final_div_factor=20
    )
    mask_id = model.config.mask_token_id
    model.config.pfd_shift = args.shift
    model.config.pfd_half_life = args.half_life
    model.config.pfd_clean_loss = args.clean_loss
    pos, bias = window_layout(args.prefix, args.windows, args.width, torch.device("cuda"))
    history = []
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        tokens = sample_batch(data, args.batch, args.prefix, args.windows, args.width, generator)
        # The noisy rows contain the target positions themselves. Supervise
        # the same positions, not the AR next-token suffix shifted by one.
        targets = tokens[:, args.prefix : -1].reshape(args.batch, args.windows, args.width)
        if args.identity:
            holes = torch.zeros_like(targets, dtype=torch.bool)
            times = torch.ones((args.batch * args.windows,), device=targets.device)
        else:
            holes, times = positional_mask(
                args.batch * args.windows, args.width, args.half_life, targets.device, generator
            )
            if args.max_noise < 1.0:
                # Curriculum: early steps see only a bounded corruption
                # fraction, so identity is retained while denoising is learned.
                noise = torch.rand_like(times) * args.max_noise
                count = (noise * args.width).round().long().clamp(1, args.width)
                order = torch.rand_like(holes, dtype=torch.float32).argsort(dim=-1, descending=True)
                holes = torch.zeros_like(holes)
                holes.scatter_(1, order, torch.arange(args.width, device=targets.device)[None] < count[:, None])
                times = noise
            if args.full_window_probability > 0:
                # Parallel generation requires whole-window denoising, not
                # only random local repairs. A fraction of examples contain
                # a fully masked future window with visible-token identity
                # supervision on the other windows.
                full = torch.rand((args.batch, args.windows, 1), device=targets.device) < args.full_window_probability
                full = full.expand(-1, -1, args.width)
                holes = holes.reshape_as(targets) | full
                holes = holes.reshape(-1, args.width)
                times = torch.where(
                    full[:, :, 0].reshape(-1), torch.ones_like(times), times
                )
            if args.sequential_trajectory:
                # Train a denoising trajectory: a random visible prefix of
                # each window conditions the remaining masked suffix. This
                # gives later positions the same kind of context they receive
                # during progressive freezing, rather than independent guesses.
                visible_count = torch.randint(
                    0, args.width, (args.batch, args.windows, 1), device=targets.device
                )
                suffix = torch.arange(args.width, device=targets.device)[None, None] >= visible_count
                holes = holes.reshape_as(targets) | suffix
                holes = holes.reshape(-1, args.width)
                times = torch.where(
                    suffix.reshape(-1, args.width).any(-1),
                    torch.ones_like(times), times
                )
        corrupted = targets.masked_fill(holes.reshape_as(targets), mask_id)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            if args.shift:
                logits = shifted_logits(model, tokens, corrupted, args.prefix, args.width, pos, bias)
            else:
                logits = window_logits(model, tokens, corrupted, args.prefix, args.width)
            if args.dedup_trajectory and step % args.dedup_every == 0:
                from v1.decode import remask_duplicate_proposals
                with torch.no_grad():
                    draft = logits[..., :mask_id].argmax(-1)
                    proposal = torch.where(holes.reshape_as(targets), draft, corrupted)
                    proposal, duplicates = remask_duplicate_proposals(
                        proposal, mask_id, holes.reshape_as(targets)
                    )
                    # Retain target supervision on newly remasked duplicates.
                    window_duplicates = duplicates.reshape(args.batch, args.windows, -1).any(-1)
                    times = torch.maximum(times, window_duplicates.reshape(-1).float())
                corrupted = proposal
                holes = (proposal == mask_id).reshape(-1, args.width)
                logits = window_logits(model, tokens, corrupted, args.prefix, args.width)
            loss_tokens = F.cross_entropy(
                logits.float().flatten(0, 2), targets.flatten(), reduction="none"
            ).reshape_as(targets)
            # Standard masked diffusion: visible clean tokens are conditioning
            # evidence, not corruption. Do not train the model to rewrite a
            # token that is already known to be correct.
            # Only masked positions are denoising targets. Visible clean
            # tokens are conditioning evidence and receive zero CE weight.
            if args.visible_loss:
                # Progressive freezing requires visible tokens to remain
                # reliable conditioning evidence. Supervise identity on
                # visible tokens and reconstruction on masked tokens.
                weights = torch.where(
                    holes.reshape_as(targets),
                    torch.ones_like(targets, dtype=torch.float32),
                    torch.full_like(targets, args.visible_loss, dtype=torch.float32),
                )
            else:
                weights = (
                    torch.ones_like(targets, dtype=torch.float32)
                    if args.identity
                    else holes.reshape_as(targets).float()
                )
            weights = weights / times.reshape(
                args.batch, args.windows, 1
            ).clamp_min(0.05)
            diffusion_loss = (weights * loss_tokens).sum() / weights.sum().clamp_min(1)
            clean_loss = torch.tensor(0.0, device="cuda")
            if args.clean_loss:
                clean = model(
                    input_ids=tokens[:, :-1], use_cache=False
                ).logits[:, -args.windows * args.width :]
                clean_loss = F.cross_entropy(clean.float().flatten(0, 1), targets.flatten())
            loss = diffusion_loss + args.clean_loss * clean_loss
            if args.diversity_loss:
                # Encourage distinct unresolved-position distributions. The
                # penalty is applied only to masked positions and vanishes
                # when their probabilities are genuinely different.
                masked_probs = logits[..., :mask_id].softmax(-1)
                mask = holes.reshape_as(targets).unsqueeze(-1).float()
                pooled = (masked_probs * mask).sum(2) / mask.sum(2).clamp_min(1)
                target_diversity = 1.0 - pooled.pow(2).sum(-1)
                loss = loss - args.diversity_loss * target_diversity.mean()
            if args.teacher_loss:
                # Offline AR-teacher distillation. The teacher is never part
                # of the student sampler or final model; it only supplies a
                # clean next-token distribution for masked future windows.
                with torch.no_grad():
                    teacher_logits = teacher_model(
                        input_ids=tokens[:, :-1], use_cache=False
                    ).logits[:, -args.windows * args.width :].reshape(
                        args.batch, args.windows, args.width, -1
                    )
                # Distillation is activated only on fully masked windows;
                # random local masks retain the ordinary reconstruction CE.
                if 'full' in locals():
                    selected = full[:, :, 0]
                else:
                    selected = torch.zeros((args.batch, args.windows), dtype=torch.bool, device=targets.device)
                if selected.any():
                    student = logits[selected][..., : teacher_logits.shape[-1]].float().log_softmax(-1)
                    target = teacher_logits[selected].float().log_softmax(-1)
                    distill = F.kl_div(student, target, log_target=True, reduction="batchmean")
                    loss = loss + args.teacher_loss * distill
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % args.log_every == 0:
            record = {
                "step": step,
                "loss": loss.item(),
                "diffusion_loss": diffusion_loss.item(),
                "clean_loss": clean_loss.item(),
                "grad_norm": norm.item(),
                "seconds": time.monotonic() - start,
                "memory_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
            history.append(record)
            (run / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            print(json.dumps(record), flush=True)
        if step in (args.checkpoint_every, args.steps):
            destination = run / f"checkpoint-{step}"
            save_checkpoint(model, args.base, str(destination), args.revision)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--revision")
    p.add_argument("--data", default="data/wikitext2")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--prefix", type=int, default=32)
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--shift", action="store_true")
    p.add_argument("--half-life", type=float)
    p.add_argument("--clean-loss", type=float, default=0.0)
    p.add_argument("--identity", action="store_true")
    p.add_argument("--max-noise", type=float, default=1.0)
    p.add_argument("--visible-loss", type=float, default=0.0)
    p.add_argument("--full-window-probability", type=float, default=0.0)
    p.add_argument("--teacher-loss", type=float, default=0.0)
    p.add_argument("--teacher")
    p.add_argument("--adapter-only", action="store_true")
    p.add_argument("--sequential-trajectory", action="store_true")
    p.add_argument("--dedup-trajectory", action="store_true")
    p.add_argument("--dedup-every", type=int, default=4)
    p.add_argument("--mask-position", action="store_true")
    p.add_argument("--diversity-loss", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--checkpoint-every", type=int, default=1000000)
    train(p.parse_args())


if __name__ == "__main__":
    main()
