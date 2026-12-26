"""Evaluate actual pure-diffusion generations and matched AR references."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.decode import RollingDiffusion
from v1.model import load_base
from v1.train import prepare_data


def repetition(row):
    grams = list(zip(row, row[1:], row[2:], row[3:]))
    return 1 - len(set(grams)) / max(1, len(grams))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--data", default="data/wikitext2")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--output-tokens", type=int, default=48)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--floor", type=float, default=0.2)
    p.add_argument("--joint", type=float, default=0.2)
    p.add_argument("--window-unique", action="store_true")
    p.add_argument("--no-force-first", action="store_true")
    p.add_argument("--seed", type=int, default=811)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = load_base(args.checkpoint)
    scorer = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    data = prepare_data(args.base, None, Path(args.data))["test"]
    starts = torch.randperm(len(data) - 128, device="cuda")[: args.n]
    prompts = data[starts[:, None] + torch.arange(64, device="cuda")]
    records = []
    for prompt in prompts:
        started = time.perf_counter()
        decoder = RollingDiffusion(
            model,
            width=args.width,
            floor=args.floor,
            joint=args.joint,
            window_unique=args.window_unique,
            force_first=not args.no_force_first,
        )
        output = decoder.generate(prompt[None], args.output_tokens)
        completion = output[0, 64:].tolist()
        if model.config.mask_token_id in completion:
            raise RuntimeError("pure diffusion returned an unfilled mask token")
        assert len(completion) == args.output_tokens
        assert (output[0, :64] == prompt).all()
        with torch.inference_mode():
            reference_logits = scorer(prompt[None], use_cache=False).logits[0, -1]
            first_match = int((output[0, 64] == reference_logits.argmax()).item())
            score = scorer(output[:, :-1], use_cache=False, logits_to_keep=args.output_tokens).logits
            nll = F.cross_entropy(score[0].float(), output[0, 64:]).item()
        records.append({
            "text": tokenizer.decode(completion),
            "repeat4": repetition(completion),
            "nll": nll,
            "seconds": decoder.stats.seconds,
            "tps": args.output_tokens / decoder.stats.seconds,
            "denoising_calls": decoder.stats.denoising_calls,
            "edits": decoder.stats.edits,
            "first_match": first_match,
        })
    result = {
        "checkpoint": args.checkpoint,
        "base": args.base,
        "n": args.n,
        "width": args.width,
        "floor": args.floor,
        "joint": args.joint,
        "window_unique": args.window_unique,
        "force_first": not args.no_force_first,
        "pure_diffusion": True,
        "mean_repeat4": sum(r["repeat4"] for r in records) / args.n,
        "mean_nll": sum(r["nll"] for r in records) / args.n,
        "mean_tps": sum(r["tps"] for r in records) / args.n,
        "aggregate_tps": args.n * args.output_tokens / sum(r["seconds"] for r in records),
        "mean_first_match": sum(r["first_match"] for r in records) / args.n,
        "rows": records,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    for row in records[:2]:
        print("SAMPLE:", repr(row["text"]))


if __name__ == "__main__":
    main()
