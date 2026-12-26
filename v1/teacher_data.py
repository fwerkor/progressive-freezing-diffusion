"""Create offline AR-teacher continuations for pure diffusion distillation."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--prefix", type=int, default=32)
    parser.add_argument("--continuation", type=int, default=64)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    data = torch.load(Path(args.data) / "train.pt", weights_only=True).long()
    generator = torch.Generator(device="cuda").manual_seed(1701)
    starts = torch.randint(
        len(data) - args.prefix, (args.rows,), device="cuda", generator=generator
    )
    prompts = data.cuda()[starts[:, None] + torch.arange(args.prefix, device="cuda")]
    rows = []
    for prompt in prompts.split(8):
        with torch.inference_mode():
            output = model.generate(
                prompt,
                max_new_tokens=args.continuation,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        rows.append(output.cpu())
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(rows).to(torch.int32), path)
    print(path, torch.cat(rows).shape)


if __name__ == "__main__":
    main()
