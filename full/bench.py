"""Batch-one rolling generation, synchronized wall time, independent AR scoring."""

from core import *
from decode import decode
import time
import json
import sys
import torch.nn.functional as F


@torch.inference_mode()
def run(split, n, count, paths, sweep=False):
    torch.manual_seed(811)
    data = corpus(split)
    ix = torch.randperm(len(data) - 128, device="cuda")[:n]
    prompts = data[ix[:, None] + torch.arange(64, device="cuda")]
    reference = init()
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    records = []
    for path in paths:
        model = reference if path == BASE else init(path)
        modes = ["ar"] if path == BASE else ["block2", "rolling", "age", "fixed", "single"]
        modes = [(mode, 0.55) for mode in modes]
        if sweep and path != BASE:
            modes = [
                ("ratio", 0.10),
                ("ratio", 0.20),
                ("ratio", 0.35),
                ("eager", 0.12),
                ("age", 0.15),
            ]
        for mode, threshold in modes:
            decode(model, prompts[:1], 8, mode)
            out = []
            times = []
            calls = []
            edits = []
            for p in prompts.split(1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y, c, e = decode(model, p, count, mode, threshold)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
                assert (y < mask_id(model)).all()
                out.append(y)
                calls.append(c)
                edits.append(e)
            y = torch.cat(out)
            x = torch.cat([prompts, y], 1)
            logits = (
                reference(x[:, :-1], use_cache=False, logits_to_keep=count)
                .logits[:, :, :49152]
                .float()
            )
            nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
            rep = [
                1 - len(set(zip(row, row[1:], row[2:], row[3:]))) / (count - 3)
                for row in y.tolist()
            ]
            r = dict(
                model=path,
                mode=mode,
                threshold=threshold,
                split=split,
                n=n,
                count=count,
                tps=n * count / sum(times),
                tokens_per_call=n * count / sum(calls),
                edits=sum(edits),
                repeat4=sum(rep) / n,
                ref_nll=nll.mean().item(),
                seconds=times,
                calls=calls,
                examples=tokenizer.batch_decode(y[:2]),
            )
            print(
                json.dumps(
                    {k: v for k, v in r.items() if k not in ["seconds", "calls", "examples"]}
                )
            )
            records.append(r)
            (ROOT / (f"sweep-{split}.json" if sweep else f"bench-{split}.json")).write_text(
                json.dumps(records, indent=2)
            )
        del model


if __name__ == "__main__":
    sweep = "--sweep" in sys.argv
    if sweep:
        sys.argv.remove("--sweep")
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:], sweep)
