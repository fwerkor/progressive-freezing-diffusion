"""Paired measurement on 96 new test starts using the same replay engine."""

import argparse
import json
import time

import torch
import torch.nn.functional as F
from core import BASE, ROOT, corpus, init
from graph import Replay
from transformers import AutoTokenizer


@torch.inference_mode()
def main(n, fast=False):
    engine = Replay
    if fast:
        from fast import FastReplay

        engine = FastReplay
    destination = ROOT / ("replication-fast.json" if fast else "replication.json")
    data = corpus("test")
    torch.manual_seed(811)
    ix = torch.randperm(len(data) - 128, device="cuda")[24 : 24 + n]
    targets = data[ix[:, None] + 64 + torch.arange(48, device="cuda")]
    prompts = data[ix[:, None] + torch.arange(64, device="cuda")]
    ref = init()
    records = []
    paths = (BASE, "runs/ar-2000", "runs/plain-2000", "runs/pfd-2000", "runs/retain-2000")
    for path in paths:
        model = ref if path == BASE else init(path)
        modes = (
            [("ar", 1.0)] if path in (BASE, "runs/ar-2000") else [("ratio", 0.1), ("sparse", 0.2)]
        )
        for mode, thr in modes:
            g = engine(model, mode, thr)
            a = g.run(prompts[:1])[0]
            g.run(prompts[1:2])
            b = g.run(prompts[:1])[0]
            assert torch.equal(a, b), "stale state"
            out, seconds, calls, edits = [], [], [], []
            for p in prompts.split(1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                y, k, e = g.run(p)
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - start)
                out.append(y)
                calls.append(k)
                edits.append(int(e))
            y = torch.cat(out)
            assert (y < 49152).all()
            x = torch.cat([prompts, y], 1)
            logits = ref(x[:, :-1], use_cache=False, logits_to_keep=48).logits[:, :, :49152].float()
            nll = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
            rep = [
                1 - len(set(zip(row, row[1:], row[2:], row[3:], strict=False))) / 45
                for row in y.tolist()
            ]
            match = (targets == y).long().cumprod(1).sum(1)
            r = dict(
                prefix=match.float().mean().item(),
                prefix_rows=match.tolist(),
                model=path,
                mode=mode,
                threshold=thr,
                n=n,
                count=48,
                tps=n * 48 / sum(seconds),
                tokens_per_call=n * 48 / sum(calls),
                edits=sum(edits),
                repeat4=sum(rep) / n,
                ref_nll=nll.mean().item(),
                seconds=seconds,
                calls=calls,
                ref_nll_rows=nll.tolist(),
                repeat_rows=rep,
                examples=AutoTokenizer.from_pretrained(BASE).batch_decode(y[:2]),
            )
            print(json.dumps({k: v for k, v in r.items() if not isinstance(v, list)}))
            records.append(r)
            destination.write_text(json.dumps(records, indent=2))
            del g
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("--fast", action="store_true", help="Use BF16 SmolLM2 Triton kernels")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.n, args.fast)
