"""Paired steady-state timings and exact output checks on the Pilot 03 prompts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
import triton
from core import corpus, init
from fast import FastReplay
from graph import Replay


def measure(engine, prompt):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    tokens, calls, edits = engine.run(prompt)
    torch.cuda.synchronize()
    us = round((time.perf_counter_ns() - start) / 1000)
    # Inspect the whole state (including draft tokens beyond the output) outside timing.
    return us, (tokens, calls, edits, engine.t, engine.ids, engine.ages)


@torch.inference_mode()
def benchmark(model, prompts, mode, threshold, rounds):
    engines = [Replay(model, mode, threshold), FastReplay(model, mode, threshold)]
    for g in engines:
        for p in prompts[:4].split(1):
            g.run(p)
    rows = []
    for r in range(rounds):
        elapsed = [[], []]
        digest = hashlib.sha256()
        calls = edits = 0
        for i, p in enumerate(prompts.split(1)):
            state = [None, None]
            first = (r + i) % 2
            for index in (first, 1 - first):
                us, state[index] = measure(engines[index], p)
                elapsed[index].append(us)
            for key, old, new in zip(
                ("tokens", "calls", "edits", "frontier", "draft", "ages"), *state, strict=True
            ):
                if not (old == new if isinstance(old, int) else torch.equal(old, new)):
                    raise AssertionError(f"{mode} round={r} prompt={i} {key} mismatch")
            y, k, e = state[0][:3]
            digest.update(y.cpu().numpy().tobytes())
            calls += k
            edits += int(e)
        tps = [len(prompts) * 48 * 1e6 / sum(row) for row in elapsed]
        row = dict(
            reference_us=elapsed[0],
            optimized_us=elapsed[1],
            reference_tps=tps[0],
            optimized_tps=tps[1],
            speedup=tps[1] / tps[0],
            calls=calls,
            edits=edits,
            output_sha256=digest.hexdigest(),
        )
        print(
            mode,
            r,
            round(tps[0], 1),
            round(tps[1], 1),
            round(row["speedup"], 3),
            calls,
            edits,
            flush=True,
        )
        if rows and row["output_sha256"] != rows[0]["output_sha256"]:
            raise AssertionError("output drift between rounds")
        rows.append(row)
    return dict(
        mode=mode,
        threshold=threshold,
        rounds=rows,
        speedup=sum(sum(r["reference_us"]) for r in rows)
        / sum(sum(r["optimized_us"]) for r in rows),
    )


def run(args):
    data = corpus("test")
    torch.manual_seed(811)
    ix = torch.randperm(len(data) - 128, device="cuda")[24 : 24 + args.n]
    prompts = data[ix[:, None] + torch.arange(64, device="cuda")]
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        triton=triton.__version__,
        seed=811,
        starts=ix.tolist(),
        length_in=64,
        length_out=48,
        batch=1,
        results=[],
    )
    for mode, threshold in [("ar", 1.0), ("ratio", 0.10), ("sparse", 0.20)]:
        path = "runs/ar-2000" if mode == "ar" else "runs/plain-2000"
        result = benchmark(init(path), prompts, mode, threshold, args.rounds)
        report["results"].append(dict(path=path, **result))
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/engine.json"))
    args = parser.parse_args()
    if min(args.n, args.rounds) < 1:
        parser.error("positive n and rounds required")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
