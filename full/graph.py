"""CUDA graph replay with an exact sliding cache refresh. Fixed prompt and output lengths."""

import json
import sys
import time

import torch
import torch.nn.functional as F
from core import BASE, ROOT, W, corpus, init
from transformers import AutoTokenizer, StaticCache


class Replay:
    def __init__(self, model, mode, threshold):
        self.mode = mode
        self.model = model
        self.w = 1 if mode == "ar" else W
        self.extra = int(mode != "ar")
        self.threshold = threshold
        self.n = 64
        self.size = 48
        self.limit = self.n + self.size + W * 2
        self.cache = self.make_cache()
        self.prompt = torch.zeros((1, self.n), dtype=torch.long, device="cuda")
        self.ids = torch.full((1, self.limit), 49152, device="cuda", dtype=torch.long)
        self.ages = torch.zeros_like(self.ids)
        self.t = torch.full((1,), self.n, device="cuda", dtype=torch.long)
        self.edits = torch.zeros_like(self.t)
        self.keys = torch.arange(self.limit, device="cuda")
        self.delta = torch.arange(2 * self.w - 1 + self.extra, device="cuda")
        self.offset = torch.arange(self.w, device="cuda")
        self.prefill()
        self.step()
        self.g0 = torch.cuda.CUDAGraph()
        self.g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g0):
            self.prefill()
        self.prefill()
        with torch.cuda.graph(self.g1):
            self.step()

    def make_cache(self):
        return StaticCache(config=self.model.config, max_cache_len=self.limit)

    def forward(self, x, pos, anchor):
        # No suffix token can affect a cached row before the anchor.
        frontier = torch.where(pos >= anchor, anchor + self.w - 1, pos)
        allow = self.keys[None, :] <= frontier[:, None]
        mask = torch.zeros_like(allow, dtype=self.model.dtype).masked_fill_(~allow, -torch.inf)
        return (
            self.model(
                x,
                attention_mask=mask[None, None],
                position_ids=pos[None],
                cache_position=pos,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=self.w,
            )
            .logits[:, :, :49152]
            .float()
        )

    def prefill(self):
        self.ids.fill_(49152)
        self.ages.zero_()
        self.edits.zero_()
        self.ids[:, : self.n].copy_(self.prompt)
        self.t.fill_(self.n)
        self.forward(
            self.prompt[:, : self.n - self.w - self.extra],
            self.keys[: self.n - self.w - self.extra],
            self.t - 1,
        )

    def step(self):
        # Refresh W+1 inputs including the previous and new anchors, plus W-1 noisy inputs.
        # An advance of at most W cannot leave a gap in the clean cache.
        pos = self.t - self.w - self.extra + self.delta
        x = self.ids.index_select(1, pos)
        logits = self.forward(x, pos, self.t - 1)
        ix = self.t + self.offset
        if self.mode == "ar":
            self.ids.index_copy_(1, ix, logits.argmax(-1))
            self.t.add_(1)
            return
        conf, choice = logits.softmax(-1).max(-1)
        old = self.ids.index_select(1, ix)
        age = self.ages.index_select(1, ix)
        visible = old != 49152
        margin = logits.amax(-1) - logits.gather(-1, old.clamp_max(49151).unsqueeze(-1)).squeeze(-1)
        revise = visible & (margin > 0.15 * age.float())
        floor = 0.06 if self.mode == "ratio" else self.threshold
        fill = (~visible) & ((conf >= floor) | (self.offset == 0))
        new = torch.where(revise | fill, choice, old)
        self.edits.add_(revise.sum())
        age = torch.where(new == 49152, 0, torch.where(new == old, age + 1, 1))
        self.ids.index_copy_(1, ix, new)
        self.ages.index_copy_(1, ix, age)
        joint = torch.where(self.offset == 0, 1.0, conf).cumprod(1)
        ok = (self.offset == 0) | ((new == choice) & (joint >= self.threshold))
        self.t.add_(ok.long().cumprod(1).sum())

    def run(self, p):
        self.prompt.copy_(p)
        self.g0.replay()
        calls = 0
        while True:
            self.g1.replay()
            calls += 1
            if self.t.item() >= self.n + self.size:
                break
            assert calls < self.size
        return self.ids[:, self.n : self.n + self.size].clone(), calls, self.edits.clone()


@torch.inference_mode()
def main(n, control=False, extended=False):
    data = corpus("test")
    torch.manual_seed(811)
    ix = torch.randperm(len(data) - 128, device="cuda")[:n]
    prompts = data[ix[:, None] + torch.arange(64, device="cuda")]
    ref = init()
    records = []
    paths = (BASE, "runs/ar-2000") if control else (BASE, "runs/pfd-2000", "runs/plain-2000")
    if extended:
        paths = ("runs/ar-2000", "runs/plain-2000", "runs/pfd-2000", "runs/retain-2000")
    for path in paths:
        model = ref if path == BASE else init(path)
        modes = (
            [("ar", 1.0)]
            if path == BASE or control
            else [("ratio", 0.10), ("ratio", 0.20), ("ratio", 0.35)]
        )
        if extended:
            modes = (
                [("ar", 1.0)]
                if path == "runs/ar-2000"
                else [("ratio", 0.20), ("sparse", 0.2), ("sparse", 0.35)]
            )
        for mode, thr in modes:
            g = Replay(model, mode, thr)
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
            r = dict(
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
            (
                ROOT
                / (
                    "extended-test.json"
                    if extended
                    else ("graph-ar.json" if control else "graph-test.json")
                )
            ).write_text(json.dumps(records, indent=2))
            del g
        del model


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main(int(sys.argv[1]), "--control" in sys.argv, "--extended" in sys.argv)
