"""Four-token discrete denoising head conditioned on a frozen Qwen4 prefix."""

import argparse
import glob
import time
import os
import json
import numpy as np
import gguf
import torch
from torch import nn
import torch.nn.functional as F

K = 4


def projection(pattern):
    for file in sorted(glob.glob(pattern)):
        for t in gguf.GGUFReader(file).tensors:
            if t.name == "output.weight":
                assert list(t.shape) == [2048, 248320]
                return torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type)).to(
                    "cuda", torch.bfloat16
                )
    raise ValueError("missing Qwen4 output.weight")


def features(split, n):
    assert n % 256 == 0
    base = "runs/" + split
    for ext, width in [("f32", 2048), ("ids", 1), ("top", 1)]:
        assert os.path.getsize(base + "." + ext) >= n * width * 4

    def load(ext, dtype, count):
        return torch.from_numpy(np.fromfile(base + "." + ext, dtype, count)).cuda()

    h = load("f32", np.float32, n * 2048).view(n, -1)
    ids = load("ids", np.int32, n).long()
    top = load("top", np.int32, n).long()
    # Same 256-token segment, minimum context 16. No feature past the boundary.
    idx = torch.arange(n, device="cuda")
    idx = idx[(idx % 256 >= 15) & (idx % 256 < 256 - K)]
    return h[idx], ids[idx[:, None] + torch.arange(1, K + 1, device="cuda")], top[idx]


class Adapter(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d))
        self.tokens = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d))
        self.pos = nn.Parameter(torch.randn(1, K, d) * 0.15)
        self.body = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d, 4, 2 * d, 0.0, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ],
            nn.LayerNorm(d),
        )
        self.up = nn.Linear(d, 2048, bias=False)
        self.hazard = nn.Linear(d, 1)
        self.gate = nn.Parameter(torch.tensor([0.45, 0.32, 0.25]))

    def forward(self, h, z, w):
        tok = self.tokens(w[z.clamp_min(0)].float()) * (z >= 0).unsqueeze(-1)
        f = self.body(self.context(h)[:, None] + tok + self.pos)
        r = self.up(f[:, 1:]) + self.gate[None, :, None] * h[:, None]
        return (r.bfloat16() @ w.T).float(), self.hazard(f).float().squeeze(-1)


@torch.no_grad()
def evaluate(model, w, val):
    all_rows = []
    for h, y, first in zip(*(a.split(32) for a in val)):
        z = torch.full_like(y, -1)
        scores = []
        for t in range(2):
            logits, risk = model(h, z, w)
            v = torch.cat([first[:, None], logits.argmax(-1)], 1)
            scores.append(v)
            z = v
        all_rows.append(torch.stack([y, first[:, None].expand_as(y), *scores], 1).cpu())
    y, base, draft, rev = torch.cat(all_rows).unbind(1)

    def metrics(a):
        return dict(
            hit=(a == y).float().mean(0).tolist(),
            prefix=(a == y).long().cumprod(1).sum(1).float().mean().item(),
        )

    return dict(
        n=len(y),
        repeat_first=metrics(base),
        parallel=metrics(draft),
        second_pass=metrics(rev),
        repairs=int(((draft != y) & (rev == y)).sum()),
        damage=int(((draft == y) & (rev != y)).sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("glob")
    p.add_argument("--rows", type=int, default=8192)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    w = projection(a.glob)
    train = features("train", a.rows)
    val = features("validation", 4096)
    overlap = ((val[0][:256].bfloat16() @ w.T).argmax(1) == val[2][:256]).float().mean().item()
    print("projection agreement", overlap, flush=True)
    assert overlap > 0.90
    model = Adapter().cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0004, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, 0.0004, a.steps, pct_start=0.1)
    name = f"runs/qwen4-pfd-{a.rows}-{a.seed}"
    start = time.time()
    for step in range(1, a.steps + 1):
        ix = torch.randint(len(train[0]), (32,), device="cuda")
        h, y, first = (t[ix] for t in train)
        z = torch.full_like(y, -1)
        if step % 2 == 0:
            with torch.no_grad():
                z[:, 1:] = model(h, z, w)[0].argmax(-1)
                z[:, 0] = first
            if step % 4 == 0:
                z = torch.where(torch.rand_like(z, dtype=torch.float) < 0.5, y, z)
        logits, hazard = model(h, z, w)
        wrong = (y != z) & (z >= 0)
        active = (wrong.long().cumsum(1) == wrong.long()) & (z >= 0)
        cls = F.binary_cross_entropy_with_logits(hazard, wrong.float(), reduction="none")
        loss = F.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten()) + (
            cls * active
        ).sum() / active.sum().clamp_min(1)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        sched.step()
        if step == 1 or step % 100 == 0:
            print(step, loss.item(), time.time() - start, flush=True)
    torch.save(
        dict(state=model.state_dict(), rows=a.rows, seed=a.seed, steps=a.steps), name + ".pt"
    )
    model.load_state_dict(torch.load(name + ".pt", weights_only=True)["state"])
    result = dict(
        rows=a.rows, steps=a.steps, seed=a.seed, agreement=overlap, **evaluate(model, w, val)
    )
    print(json.dumps(result))
    with open(name + ".json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
