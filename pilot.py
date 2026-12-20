"""Byte-level rolling discrete denoising on WikiText-2."""

import argparse
import glob
import os
import time
import torch
from torch import nn
import torch.nn.functional as F
import pyarrow.parquet as pq

P, W, MASK = 64, 16, 256


def corpus(split):
    paths = glob.glob(
        os.path.expanduser(
            f"~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/{split}*.parquet"
        )
    )
    assert len(paths) == 1, paths
    raw = "".join(pq.read_table(paths[0])["text"].to_pylist()).encode()
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to("cuda").long()


def sample(data, n, size=P + W):
    start = torch.randint(len(data) - size + 1, (n, 1), device=data.device)
    return (data[start + torch.arange(size, device=data.device)]).split([P, size - P], 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        d = 192
        self.embed = nn.Embedding(257, d)
        self.pos = nn.Parameter(torch.randn(1, P + W, d) * 0.02)
        self.body = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    d, 6, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(5)
            ],
            nn.LayerNorm(d),
        )
        self.out = nn.Linear(d, 257)

    def forward(self, prefix, noisy):
        h = self.body(self.embed(torch.cat([prefix, noisy], 1)) + self.pos)
        z = self.out(h[:, -W:]).float()
        return z[:, :, :256], z[:, :, 256]


def train(steps, seed):
    torch.manual_seed(seed)
    model = Net().cuda()
    data = corpus("train")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0006, steps, pct_start=0.06)
    t = time.time()
    for step in range(1, steps + 1):
        x, y = sample(data, 128)
        j = torch.arange(W, device="cuda")[None, :]
        length = torch.randint(0, W + 1, (len(x), 1), device="cuda")
        masked = j >= length
        z = y.masked_fill(masked, MASK)
        if step % 2 == 0:
            # Mix clean spans with the model's own plausible mistakes.
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                draft = model(x, torch.full_like(y, MASK))[0].argmax(-1)
            alt = draft
        else:
            alt = y.roll(1, 0)
        replace = (torch.rand_like(y, dtype=torch.float) < 0.35) & ~masked
        z = torch.where(replace, alt, z)
        with torch.autocast("cuda", torch.bfloat16):
            logits, err = model(x, z)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        # Predict the first incorrect visible byte through conditional hazards.
        wrong = (z != y) & ~masked
        at_risk = (wrong.long().cumsum(1) - wrong.long() == 0) & ~masked
        hazard = F.binary_cross_entropy_with_logits(err, wrong.float(), reduction="none")
        loss = (ce * torch.where(z == y, 0.15, 1.0)).mean() + (
            hazard * at_risk
        ).sum() / at_risk.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 250 == 0 or step == steps:
            print(step, loss.item(), round(time.time() - t, 2), flush=True)
            torch.save(
                dict(model=model.state_dict(), step=step, seed=seed), f"runs/byte-{seed}.tmp"
            )
            os.replace(f"runs/byte-{seed}.tmp", f"runs/byte-{seed}.pt")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    train(args.steps, args.seed)
