import argparse
import time
import json
import torch.nn.functional as F
from core import *


def train(steps, batch_size, seed, name, repair, causal=False, keep=0.0, full_window=0.2, teacher_data=None):
    torch.manual_seed(seed)
    data = corpus("train")
    if teacher_data:
        teacher = torch.load(teacher_data, weights_only=True).flatten().long().cuda()
        data = torch.cat((data, teacher))
    model = init(train=True)
    args = layout()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-5, steps, pct_start=0.07)
    it = torch.arange(P + T + 1, device="cuda")
    slots = torch.arange(W, device="cuda")[None]
    print(
        "tokens",
        len(data),
        "trainable",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    start = time.monotonic()
    for step in range(1, steps + 1):
        x = data[torch.randint(len(data) - P - T, (batch_size, 1), device="cuda") + it]
        y = x[:, P + 1 :].reshape(-1, W)
        m = mask_id(model)
        u = torch.rand((len(y), 1), device="cuda")
        holes = torch.rand_like(y, dtype=torch.float) < u
        if step % 3 == 1:
            holes = slots >= torch.randint(W, (len(y), 1), device="cuda")
        if torch.rand((), device="cuda") < full_window:
            holes.fill_(True)
        z = y.masked_fill(holes, m)
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            if step % 4 == 0:
                cut = torch.randint(1, W, (len(y), 1), device="cuda")
            if repair and not causal and step % 4 == 0:
                # Earlier noisy slots are self-generated, with no access to the hidden targets.
                with torch.no_grad():
                    draft = packed(model, x, torch.full_like(y, m), args)[:, :, :m].argmax(-1)
                z = torch.where(slots < cut, draft, z)
            if causal:
                # Keep all RNG draws above identical between the arms.
                logits = model(x[:, :-1], use_cache=False, logits_to_keep=T).logits
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            else:
                logits = packed(model, x, z, args)
                err = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(
                    y
                )
                # Preserve visible correct conditioning tokens as well as
                # reconstructing masked ones. This reduces self-inflicted
                # corruption during progressive freezing.
                weight = (z != y).float() + keep * (z == y).float()
                if repair and step % 4 == 0:
                    # A correct self-prediction is evidence in favor of keeping that token.
                    weight = torch.where((slots < cut) & (z == y), keep, weight)
                weight[:, -1] = 1
                weight *= torch.linspace(1.5, 0.5, W, device="cuda")
                loss = (weight * err).sum() / weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1:
            assert all(p.grad is not None for p in model.parameters())
        opt.step()
        sch.step()
        if step == 1 or step % 100 == 0:
            print(
                step,
                round(loss.item(), 4),
                round(norm.item(), 2),
                round(time.monotonic() - start, 1),
                torch.cuda.max_memory_allocated() // 2**20,
            )
        if step in (500, steps):
            dest = ROOT / f"{name}-{step}"
            save(model, dest)
            (dest / "training.json").write_text(
                json.dumps(
                    dict(
                        steps=step,
                        total_steps=steps,
                        batch=batch_size,
                        seed=seed,
                        repair=repair and not causal,
                        causal=causal,
                        keep=keep,
                        source_revision=(Path(BASE) / "revision").read_text(),
                        window=W,
                        loss=loss.item(),
                    )
                )
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="pfd")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--no-repair", action="store_true")
    p.add_argument("--causal", action="store_true")
    p.add_argument("--keep", type=float, default=0.0)
    p.add_argument("--full-window", type=float, default=0.2)
    p.add_argument("--teacher-data")
    a = p.parse_args()
    train(a.steps, a.batch, a.seed, a.name, not a.no_repair, a.causal, a.keep, a.full_window, a.teacher_data)
