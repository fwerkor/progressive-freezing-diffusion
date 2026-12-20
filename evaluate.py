"""Paired diagnostics and free-running rolling byte generation."""

from pilot import *


@torch.no_grad()
def run(seed=17, split="validation"):
    torch.manual_seed(711)
    state = torch.load(f"runs/byte-{seed}.pt", map_location="cpu", weights_only=True)
    net = Net().cuda()
    net.load_state_dict(state["model"])
    net.train()  # no dropout; avoid the fused inference path under autocast
    data = corpus(split)

    def predict(x, z):
        with torch.autocast("cuda", torch.bfloat16):
            logits, h = net(x, z)
        return logits.softmax(-1), h.sigmoid()

    diag = []
    for _ in range(16):
        x, y = sample(data, 256)
        z = y.clone()
        mask = torch.rand_like(y, dtype=torch.float) < 0.25
        z[mask] = z.roll(1, 0)[mask]
        prob, h = predict(x, z)
        conf, candidate = prob.max(-1)
        wrong = z != y
        diag.append(
            torch.stack(
                [
                    wrong,
                    candidate == y,
                    candidate != z,
                    h,
                    1 - prob.gather(2, z[:, :, None]).squeeze(-1),
                    conf,
                ],
                -1,
            )
        )
    wrong, hit, change, h, err, conf = torch.cat(diag).unbind(-1)
    out = dict(seed=seed, step=state["step"], split=split, initial_error=wrong.mean().item())
    for name, risk in [("softmax", err), ("hazard", h)]:
        # Select one prefix per example by pooling all prefix events at equal coverage.
        score = 1 - (1 - risk).cumprod(1)
        bad = wrong.cummax(1).values
        for k in [2, 4, 8]:
            ix = score.flatten().topk(k * len(score), largest=False).indices
            out[f"{name}_bad_at_{k}"] = bad.flatten()[ix].mean().item()
    for name, thr in [
        ("all", 0.0),
        ("flat", 0.5),
        ("age", torch.linspace(0.8, 0.2, W, device="cuda")),
    ]:
        edit = change * (conf >= thr)
        good = edit * hit * wrong
        harm = edit * (1 - wrong)
        out[name] = dict(
            repairs=int(good.sum()),
            damage=int(harm.sum()),
            final_error=(wrong + harm - good).mean().item(),
        )

    # Frozen prefix is never changed. Commit only leading visible, unchanged positions.
    x, y = sample(data, 256, P + 64)
    j = torch.arange(W, device="cuda")[None]
    for mode in ["block", "flat", "age", "risk", "selective", "selective_risk"]:
        buf = torch.cat([x, torch.full((len(x), 64 + W), MASK, device="cuda")], 1)
        pos = torch.zeros((len(x), 1), dtype=torch.long, device="cuda")
        calls = torch.zeros_like(pos)
        revisions = torch.zeros_like(pos)
        for t in range(128):
            live = pos < 64
            if not live.any():
                break
            calls += live
            prefix = buf.gather(1, pos + torch.arange(P, device="cuda"))
            ix = P + pos + j
            old = buf.gather(1, ix)
            prob, h = predict(prefix, old)
            c, a = prob.max(-1)
            threshold = 0.5 if mode == "flat" else torch.linspace(0.8, 0.2, W, device="cuda")
            new = torch.where((old == MASK) | (c >= threshold), a, old)
            if mode.startswith("selective"):
                # A stale suffix is re-masked whenever its left context changes.
                visible = old != MASK
                take = (c > 0.25) | (j == 0)
                replace = (h > 0.5) & (c > torch.linspace(0.4, 0.1, W, device="cuda"))
                new = torch.where(visible, torch.where(replace, a, old), torch.where(take, a, old))
                changed = (new != old) & visible
                stale = (changed.long().cumsum(1) - changed.long()) > 0
                new.masked_fill_(stale, MASK)
                ready = (new != MASK) & ((old == new) | (c > 0.5))
                if mode == "selective_risk":
                    ready &= (1 - torch.where(visible, h, 1 - c)).cumprod(1) > 0.5
                k = ready.long().cumprod(1).sum(1, keepdim=True).clamp(min=1)
            elif mode == "block":
                # Two-step confidence unmasking, eight positions per pass.
                indices = c.masked_fill(old != MASK, -1).topk(8, 1).indices
                new = old.scatter(1, indices, a.gather(1, indices))
                k = (new != MASK).all(1, keepdim=True).long() * W
            else:
                safe = new == old
                if mode == "risk":
                    safe &= (1 - h).cumprod(1) >= 0.5
                k = safe.long().cumprod(1).sum(1, keepdim=True)
                k = torch.maximum(k, (old[:, :1] != MASK).long())
            revisions += ((new != old) & (old != MASK) & (new != MASK)).sum(1, keepdim=True) * live
            buf.scatter_(1, ix, new)
            pos = (pos + k).clamp(max=64)
        assert (pos == 64).all()
        gen = buf[:, P : P + 64]
        assert (gen != MASK).all()
        out["roll_" + mode] = dict(
            bytes_per_call=64 / calls.float().mean().item(),
            reference_byte_match=(gen == y).float().mean().item(),
            revisions=revisions.float().mean().item(),
            repeated_4gram=(gen[:, 4:] == gen[:, :-4])
            .unfold(1, 4, 1)
            .all(-1)
            .float()
            .mean()
            .item(),
            example=bytes(gen[0].tolist()).decode(errors="replace"),
        )
    print(json.dumps(out, indent=2))
    with open(f"runs/{split}-{seed}-{state['step']}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]), sys.argv[2])
