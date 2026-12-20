"""Offline nonparametric Qwen4 control, training-only bank with prefix-internal fallback."""

from adapter import *
import sys


@torch.no_grad()
def run(n, split):
    h, targets, _ = features("train", n)
    query, y, first = features(split, 4096)
    # A memory key is an observed prefix representation plus its actual next ID.
    # Only the prediction of the frozen model is available on the query side.
    bank = F.normalize(h).half()
    vals = []
    for q, f in zip(F.normalize(query).half().split(128), first.split(128)):
        sim = q @ bank.T
        ok = targets[:, 0][None, :] == f[:, None]
        sim.masked_fill_(~ok, -2.0)
        score, ids = sim.max(1)
        vals.append((score, ids))
    score, ids = [torch.cat(v) for v in zip(*vals)]
    retrieved = targets[ids]
    ctx = (
        torch.from_numpy(np.fromfile("runs/" + split + ".ids", np.int32, 4096))
        .long()
        .cuda()
        .view(-1, 256)
    )
    i = torch.arange(4096, device="cuda")
    i = i[(i % 256 >= 15) & (i % 256 < 256 - K)]
    ctx = ctx[i // 256]
    end = i % 256
    rows = torch.arange(len(i), device="cuda")
    pos = torch.arange(256, device="cuda")[None, :]
    ok = (pos + 3 <= end[:, None]) & (ctx == first[:, None])
    length = ok.long()
    for j in range(1, 13):
        ok = ok & (pos >= j) & (ctx.roll(j, 1) == ctx[rows, end - j + 1, None])
        length += ok
    best, at = length.flip(1).max(1)
    local = ctx.gather(1, (255 - at[:, None] + torch.arange(4, device="cuda")).clamp(max=255))
    repeat = first[:, None].expand_as(y)
    nearest = torch.where((score > -2)[:, None], retrieved, repeat)
    out = {"rows": n, "split": split, "n": len(i), "bank_match": (score > -2).sum().item()}
    for name, pred in [
        ("nearest", nearest),
        ("local", torch.where(best[:, None] > 0, local, repeat)),
        ("local_then_bank", torch.where(best[:, None] > 0, local, nearest)),
        ("long_local_then_bank", torch.where(best[:, None] > 1, local, nearest)),
    ]:
        assert (pred[:, 0] == first).all()
        hits = (pred == y).float()
        out[name] = dict(prefix=hits.cumprod(1).sum(1).mean().item(), acc=hits.mean(0).tolist())
    print(json.dumps(out))
    with open(f"runs/memory-{n}-{split}.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
