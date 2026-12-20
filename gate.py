"""Estimate gains of joint suffix edits under contiguous prefix utility."""

from adapter import *
import sys


@torch.no_grad()
def collect(split, n, net, w):
    h, y, first = features(split, n)
    ids = torch.from_numpy(np.fromfile("runs/" + split + ".ids", np.int32, n)).cuda().long()
    tops = torch.from_numpy(np.fromfile("runs/" + split + ".top", np.int32, n)).cuda().long()
    i = torch.arange(n, device="cuda")
    i = i[(i % 256 >= 15) & (i % 256 < 256 - K)]
    # This reference is evaluation-only. After the first error all later positions are ignored.
    oracle = tops[i[:, None] + torch.arange(K, device="cuda")]
    ctx = ids.view(-1, 256)[i // 256]
    context_end = i % 256
    out = []
    for start in range(0, len(i), 64):
        sl = slice(start, start + 64)
        z = torch.full_like(y[sl], -1)
        logits, _ = net(h[sl], z, w)
        top = logits.argmax(2)
        draft = torch.cat([first[sl, None], top], 1)
        rev, risk = net(h[sl], draft, w)
        corrected = torch.cat([first[sl, None], rev.argmax(2)], 1)
        out.append(
            (draft, corrected, risk.sigmoid(), logits.softmax(2).amax(2), rev.softmax(2).amax(2))
        )
    a, b, r, c, d = [torch.cat(t) for t in zip(*out)]
    # Search only inside the visible prefix. Anchor the lookup on the first prediction.
    pos = torch.arange(256, device="cuda")[None, :]
    rows = torch.arange(len(y), device="cuda")
    valid = (pos + 3 <= context_end[:, None]) & (ctx == first[:, None])
    length = valid.long()
    for j in range(1, 13):
        valid = valid & (pos >= j) & (ctx.roll(j, 1) == ctx[rows, context_end - j + 1, None])
        length += valid
    best, at = length.flip(1).max(1)
    at = 255 - at
    copy = ctx.gather(1, (at[:, None] + torch.arange(4, device="cuda")).clamp(max=255))
    copy = torch.where(best[:, None] > 0, copy, a)
    assert (copy[:, 0] == a[:, 0]).all()
    f = torch.cat(
        [
            r,
            c,
            d,
            (a == b).float(),
            (a == copy).float(),
            (b == copy).float(),
            best[:, None] / 5,
            (context_end[:, None] - at[:, None]) / 256,
        ],
        1,
    )
    return f, torch.stack([a, b, copy, oracle], 1), y


def score(pred, y):
    return (pred == y[:, None, :]).float().cumprod(-1).sum(-1)


def run(n, split):
    torch.manual_seed(27)
    w = projection(sys.argv[1])
    model = Adapter().cuda()
    model.load_state_dict(torch.load(f"runs/qwen4-pfd-{n}-17.pt", weights_only=True)["state"])
    x, a, y = collect("train", n, model, w)
    gain = score(a, y)[:, 1:3] - score(a, y)[:, :1]
    gate = nn.Sequential(nn.Linear(x.size(1), 32), nn.SiLU(), nn.Linear(32, 2)).cuda()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.004)
    for _ in range(500):
        ix = torch.randint(len(y), (512,), device="cuda")
        loss = F.mse_loss(gate(x[ix]), gain[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(gate.state_dict(), f"runs/gate-{n}.pt")
    with torch.no_grad():
        x, a, y = collect(split, 4096, model, w)
        g = gate(x)
        pick = F.pad(g, (1, 0), value=0.0).argmax(1)
        sel = a[torch.arange(len(a)), pick]
        fixed = torch.where(x[:, 22:23] >= 0.4, a[:, 2], a[:, 0])
        aa = torch.cat([a, sel[:, None], fixed[:, None]], 1)
        s = score(aa, y)
        metrics = {
            "rows": n,
            "split": split,
            "n": len(y),
            "selections": pick.bincount(minlength=3).tolist(),
        }
        for j, key in enumerate(["draft", "revise", "lookup", "ar_reference", "gate", "lookup2"]):
            metrics[key] = dict(
                prefix=s[:, j].mean().item(),
                acc=(aa[:, j] == y).float().mean(0).tolist() if j != 3 else None,
                better=int((s[:, j] > s[:, 0]).sum()),
                worse=int((s[:, j] < s[:, 0]).sum()),
            )
        print(json.dumps(metrics))
        with open(f"runs/gate-{n}-{split}.json", "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    run(int(sys.argv[2]), sys.argv[3])
