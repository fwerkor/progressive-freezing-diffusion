"""Control for the scale of token scores by fitting an affine logit map."""

from pilot import *


@torch.no_grad()
def collect(net, split):
    data = corpus(split)
    batches = []
    torch.manual_seed(711)
    for _ in range(16):
        x, y = sample(data, 256)
        z = y.clone()
        mask = torch.rand_like(y, dtype=torch.float) < 0.25
        z[mask] = z.roll(1, 0)[mask]
        with torch.autocast("cuda", torch.bfloat16):
            logits, h = net(x, z)
        p = logits.softmax(-1).gather(-1, z.unsqueeze(-1)).squeeze(-1)
        batches.append(torch.stack([torch.logit(1 - p, eps=1e-6), h, (z != y).float()], -1))
    return torch.cat(batches).unbind(-1)


def calibrate(logits, y):
    risk = y.cumsum(1) == y
    coeff = torch.tensor([1.0, 0.0], device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([coeff], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits((coeff[0] * logits + coeff[1])[risk], y[risk])
        loss.backward()
        return loss

    opt.step(closure)
    return coeff.detach()


def run(seed):
    s = torch.load(f"runs/byte-{seed}.pt", map_location="cpu", weights_only=True)
    assert s["step"] == 6000
    net = Net().cuda()
    net.load_state_dict(s["model"])
    val = collect(net, "validation")
    test = collect(net, "test")
    bad = test[2].cummax(1).values
    results = {}
    for j, name in enumerate(["softmax", "hazard"]):
        coeff = calibrate(val[j], val[2])
        logsurvival = F.logsigmoid(-(coeff[0] * test[j] + coeff[1])).cumsum(1)
        out = {"coeff": coeff.tolist()}
        for c in [2, 4, 8]:
            chosen = logsurvival.flatten().topk(len(bad) * c).indices
            out[str(c)] = bad.flatten()[chosen].mean().item()
        results[name] = out
    print(seed, results)
    with open(f"runs/calibration-{seed}.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    import sys

    for seed in sys.argv[1:]:
        run(int(seed))
