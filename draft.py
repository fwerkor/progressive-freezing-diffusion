"""Evaluate the same calibrated scores under model-induced corruption."""

from calibrate import calibrate
from pilot import *
import sys


@torch.no_grad()
def collect(net, split):
    data = corpus(split)
    torch.manual_seed(711)
    scores = []
    for _ in range(16):
        x, y = sample(data, 256)
        with torch.autocast("cuda", torch.bfloat16):
            draft_logits, _ = net(x, torch.full_like(y, MASK))
            z = draft_logits.argmax(-1)
            edit_logits, h = net(x, z)
        p = edit_logits.softmax(-1).gather(-1, z.unsqueeze(-1)).squeeze(-1)
        c = draft_logits.softmax(-1).amax(-1)
        scores.append(
            torch.stack(
                [torch.logit(1 - c, eps=1e-6), torch.logit(1 - p, eps=1e-6), h, (z != y).float()],
                -1,
            )
        )
    return torch.cat(scores).unbind(-1)


def run(seed):
    s = torch.load(f"runs/byte-{seed}.pt", map_location="cpu", weights_only=True)
    assert s["step"] == 6000
    net = Net().cuda()
    net.load_state_dict(s["model"])
    val = collect(net, "validation")
    test = collect(net, "test")
    bad = test[-1].cummax(1).values
    results = {"seed": seed, "mean_prefix": (1 - bad).sum(1).mean().item()}
    for j, name in enumerate(["draft", "softmax", "hazard"]):
        coeff = calibrate(val[j], val[-1])
        logsurvival = F.logsigmoid(-(coeff[0] * test[j] + coeff[1])).cumsum(1)
        out = {"coeff": coeff.tolist()}
        for c in [0.125, 0.25, 0.5, 1, 2, 4]:
            chosen = logsurvival.flatten().topk(int(len(bad) * c)).indices
            out[str(c)] = bad.flatten()[chosen].mean().item()
        results[name] = out
    # Fit only validation features, with and without the learned hazard.
    for width in (2, 3):
        train_x = torch.stack(val[:width], -1)
        train_y = val[-1]
        mask = train_y.cumsum(1) == train_y
        params = torch.zeros(width + 1, device="cuda", requires_grad=True)
        opt = torch.optim.LBFGS([params], max_iter=80, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            score = train_x @ params[:-1] + params[-1]
            loss = F.binary_cross_entropy_with_logits(score[mask], train_y[mask])
            loss.backward()
            return loss

        opt.step(closure)
        coeff = params.detach()
        logits = torch.stack(test[:width], -1) @ coeff[:-1] + coeff[-1]
        logsurvival = F.logsigmoid(-logits).cumsum(1)
        out = {"coeff": coeff.tolist()}
        for c in [0.125, 0.25, 0.5, 1, 2, 4]:
            chosen = logsurvival.flatten().topk(int(len(bad) * c)).indices
            out[str(c)] = bad.flatten()[chosen].mean().item()
        results[f"joint{width}"] = out
    print(seed, results["joint2"], results["joint3"])
    with open(f"runs/draft-{seed}.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    for seed in sys.argv[1:]:
        run(int(seed))
