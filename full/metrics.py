"""Fixed held-out prefixes, all-mask joint prediction and self-revision."""

from core import *
from decode import ar, window
import sys, json
import torch.nn.functional as F


@torch.inference_mode()
def evaluate(path, split):
    model = init(path)
    m = mask_id(model)
    data = corpus(split)
    torch.manual_seed(71)
    starts = torch.randperm(len(data) - P - T, device="cuda")[:256]
    rows = []
    for batch in starts.split(8):
        x = data[batch[:, None] + torch.arange(P + T + 1, device="cuda")]
        y = x[:, P + 1 :].reshape(-1, W)
        z = torch.full_like(y, m)

        def predict(draft):
            logits = packed(model, x, draft, layout())[:, :, :m].float()
            c, a = logits.softmax(-1).max(-1)
            return a, c, F.cross_entropy(logits.transpose(1, 2), y, reduction="none")

        draft, conf, ce = predict(z)
        rev, rc, _ = predict(draft)
        # Lower right-hand thresholds are evaluated only on tentative positions.
        age = torch.linspace(0.75, 0.25, W, device="cuda")
        updated = torch.where(rc >= age, rev, draft)
        causal = model(x[:, :-1], use_cache=False, logits_to_keep=T).logits[:, :, :m].float()
        greedy = causal.argmax(-1).view_as(y)
        nll = F.cross_entropy(causal.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        rows.append(torch.stack([y, draft, rev, updated, greedy, ce, nll], 0).cpu())
    y, draft, rev, updated, greedy, ce, nll = torch.cat(rows, 1).unbind()

    def stat(a):
        return {
            "hit": (a == y).float().mean(0).tolist(),
            "prefix": (a == y).long().cumprod(1).sum(1).float().mean().item(),
            "repair": int(((draft != y) & (a == y)).sum()),
            "damage": int(((draft == y) & (a != y)).sum()),
        }

    r = dict(
        model=path,
        split=split,
        windows=len(y),
        first=stat(draft),
        second=stat(rev),
        position=stat(updated),
        causal_prefix=(greedy == y).long().cumprod(1).sum(1).float().mean().item(),
        mask_nll=ce.mean(0).tolist(),
        causal_nll=nll.mean().item(),
    )
    print(json.dumps(r))
    (ROOT / (Path(path).name + "-" + split + ".json")).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    for path in sys.argv[2:]:
        evaluate(path, sys.argv[1])
