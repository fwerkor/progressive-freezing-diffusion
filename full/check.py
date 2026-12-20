from core import *
from decode import window, ar, DynamicCache


@torch.inference_mode()
def check(path):
    model = init(path).float()
    torch.backends.cuda.matmul.allow_tf32 = False
    n = mask_id(model)
    x = torch.randint(0, n, (1, P + T + 1), device="cuda")
    z = torch.full((T // W, W), n, device="cuda", dtype=torch.long)
    ref = packed(model, x, z, layout())
    y = x.clone()
    y[:, P + 1 :] = 123
    delta = (ref[0] - packed(model, y, z, layout())[0]).abs().max().item()
    assert delta == 0, delta
    cache = DynamicCache()
    for k in [0, 2, 5, 8, 11]:
        p = x[:, : P + 1 + k]
        a = window(model, p, z[:1], cache)
        b = window(model, p, z[:1])
        assert cache.get_seq_length() == p.size(1) - 1
        print(
            "cache",
            k,
            "max logit delta",
            float((a - b).abs().max()),
            "agreement",
            float((a.argmax(-1) == b.argmax(-1)).float().mean()),
        )
        assert torch.allclose(a, b, atol=0.003, rtol=0.0005)
    changed = z.clone()
    changed[0, 3] = 417
    v = packed(model, x, changed, layout())
    assert (ref[1:] == v[1:]).all()
    d = (ref[0, 0] - v[0, 0]).abs().max().item()
    assert d > 0
    print("future leakage delta", delta, "right-context sensitivity", d)


if __name__ == "__main__":
    import sys

    torch.manual_seed(3)
    check(sys.argv[1])
