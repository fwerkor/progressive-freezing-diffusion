"""Exercise both cache paths with synthetic jumps and repeated requests on CUDA."""

import torch
from core import init
from fast import FastReplay
from graph import Replay


@torch.inference_mode()
def check(mode):
    ar = mode == "ar"
    model = init("runs/ar-2000" if ar else "runs/plain-2000")
    engines = (Replay(model, mode, 0.1), FastReplay(model, mode, 0.1))
    ref, fast = engines
    state = torch.randint(0, 49152, (1, ref.limit), device="cuda")
    prompt = state[:, : ref.n]
    for g in engines:
        g.prompt.copy_(prompt)
        g.prefill()

    t = ref.n
    for advance in [1] * 9 if ar else [8, 1, 7, 2, 6, 3, 5, 4, 8]:
        state[:, t:] = torch.randint_like(state[:, t:], high=49152)
        state[:, t + 1 :: 3] = 49152
        logits = []
        for g in engines:
            g.t.fill_(t)
            pos = g.t - g.w - g.extra + g.delta
            logits.append(g.forward(state.index_select(1, pos), pos, g.t - 1))
        torch.testing.assert_close(*logits, rtol=0, atol=0)
        t += advance

    # Alternate prompts to catch stale cache data and compare grouped dispatch.
    other = torch.randint_like(prompt, high=49152)
    first = None
    for p in (prompt, other, prompt):
        result = ref.run(p)
        got = fast.run(p)
        torch.testing.assert_close(result, got, rtol=0, atol=0)
        if p is prompt:
            if first is None:
                first = got
            else:
                torch.testing.assert_close(first, got, rtol=0, atol=0)
    print(mode, "passed")


if __name__ == "__main__":
    torch.manual_seed(72)
    with torch.cuda.stream(torch.cuda.Stream()):
        check("ar")
        check("ratio")
