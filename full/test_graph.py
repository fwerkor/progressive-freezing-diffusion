"""Check static replay logits against uncached prefix computation, including an 8-slot jump."""

from graph import Replay
from core import *
from decode import window


@torch.inference_mode()
def check():
    torch.manual_seed(72)
    model = init("runs/pfd-2000").float()
    torch.backends.cuda.matmul.allow_tf32 = False
    g = Replay(model, "ratio", 0.2)
    prompt = torch.randint(0, 49152, (1, 64), device="cuda")
    g.prompt.copy_(prompt)
    g.g0.replay()
    state = torch.randint(0, 49152, (1, g.limit), device="cuda")
    state[:, :64] = prompt
    for n in (64, 72, 73, 78, 86):
        # New drafts share the already committed history.
        state[:, n:] = torch.randint_like(state[:, n:], high=49152)
        g.t.fill_(n)
        pos = g.t - g.w - g.extra + g.delta
        logits = g.forward(state.index_select(1, pos), pos, g.t - 1)
        expected = window(model, state[:, :n], state[:, n : n + W])
        err = float((expected - logits).abs().max())
        print(n, err)
        torch.testing.assert_close(expected, logits, atol=0.003, rtol=0.0005)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
