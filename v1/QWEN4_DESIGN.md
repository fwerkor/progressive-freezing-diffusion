# Qwen4 PFD state model

Qwen4 needs more than a bidirectional attention mask. Its text model contains
three different kinds of stateful computation:

1. **Qwen sparse attention (QSA)** has K/V and compressed-index caches.
2. **Gated DeltaNet linear attention** has recurrent convolution/SSM state.
3. **Per-layer n-gram embedding (PLE)** is conditioned on token history and can
   update cache state.

PFD separates every one of these into a committed state and a tentative block
state. A noisy token at position `j` may affect tentative queries at positions
`i` inside the same block, including `i < j`, but must not mutate the committed
state seen by earlier blocks. Only after a token or block is frozen may its
state be merged into the committed cache.

## Invariants

- Clean-prefix outputs are bitwise unchanged by appending a noisy block.
- Tentative-block queries can see the clean prefix and their current noisy
  block, never clean targets from a future block.
- Revising a tentative token invalidates only tentative state, not committed
  cache state.
- Commit order is monotone. Once committed, a prefix is never recomputed from
  a later noisy prediction.
- MTP is not used for PFD generation. It is measured only as an official AR
  strong baseline.

These invariants apply to QSA, linear attention, and PLE, not only ordinary
full attention. A small state-machine test will precede Qwen4 weight training.
