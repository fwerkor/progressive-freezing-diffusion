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

## Implementation staging

The first Qwen4 prototype is text-only and uses a full-sequence packed training
path, not incremental KV-cache decoding. Full-attention layers receive an
explicit clean/noisy block-causal mask. Linear-attention and PLE layers use a
separate committed-state/tentative-block interface; their tentative state is
discarded on revision and merged only at commitment. Until those two interfaces
are implemented and tested, Qwen4 training must not be started by simply
reusing the Qwen2.5 Fast-dLLM model class.

Linear attention itself is not made bidirectional. Its recurrent update remains
causal inside a tentative block, but the whole tentative representation can be
revised and discarded before commitment. Claiming bidirectional Gated DeltaNet
would be a different architecture and would need a separate AR-conversion
training study. Full-attention blocks may be bidirectional; linear-attention
blocks use isolated tentative recurrent state instead.

The differentiable segmented prototype now passes two numerical invariants:
clean-prefix-only changes cannot affect the current noisy block through a noisy
prefix, and clean convolution context plus clean SSM state reproduces the
continuous clean forward exactly (max absolute difference 0 in the test). A
noisy prefix is a convolution context only; it is never the initial SSM state
for the next block.

The first two-layer packed prototype exposed a real violation: changing a noisy
token in block 1 changed block 2 outputs, although block 2 should condition on
the clean block 1. Packed full-sequence execution is therefore not sufficient
for Qwen4 linear attention. Training must execute linear-attention blocks
separately with clean-prefix recurrent state and an isolated tentative block;
full-sequence packed execution is reserved for the QSA/full-attention path.
