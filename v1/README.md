# PFD v1 — pure diffusion only

PFD v1 is a **pure diffusion language model**. Its released inference path does not use an autoregressive model to draft or verify tokens, does not perform per-token AR fallback, and does not use speculative decoding. An AR checkpoint is only the initialization and an evaluation baseline. Any teacher model is used offline during training and is absent from generation.

## Release gates

- **Capability:** on a frozen, disjoint suite of language modeling, reasoning, coding and long-form generation tasks, PFD must meet preregistered non-inferiority margins against the exact original base checkpoint. Report task-level scores, confidence intervals and generated examples; a reference-token match is not sufficient.
- **Speed:** at least 3x end-to-end output throughput over ordinary original AR decoding on the same GPU, batch size, precision, prompts and output lengths. Measure prefill, every denoising pass, cache updates and host synchronization. Include official optimized AR/MTP and strong pure-diffusion baselines, but never include them in PFD inference.
- **Purity:** no target verifier, no AR correction and no AR loop hidden inside a block. Within a block, multiple tentative positions are denoised jointly and may be revised before progressive freezing commits a prefix.
- **Reproducibility:** multiple training seeds on small models, disjoint validation/test selection, committed per-example results, exact base revisions, training data and complete configuration.

## Research sequence

1. Reproduce Pilot 03 and isolate losses due to shifted prediction, masking distribution and training on random rather than on-policy corruption.
2. Ablate no-shift current-token prediction, position-dependent masking and knowledge-preservation loss using block-causal clean-prefix attention and bidirectional current windows.
3. Train on the model's own denoising trajectories with progressive prefix freezing. Use no AR verifier at any point in the sampler.
4. Expand only after free-running quality and downstream tasks improve, then train Qwen4-35B-A3B and additional open AR models.
5. Publish only checkpoints that pass all gates as final PFD-v1. Negative or exploratory results remain labeled as such.

## Relation to Pilot 03

Pilot 03 was a negative result for unrestricted shifted-window conversion: mask-only dense generation was fast but degraded quality, while self-draft repair did not fix it. Those results and code remain in `full/` and `results/full/` as controls, not as evidence for the final claim.

## Strong pure-diffusion baselines

The research branch also evaluates PFD sampling on NVIDIA Efficient-DLM-4B and
Fast-dLLM v2 1.5B. These are third-party pretrained diffusion controls, not PFD
results or redistributed final weights. Fast-dLLM v2 is Apache-2.0 and is
initialized from Qwen2.5-1.5B-Instruct. At threshold 0.9, the optional
window-unique rule preserved tested outputs exactly, with no measured forward
count reduction. It is not evidence of speedup or final model quality.
