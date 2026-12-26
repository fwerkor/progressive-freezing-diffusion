# Strong pure-diffusion controls

## Models

- `nvidia/Efficient-DLM-4B`, CC BY-NC 4.0, research-only control.
- `Efficient-Large-Model/Fast_dLLM_v2_1.5B`, Apache-2.0, initialized from Qwen2.5-1.5B-Instruct. Its official recipe uses approximately 1B fine-tuning tokens; this is not comparable to the small WikiText pilots.

These models are used to test PFD incremental decoding, not presented as PFD-trained weights.

## Measured reproduction

On one idle RTX A6000, batch one, BF16, greedy generation:

- Efficient-DLM-4B with 64 output tokens, block length 32, 64 denoising steps and threshold 0.9 produced coherent text with NFE=64.
- Fast-dLLM v2 1.5B produced coherent instruction-following text with `small_block_size=8`, `threshold=0.9`, `max_new_tokens=128`.
- Five alternating Fast-dLLM runs after warmup: baseline median 0.988 s, window-unique median 0.994 s; both used 390 forward calls and produced identical tokens.
- Window-unique on earlier small PFD checkpoints did not improve repetition and sometimes reduced throughput. On the strong Fast-dLLM control it preserved high-threshold outputs but is not a speed result.
- On 16 paired prompts with Fast-dLLM v2 1.5B, the strict window-unique rule removed all measured block-boundary adjacent repeats (13 to 0 in the recorded run), but left forward-call count unchanged. Vectorizing the rule improved measured throughput from 90.34 to 91.21 tok/s on the same A6000, about 0.96%, with identical tokens and calls. This is an engineering micro-optimization, not the required 3x result.
- The official Fast-dLLM generator has an additional block-boundary model-predicted seed and can stop early on EOS. PFD strict mode does not silently add that seed. Comparisons therefore report official-protocol and strict-pure-diffusion protocol separately.

## Research implication

PFD revisions must be evaluated on strong diffusion trajectories. Unrestricted revisions of visible candidates caused severe degradation. Disabling revision reproduced the Efficient-DLM baseline exactly. Therefore later PFD training must explicitly support tentative-token revision; a sampler-only claim is insufficient.

The final target remains direct conversion of open AR models, with independent task-quality non-inferiority and >=3x end-to-end throughput. Strong diffusion models are controls and debugging aids, not substitutes for those deliverables.
