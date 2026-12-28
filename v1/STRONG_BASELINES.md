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
- After matching native seed, cache, shifted-logit, EOS, and block-count semantics, PFD reproduced the official generator token-for-token on all eight paired prompts. Three interleaved runs measured 90.04 tok/s officially and 93.46 tok/s for PFD, with 93.79 tok/s for window-unique. These small runtime differences are not the required 3x speedup.
- On repetition-prone prompts and larger windows, window-unique corrected outputs such as `ten colors colors` to `ten colors` and improved list structure, at a measured throughput cost of roughly 4–8%. It can also remove user-requested repetitions, so it must remain a configurable sampler policy rather than an unconditional default.
- A 300-step WikiText LoRA on native explicit trajectories did not improve generation. Full-weight and 0.1-weight duplicate-remasking variants still produced repetition on poetry; they are negative controls, not accepted PFD weights. Future trajectory training must use task-matched data and an original-loss control before scaling.
- A whole-block continuous-prefix sampler occasionally committed two to four tokens in one pass, but then collapsed to one tentative reveal per pass and generated severe repetition (96–99 forwards for the tested output). Disabling tentative reveals prevented progress. Thus multi-token PFD commitment must be trained explicitly; changing only the inference rule is not sufficient.
- Direct Qwen2.5-0.5B conversion was tested with a 2,000-step native-mask stage followed by 1,000 mixed progressive-prefix steps. Ordinary generation learned a short coherent prefix but long generations degraded; continuous-prefix generation still collapsed. Masked-position accuracy was about 42–57% in the first progressive pilot, not merely a threshold-calibration issue. These small checkpoints are negative controls and are not release candidates.
- A subsequent oracle-prefix trajectory collector did not produce trustworthy supervision: its shifted-target diagnostics were inconsistent and low accuracy was dominated by protocol mismatch. It is not used for training. No trajectory-distillation claim is made.
- A separate clean-prefix natural-text pilot also failed to produce coherent multi-token commits. This eliminates chat-template mismatch as the sole explanation. At this stage, short AR-to-diffusion conversion is not a validated route to the final model; the remaining credible approach is to adapt a pretrained strong block-diffusion model with tightly controlled on-policy PFD scheduling.
- On-policy adaptation showed that the first PFD step can advance 3–8 tokens, but subsequent draft-conditioned predictions repeat badly. A clean-commit recheck either rejected all advances or left the draft-contaminated trajectory unchanged. It is rejected: it does not solve the problem and risks becoming token-by-token verification. Multi-token commitment must be learned jointly in the native noisy-window trajectory.
- Stable-prefix scheduling produced large numerical advances but the text remained repetitive. Prediction stability is not semantic correctness, so it is not accepted as a quality-preserving scheduler. Direct noisy-window LoRA also failed to repair the draft-conditioned trajectory. Sampler-only multi-token PFD is therefore rejected for the current pretrained model family.
- Direct masked-suffix and joint-probability LoRA objectives did not improve the first eight direct predictions, which remained `They are they,,,,` with low confidence. The lightweight adaptation route is closed. A viable multi-token PFD model needs an explicit block-level joint predictor/planner or a substantially different full training objective, not another sampler rule or small adapter.
- The first block-level planner prototype also failed to reduce loss or improve generation; it is not a validated solution. Remaining optimization work must preserve the native denoising trajectory exactly and reduce redundant window forwards rather than alter the model's conditioning distribution.
- Reusing logits across sub-block updates is invalid because every unmask changes the conditioning state of all remaining positions. It is not implemented. Current strong-model efficiency is therefore limited by its native denoising trajectory, not by an obvious redundant-forward optimization.

## Official conversion recipe versus early pilots

Fast-dLLM v2's 1.5B recipe uses 6,000 steps, context length 2,048, batch 256,
block size 32, learning rate 2e-5, 500 warmup steps and a LLaMA-Nemotron
post-training subset. This is about 3.15B training tokens on 64 A100 GPUs.
Early PFD pilots used short 128–256 token contexts and tiny effective batches;
their negative results are not evidence against the official AR-to-diffusion
conversion recipe. A Nemotron 2,048-token pilot with warmup and effective batch
32 has now been started to evaluate the correct training distribution within
the available A6000 budget. It is not claimed to be an exact full-recipe
reproduction.

## Data and prototype correctness audits

Two implementation errors were caught before accepting any model result:

- The Qwen4 tiny trainer initially used the mask ID as its target, producing an
  invalid near-zero loss. It now supervises `clean[:, 4:]` and contains an
  explicit target assertion and a clean-future leakage test. The earlier
  near-zero-loss checkpoint is invalid and is not used.
- Instruction preprocessing initially marked padding as supervised. This made
  the loss fall while free generation collapsed. Padding is now excluded and
  empty-response samples are skipped. The affected runs are negative controls,
  not accepted PFD weights.

## Research implication

PFD revisions must be evaluated on strong diffusion trajectories. Unrestricted revisions of visible candidates caused severe degradation. Disabling revision reproduced the Efficient-DLM baseline exactly. Therefore later PFD training must explicitly support tentative-token revision; a sampler-only claim is insufficient.

The final target remains direct conversion of open AR models, with independent task-quality non-inferiority and >=3x end-to-end throughput. Strong diffusion models are controls and debugging aids, not substitutes for those deliverables.

The 6,000-step direct Qwen2.5 conversion still produced severe repetition, and
the 10,000-step checkpoint also failed a short free-generation check. A
single manually masked continuation probe is not conclusive: the strong
Fast-dLLM control also scored poorly on that deliberately unmatched probe.
The longer native-recipe run is therefore treated as an experiment in progress,
not as evidence that PFD-v1 has met quality or throughput requirements.

The 16,000-step native run showed a partial quality recovery in ordinary
generation, but the 2,000-step mixed native/progressive-prefix continuation did
not improve continuous-prefix commitment. The prefix sampler still made almost
no real advances and produced worse text. Clean-prefix curriculum alone is
therefore not sufficient; future training must include model-generated noisy
prefix trajectories without introducing an AR verifier.

The full 24,000-step native continuation also did not pass the generation gate:
ordinary diffusion output remained repetitive on colors and poetry, while
continuous-prefix mode made no meaningful multi-token advances and degraded
further. It is retained as a negative conversion control, not a release
candidate. The next experiment must train on model-generated native noisy
trajectories, rather than continue scaling this direct conversion unchanged.

The first 20-step noisy-prefix smoke on the strong Fast-dLLM control produced
real advances of 3–8 tokens in some initial passes, but later text became
repetitive. This is a mechanism signal only, not a quality improvement. Future
on-policy work must measure trajectory correctness and prevent reinforcing
incorrect high-confidence prefixes before increasing the training budget.

After separating noisy-prefix context from masked-suffix supervision, the
short smoke still produced real initial advances of 3–8 tokens followed by
repetition. This rules out a simple supervision-mask bookkeeping fix. The
remaining failure is the draft-conditioned trajectory: incorrect prefixes are
locked in, and the model has not learned reliable revision/rejection. The
prototype remains a negative result and is not used as a PFD-v1 candidate.

A 20-step revision-trajectory smoke also failed to improve the subsequent
repetition. Short on-policy prefix/revision variants are therefore not a
validated solution. The remaining research question is a block-level joint
objective and/or a trained tentative-state revision distribution, not another
small sampler or prefix-mask tweak.

The decoder-aligned trajectory collector was verified token-for-token against
the real non-32-aligned prefix decoder, including cache, native shift and
active-block boundaries. A 20-step training smoke using these exact states did
not improve prefix generation. A single clean/noisy-prefix comparison was not
diagnostic: both conditions scored zero on the sampled full-block continuation.
Thus draft conditioning is not established as the sole root cause, and the
next objective must address joint prediction itself rather than merely sample
more noisy prefixes.

An ordered masked-suffix loss with stronger weights on later positions was
also tested for 20 steps. It preserved ordinary generation but did not improve
prefix generation. Empty-mask samples are now skipped. Neither this objective
nor the aligned-prefix smoke is accepted as a solution.

The native cached sub-block prototype now matches the official first-block
tokens exactly after correcting nonzero-boundary shifted-logit slicing. This is
the required baseline for progressive-freezing experiments. Earlier whole-block
forward/prototype outputs are not treated as native-cache equivalence results.

After fixing current-state cache selection and prompt offsets, the conservative
PFD path matches the native decoder token-for-token, output lengths and forward
counts on five 128-token prompts. This is a valid equivalence baseline, not a
speedup. Increasing the sub-block from 8 to 16 or 32 reduced calls from 73 to
66 or 62 on a colors prompt, but changed the generated color order/content, so
those faster configurations are not accepted as quality-preserving PFD.

The learned remasking-head prototype was trained on the 0.5B conversion model,
but did not converge in the real prefix trajectory. It is not an accepted
mechanism. Revision training must be aligned with the actual on-policy state and
must guarantee denoising progress; offline candidate correctness alone is not
sufficient.

Candidate-stability training on the 1,000-update conversion checkpoint did not
yield a reliable speed/quality improvement. Age 1 preserved outputs in the
initial prompts but eliminated the call reduction; age 0 still changed text.
This confirms that the current speed signal depends on unstable candidates and
that native-trajectory training, not threshold tuning, is required next.

The 1,000-update conversion checkpoint made sub-block PFD generate readable
text on the initial prompts, unlike the whole-block prefix sampler. On eight
held-out prompts, sub-block calls totaled 516 versus 541 native calls (4.6%
fewer), but 7/8 outputs differed from native. This is a call-count reduction,
not a quality-preserving or end-to-end throughput result. The current task is
to close the quality gap while retaining this native sub-block mechanism.

Joint-prediction experiments use a separate held-out protocol: valid full
8-token windows, frozen native diffusion teacher, seven masked positions, and
reported token accuracy, exact-window accuracy and correct-prefix length. A
recent smoke established 33.9% held-out token accuracy but zero exact windows,
showing why per-token scores alone cannot justify multi-token commitment.

The corrected 1,000-step batch joint run changed held-out token accuracy only
from 37.50% to 37.95%; exact-window accuracy stayed at 2/128 and the correct
prefix length did not improve. Native-trajectory distillation is therefore not
a validated route to generalized multi-token prediction. The next control uses
an AR teacher only for offline supervision, never for inference or verification.

A single-block overfitting diagnostic exposed a decisive boundary: masking all
32 tokens stalled at about 16% accuracy, whereas retaining one clean block-start
token and masking the remaining 31 tokens reached 100% accuracy in 100 steps.
Masking 4 or 8 tokens also reached 100%. This indicates that the all-mask input
lacks the block-start conditioning present during native generation. Training
must preserve that seed token and supervise the suffix; the earlier all-mask
probes are not evidence that the full joint task is intrinsically unlearnable.

## Qwen4 resource audit

Qwen4-35B-A3B is a multimodal MoE with a 40-layer hybrid linear/full-attention
text model, 256 experts and an official MTP module. The full BF16 repository is
113.65 GB; the official text-only serving estimate is 72.7 GB on GPU plus host
n-gram storage. Four idle RTX A6000 cards are available for research, but the
installed NVIDIA driver is CUDA 12.2. A nightly vLLM build requiring CUDA 13 is
therefore not usable; a local CUDA 12.4 llama.cpp build and official text-mode
baseline are being prepared. MTP remains a reported strong baseline only.

Qwen4 cannot reuse Fast-dLLM's Qwen2.5 attention patch unchanged. Its full
attention layers include a sparse QSA indexer, while 30 of 40 layers are Gated
DeltaNet linear attention with recurrent state. PFD training must define how
noisy bidirectional blocks interact with both components and must freeze their
cache/state only after block commitment. A generic bidirectional mask alone is
not a valid Qwen4 PFD implementation.

The Qwen4 segmented prototype now also carries clean convolution context into
the current block, in addition to the clean SSM state. Noisy-prefix recurrent
state is not reused. This is a correctness requirement for hybrid models, not a
quality or throughput result; numerical equivalence still needs to be checked
on the research GPU when it is available.

The complete BF16 repository was downloaded and converted to a reusable
text-only checkpoint (`assets/Qwen4-35B-A3B-text`, about 104 GB including the
n-gram embedding). The PLE embedding is assembled from 128 shards. Official MTP
weights are excluded from the PFD text checkpoint. With four A6000 GPUs and a
32 GiB per-device loading limit, the official text model generated
`Large language models are a type of` in a real eight-token BF16 smoke test.
The generation call took 1.78 s in the Python fallback environment; this is not
an optimized throughput result. The Q5_K_M llama.cpp baseline also ran
successfully at about 104 tok/s in a separate short smoke test.
