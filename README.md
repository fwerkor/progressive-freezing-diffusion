# Progressive Freezing Diffusion

## Optimized CUDA engine

The BF16 [FastReplay backend](full/fast.py) uses Triton kernels for SmolLM2-135M. Paired measurements on one RTX 3090 used two rounds over the same 96 prompts. Each request includes 64 tokens of prefill and 48 tokens of generation. Rates aggregate elapsed time across both rounds.

| Mode | Reference tokens/s | Optimized tokens/s | Engine speedup |
|---|---:|---:|---:|
| Causal fine-tune | 358.9 | 659.4 | 1.84× |
| Mask-only, dense | 806.8 | 1,465.3 | 1.82× |
| Mask-only, sparse | 428.4 | 777.4 | 1.81× |

All paired requests matched exactly on generated tokens and final sampler state. With the same backend on both sides, dense and sparse diffusion reach 2.22× and 1.18× the optimized causal throughput. The quality tradeoffs below still apply. [Run instructions](full/README.md#optimized-cuda-replay) · [Paired timings](results/full/engine.json)

## Pilot 03 · Full-weight conversion

We trained SmolLM2-135M with a revisable eight-token suffix. Generation uses a single denoiser and a cached prefix. The fast setting improves throughput but loses reference matches and repeats more text. On the same 96 WikiText-2 prompts, with 64 input and 48 generated tokens per prompt, batch size one on an RTX 3090, we obtained the following results.

| Model and policy | Tokens/s | Relative speed | Initial matching tokens | Repeated 4-grams |
|---|---:|---:|---:|---:|
| Causal fine-tune | 354.8 | 1.00× | 0.823 | 17.48% |
| Mask-only, dense | 801.6 | 2.26× | 0.646 | 31.48% |
| Mask-only, sparse | 427.1 | 1.20× | 0.771 | 19.81% |
| Repair, sparse | 329.7 | 0.93× | 0.760 | 32.45% |
| Retention, sparse | 344.2 | 0.97× | 0.740 | 50.74% |

The matched causal baseline uses the same base, data draws and update count. These are greedy short-context measurements on one GPU. They establish no quality-preserving speedup. The two strongest settings both use the plain checkpoint. The pfd checkpoint uses self-generated errors for training. No direct comparison against an external diffusion implementation is included.

[Training and inference](full/) · [All eight replication rows](results/full/replication.json) · [Private weights](https://github.com/fwerkor/progressive-freezing-diffusion/releases/tag/pilot-03) · [Paper](https://github.com/fwerkor/progressive-freezing-diffusion-paper)

Run python3 full/audit_replication.py from the repository root to reproduce the summaries and prompt-resampled intervals without CUDA. Pilot 01 and Pilot 02 below are separate diagnostic experiments.

## Byte pilot
Use PyTorch 2.14.1 with CUDA, pyarrow and the Salesforce/wikitext wikitext-2-raw-v1 Parquet files in the Hugging Face cache (snapshot b08601e04326c79dfdd32d625aee71d232d685c3).

    mkdir -p runs
    python pilot.py --seed 17
    python evaluate.py 17 validation

The synthetic diagnostic replaces 25% of bytes with bytes from a different window. A failed edit can leave an incorrect byte incorrect. Repairs and damage count only changes in correctness. The prefix comparison pools all 16 prefix lengths per example. Matched coverage k selects 4096*k prefix events. Its error is the fraction of these events containing any wrong byte. Free-running generation uses 256 prompts, 64 bytes each. Bytes per call counts iterations, not measured speed. Raw reference overlap is insensitive to fluent alternatives. Repeated 4-grams count adjacent identical groups of four bytes.

## Qwen4
The C++ feature exporter targets llama.cpp b13269. It uses a CPU backend, resets state every 256 tokens and captures the input of the final vocabulary projection. Check the reconstructed argmax against the exported top IDs before training. No weights or source text are tracked.

Run with pyarrow 25.0.1, gguf 0.19.0 and the same torch environment as above. The host needs compatible llama.cpp shared libraries and headers. Set LLAMA_SRC, LLAMA_LIB and GGUF as documented in prepare.sh. Shards must be next to one another.

    bash prepare.sh
    python adapter.py '/path/to/Qwen4-35B-A3B-UD-Q5_K_M*.gguf' --rows 8192 --steps 512

The Qwen4 pilot freezes all base parameters. The first position comes from the frozen prefix readout. A two-layer head generates positions 2 through 4, optionally revising its own draft. The second pass uses the same cached prefix. Output projection is shared, dequantized and cast to bfloat16. Checkpoints contain only additional parameters. These are offline next-span diagnostics with teacher-provided prefixes. No end-to-end acceleration has been established.

    python gate.py '/path/to/Qwen4-35B-A3B-UD-Q5_K_M*.gguf' 8192 validation

The gate selects among unchanged draft, second pass and prefix lookup. Lookup matches up to twelve prior tokens and the proposed first token to an earlier occurrence, requiring all three following tokens to be visible. lookup2 requires at least one matching token before the anchor. The AR reference uses the exported top ID for each gold prefix and stops scoring at the first mismatch. This supplies a greedy prefix-length comparison under shared prefill, not an AR latency measurement. The gate is fitted on training data also used to fit the draft; use a disjoint calibration set in future studies.

## Replication and calibration
Repeat the byte experiment for seeds 17, 29 and 43, setting --seed on pilot.py and passing the matching number to evaluate.py. Run both validation and test. Then run:

    python calibrate.py 17 29 43

This fits separate two-parameter affine maps on the validation split, using the same at-risk events for both heads. Report the mean and sample standard deviation across seeds. Do not treat overlapping prefixes as independent observations.

## Nearest-prefix control

    python memory.py 8192 validation
    python memory.py 32768 validation

The memory contains training features only. Retrieve the most similar training prefix whose next observed ID matches the top proposal. Without a match, repeat the proposed ID. The local comparator in this file uses the same repeat fallback; gate.py uses the learned draft as fallback. Both are offline diagnostics.

## Model-draft stress test

    python draft.py 17 29 43

On model-generated drafts the first pass supplies confidence that was unavailable in the random corruption test. Compare it against re-reading the draft and using the hazard head. Joint2 combines both token scores. Joint3 adds hazard. Fit maps only on validation windows. These are exploratory controls selected after observing the synthetic benchmark.

## Inspect committed bytes on CPU

Download byte-17.pt from the pilot-01 prerelease and install torch and pyarrow. This demo prints the pass index and each immutable chunk. It uses float32 and is intended for inspecting decisions only.

    python stream.py byte-17.pt "A simple example of text to show how a rolling diffusion decoder behaves." --size 64 --survival 0.5

The ablation setting --survival 0 disables the survival filter. The first pass is a proposal pass. A visible leading byte can be forced even when a revision has low confidence. Free-running generations currently repeat spaces and short words.

## Larger pilot

    python adapter.py '/path/to/Qwen4-35B-A3B-UD-Q5_K_M*.gguf' --rows 65536 --steps 4096
    for n in 8192 65536; do
      for split in validation test; do
        python gate.py '/path/to/Qwen4-35B-A3B-UD-Q5_K_M*.gguf' "$n" "$split"
      done
    done
    python memory.py 65536 validation
    python memory.py 65536 test
    python audit.py

The audit checks reported counts and recomputes summary statistics without torch. For each adapter, the rows field counts source tokens before context filtering. Each split uses the first 4096 evaluation tokens. Scaling changes both unique training tokens and optimization steps, so their separate effects cannot be inferred.
