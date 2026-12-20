# Full-weight SmolLM2 conversion

HuggingFaceTB/SmolLM2-135M revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2, with a new mask ID 49152. Uses unquantized FP32 trainable parameters, BF16 autocast, and an optional BF16 export. The model class provides shifted logits. Run the custom sampler in decode.py to enable bidirectional denoising. Standard generate() uses causal attention.

Each training row has 96 clean positions and eight independent 8-position windows. The clean stream is causal. Each window sees the clean stream strictly before its anchor, plus its own anchor and seven noisy inputs. The eight logits predict the next eight tokens. Loss covers masks, incorrect visible tokens and the final position, whose input target is always hidden. Prefix keys are only cached up to the anchor. No separate AR pass verifies a diffusion prediction.

## Run from full/

Use Python 3.10, PyTorch 2.14.1 CUDA 12.6, Transformers 4.57.6, PyArrow 25.0.1, requests and huggingface-hub. GPU 0 must be visible. Run evaluation after training finishes on the selected GPU.

    python fetch.py
    python prepare.py
    python train.py
    python train.py --name plain --no-repair
    python check.py runs/pfd-2000
    python check.py runs/plain-2000
    python metrics.py test base runs/pfd-2000 runs/plain-2000
    python bench.py test 12 48 base runs/pfd-2000 runs/plain-2000
    python export.py runs/pfd-2000

Both runs use 2,000 AdamW updates with batch size 16, giving 2,048,000 target slots before masking. The repair model performs one extra no-grad pass every fourth update, so compute is unequal. The first run and baseline draw the same cut positions. During development, the cut draw was moved before the deterministic draft forward to support the baseline.

## Diagnostics

The packed test checks 2,048 overlapping windows across 256 sampled rows. Greedy prefix length counts positions before the first error. Only the unmodified base's causal score serves as the original AR reference. Its all-mask score measures zero-shot conversion with an untrained mask embedding. The second denoising pass sees its own predictions, including the value being evaluated. It can learn to copy. The offline position gate uses linear thresholds from 0.75 down to 0.25.

Generation uses batch size one with 64 prompt tokens. Cache replay of newly committed tokens is included. All methods use greedy fixed-length continuation. Each pass advances by at least one position for rolling modes. Block2 fills the two most confident holes per pass. Rolling preserves tentative guesses. Fixed revises above 0.35. Age raises the edit threshold with draft age. Single commits one token each pass. A 0.55 confidence threshold controls forward progress. Reference NLL uses a separate frozen scorer after timing. It favors the greedy reference and cannot establish task accuracy. Repetition is one minus the fraction of distinct four-grams within each completion. Timing is exploratory on shared hardware.


## Matched causal control and CUDA graphs

    python train.py --causal --name ar
    python metrics.py test runs/ar-2000
    python bench.py validation 6 40 base runs/pfd-2000 --sweep
    python graph.py 24
    python graph.py 24 --control
    python test_graph.py

The causal arm draws the same random corruption variables to keep data sampling aligned, then computes unmasked next-token loss over all target slots. The graph harness includes prompt prefill in timing and excludes model loading and capture. It synchronizes the host once per iteration for both AR and diffusion. The 8-slot decoder recomputes the last 9 observed inputs and seven tentative slots. This refreshes the previous anchor even after a full eight-token advance. The model processes only the immutable prefix using causal attention. The final anchor and tentative positions can see each other.

The ratio policy always emits position one, then requires the product of confidences for additional tokens to exceed the threshold. Holes can hold guesses at confidence 0.06 or above. An existing guess changes when the alternative logit wins by more than 0.15 times the age in passes. This product is a heuristic. The gate is evaluated across three settings. The original age policy instead uses absolute token confidence. Cache checks use FP32 to separate state correctness from BF16 kernel rounding, which can flip close decisions.

## Pilot 03 replication

After the previous training arms finish, run the following from this directory with no competing benchmark on the selected GPU.

    python train.py --name retain --keep 1
    python metrics.py test runs/retain-2000
    python graph.py 24 --extended
    python replicate.py 96
    python audit_replication.py

The retention arm keeps the reconstruction loss on correctly self-generated visible targets. The extended experiment uses the original 24 starts. Replication skips those 24 starts in the same permutation and compares eight settings. Starts are distinct, though spans may overlap. All inference timings include 64-token prefill, 48 generated tokens and one host synchronization per step. They exclude capture, loading, tokenization and scoring. The audit reads the committed results under results/full. Its paired bootstrap resamples prompt indices 5,000 times with seed 177. Intervals capture prompt variation, excluding training-seed and run-to-run hardware variation.

Use the mask-only checkpoint (plain) for the reported high-throughput run, the self-draft checkpoint (pfd) for repair, or retain for the positive supervision control. All use the same decoder. Load an extracted export with the following example from full/ on a CUDA machine.

    from core import init, AutoTokenizer
    from graph import Replay
    import torch
    path = "runs/SmolLM2-135M-plain-2000"
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = init(path)
        tokenizer = AutoTokenizer.from_pretrained(path)
        prompt = tokenizer("A short history of the world. " * 16, return_tensors="pt").input_ids[:, :64].cuda()
        replay = Replay(model, "sparse", 0.2)
        output, calls, edits = replay.run(prompt)
        print(tokenizer.decode(output[0].tolist()))

Use "ratio" and 0.1 for dense replay. For the original dynamic-mask implementation see decode.py. The code directory documents subsequent updates to the initial release tag.

## Optimized CUDA replay

Use the same SmolLM2 checkpoints and data as Pilot 03. The optimized backend requires the BF16 model on CUDA with the original shapes (batch 1, prompt 64, continuation 48, diffusion width 8). Tested with Triton 3.8.0 on an RTX 3090. From `full/` run

    python test_fast.py
    python bench_engine.py --n 96 --rounds 2
    python replicate.py 96 --fast

The first command checks exact logits after synthetic jumps and repeats a request after an intervening prompt. The second alternates the order of the two engines per prompt and reverses that order on the second round. It aborts on a difference in tokens, draft buffers, ages, frontier, edit count or number of steps. It writes `runs/engine.json`. The third runs all eight experiment settings and writes `runs/replication-fast.json`. Omit `--fast` for the original backend. In the Python example above, replace the import with `from fast import FastReplay as Replay`.

The sampler, weights and fixed 16-row diffusion step are shared. Only the forward pass, cache layout and host polling change. Triton combines RoPE with KV writes and expands the three KV heads into nine at insertion time, avoiding a copy of the full history at every layer and step. The cache costs 8.44 MiB per engine at 128 positions, up from 2.81 MiB. Diffusion packs gate and up weights once, costing an additional 101.25 MiB. The backend caches rotary tables and skips the prefill vocabulary projection. The fused RMSNorm kernel follows the tested PyTorch reduction order, with a separate single-row path. Other GPUs and library versions need a fresh parity check.

With R outputs left and at most W outputs per replay, the first ceil(R/W) - 1 replays cannot finish the request. The host can therefore submit ceil(R/W) replays before reading the frontier. This preserves the stop point and does not require speculative computation after completion.

The paired run includes prompt prefill, generation and synchronization at the end of each request. Loading, graph capture, compilation, tokenization and validation are outside timing. Throughput divides total output tokens by total elapsed time. The two rounds use the same 96 prompt starts and do not add independent quality observations.

[Full optimized replication](../results/full/replication-fast.json) covers the original eight settings in a separate run. All recorded fields except elapsed times and throughput agree with [Pilot 03](../results/full/replication.json), including per-prompt match lengths, repetition, model scores and step counts. The three paired benchmarks additionally check every generated token. The benchmark table in the repository README uses the paired run.
