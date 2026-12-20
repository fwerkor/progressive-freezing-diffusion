# Progressive Freezing Diffusion

Research in progress. A frozen prefix precedes a revisable suffix. We test whether predicting the first incorrect position can improve prefix selection at a fixed coverage. No speedup claim.

## Byte pilot
Use PyTorch 2.14.1 with CUDA, pyarrow and the Salesforce/wikitext wikitext-2-raw-v1 Parquet files in the Hugging Face cache (snapshot b08601e04326c79dfdd32d625aee71d232d685c3).

    mkdir -p runs
    python pilot.py --seed 17
    python evaluate.py 17 validation

The synthetic diagnostic replaces 25% of bytes with bytes from a different window. A failed edit can leave an incorrect byte incorrect. Repairs and damage count only changes in correctness. The prefix comparison pools all 16 prefix lengths per example. Matched coverage k selects 4096*k prefix events. Its error is the fraction of these events containing any wrong byte. Free-running generation uses 256 prompts, 64 bytes each. Bytes per call counts iterations, not measured speed. Raw reference overlap is insensitive to fluent alternatives. Repeated 4-grams count adjacent identical groups of four bytes.

## Qwen4
The C++ feature exporter targets llama.cpp b13269. It uses a CPU backend, resets state every 256 tokens and captures the input of the final vocabulary projection. Check the reconstructed argmax against the exported top IDs before training. No weights or source text are tracked.
