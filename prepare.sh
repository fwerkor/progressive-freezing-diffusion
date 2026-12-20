#!/usr/bin/env bash
set -euo pipefail
: "${LLAMA_SRC:?path to llama.cpp checkout b13269}"
: "${LLAMA_LIB:?path to b13269 CPU shared libraries}"
: "${GGUF:?path to the first Qwen4-35B-A3B-UD-Q5_K_M shard}"
export LD_LIBRARY_PATH="$LLAMA_LIB:${LD_LIBRARY_PATH:-}"
mkdir -p runs
g++ -O3 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" extract.cpp -L"$LLAMA_LIB" -lllama -lggml-base -lggml -o extract
python - <<'PY'
from pilot import *
for split in ['train','validation','test']:
    open('runs/'+split+'.txt','wb').write(bytes(corpus(split).cpu().byte().numpy()))
PY
for split in validation train test; do
    n=4096
    if [ "$split" = train ]; then n=${ROWS:-65536}; fi
    ./extract "$GGUF" "runs/$split.txt" "runs/$split" "$n" "$LLAMA_LIB"
done
