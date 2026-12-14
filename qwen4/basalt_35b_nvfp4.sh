#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 on Basalt (native, no docker). Install Basalt first: ../basalt/install_dgx_spark.sh
# Model card: https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt (NVFP4 pack needs Basalt >= 0.7.0)
basalt=${BASALT_ROOT:-$HOME/basalt}/current/bin/basalt
repo=jesdga/Qwen4-35B-A3B-Basalt
file=Qwen4-35B-A3B-NVFP4.basalt   # 34.4 GB; MXFP8 variant: Qwen4-35B-A3B-MXFP8.basalt (61.9 GB, Basalt >= 0.7.2)
port=8007
set -euo pipefail

# fetch into the HF cache like the other recipes (no-op once downloaded); prints the local path
model=$(hf download --quiet $repo $file)   # --quiet: just the path (default output differs human vs agent)
[[ -f $model ]] || { echo "model file not found: $model" >&2; exit 1; }

# cuBLAS comes from the host CUDA 13 toolkit
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# Basalt warns that 0.0.0.0 should go with an API key: export BASALT_API_KEY to set one
api_key_flag=()
[[ -n ${BASALT_API_KEY:-} ]] && api_key_flag=(--api-key "$BASALT_API_KEY")

# GB10 is unified memory: --vram-reserve-mib + --ram-reserve-mib together are what is left for the OS
# and everything else (Basalt sets no integrated-GPU default for the VRAM reserve).
# --ple-io ram locks the ~11 GiB n-gram (engram) table in RAM: faster than SSD reads, plenty of RAM here.
# Sampling defaults come from generation_config.json (temp 1.0, top_p 0.95, top_k 20); request fields win.
# Reasoning effort is per request (reasoning_effort: xhigh|high|low|none); the Qwen4 encoder defaults to high.
exec "$basalt" serve "$model" \
    --alias qwen4-35b \
    --host 0.0.0.0 --port $port \
    "${api_key_flag[@]}" \
    --kv int8 --max-context 262144 \
    --max-running 4 \
    --ple-io direct \
    --vision dynamic \
    --vram-reserve-mib 4096 --ram-reserve-mib 4096 \
    --drafter dflash2 --spec 8
    # --max-context 1048576 \
    # --drafter mtp \
    # --spec 0 \
    # --ple-io ram \
