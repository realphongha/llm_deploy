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
# --ple-io direct reads the ~11 GiB n-gram (engram) table from the SSD; `ram` locks it in RAM (faster, +11 GiB).
# Sampling/reasoning flags below are server defaults: a request's own fields win. --reasoning-effort takes
# none|low|high|xhigh for Qwen4 (the template's default is high); --reasoning-budget-tokens closes the thinking
# at N tokens and starts the answer. Earlier turns' thinking is kept by default (= llama.cpp --reasoning-preserve);
# a request can turn it off with chat_template_kwargs.preserve_reasoning=false.
# Basalt reads params at the top level of the request body, not under "extra_body".
exec "$basalt" serve "$model" \
    --alias qwen4-35b \
    --host 0.0.0.0 --port $port \
    "${api_key_flag[@]}" \
    --kv int8 --max-context 262144 \
    --max-running 4 \
    --ple-io direct \
    --vision dynamic \
    --vram-reserve-mib 4096 --ram-reserve-mib 4096 \
    --drafter dflash2 --spec 8 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repetition-penalty 1.0 \
    --reasoning-effort low --reasoning-budget-tokens 4096
    # --max-context 1048576 \
    # --drafter mtp \
    # --spec 0 \
    # --ple-io ram \
