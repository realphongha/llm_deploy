#!/usr/bin/env bash
image=vllm/vllm-openai:qwen4
model=Qwen/Qwen4-35B-A3B-FP8
port=8007
source "$(dirname "$0")/../lib/docker_user.sh"
docker run --gpus all --rm -it \
    "${docker_user_flag[@]}" \
    --env HOME=$HOME \
    -v $(readlink -f ~/.docker-home):$HOME \
    -v $(readlink -f ~/.cache/huggingface):$HOME/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    --env "VLLM_USE_DEEP_GEMM=0" \
    --env "VLLM_USE_RUST_FRONTEND=1" \
    --env CUTE_DSL_ARCH=sm_121a \
    --network=host \
    $image \
    $model \
    --port $port --gpu-memory-utilization 0.8 \
    --load-format fastsafetensors \
    --max-model-len 1048576 \
    --max-num-seqs 16 \
    --trust-remote-code \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --disable-flashinfer-autotune \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
    # vision is on by default (no flag needed); add --language-model-only for text-only
    # --media-io-kwargs '{"video": {"num_frames": -1}}' \
