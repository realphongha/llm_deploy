#!/usr/bin/env bash
image=llama-cpp
port=8007
model=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
# --gpus '"device=2"'
# --ulimit memlock=-1:-1 --load-mode mlock \
source "$(dirname "$0")/../lib/docker_user.sh"
docker run --gpus all --rm -it \
    "${docker_user_flag[@]}" \
    --env HOME=$HOME \
    -v $(readlink -f ~/.docker-home):$HOME \
    -v $(readlink -f ~/.cache/huggingface):$HOME/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p $port:$port \
    --name llama-cpp-qwen4-35b \
    $image \
    -hf $model \
    --host 0.0.0.0 --port $port \
    -c 262144 -np 1 \
    -cb -fa on --threads 4 --n-gpu-layers 999 \
    -b 2048 -ub 2048 --cache-type-k bf16 --cache-type-v bf16 \
    --image-min-tokens 1024 \
    --reasoning-budget 4096 \
    --temperature 1.0 --top_p 0.95 --top_k 20 --min_p 0.0 --presence_penalty 0.0 --repeat_penalty 1.0 \
    --reasoning-effort low --reasoning on --reasoning-preserve \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --ple $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/Qwen4-35B-A3B-engram-BF16.gguf_file \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    # -c 1048576 -np 4 \
    # --temperature 0.7 --top_p 0.80 --top_k 20 --min_p 0.0 --presence_penalty 1.5 --repeat_penalty 1.0 \
    # --reasoning off \
