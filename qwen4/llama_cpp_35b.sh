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
    -c 262144 -np 1 -cb -fa on --threads 4 --n-gpu-layers 999 \
    -b 2048 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 \
    --image-min-tokens 1024 \
    --temperature 1.0 --top_p 0.95 --top_k 20 --min_p 0.0 --presence_penalty 0.0 --repeat_penalty 1.0 \
    --reasoning-effort high --reasoning on --reasoning-preserve \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    # --temperature 0.7 --top_p 0.80 --top_k 20 --min_p 0.0 --presence_penalty 1.5 --repeat_penalty 1.0 \
    # --reasoning off \
    # -c 1048576
