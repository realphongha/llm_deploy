#!/usr/bin/env bash
# Install Basalt (https://github.com/jesdga95/basalt) natively on a DGX Spark (GB10, Linux arm64, sm_121)
# from the prebuilt linux-arm64 release archive.
#
# Host requirements (Spark's stock Ubuntu 24.04 meets them): driver R580+, CUDA 13 toolkit (cuBLAS is loaded
# at run time), glibc >= 2.38 / GLIBCXX_3.4.32, uv.
#
# Usage: ./install_dgx_spark.sh [version]     e.g. ./install_dgx_spark.sh v0.7.3   (default: latest release)
# Installs to $BASALT_ROOT/basalt-<ver>-linux-arm64 (default BASALT_ROOT=~/basalt) and points
# $BASALT_ROOT/current at it, so upgrading = rerun this script; old versions stay for rollback.
set -euo pipefail

BASALT_ROOT=${BASALT_ROOT:-$HOME/basalt}
repo=jesdga95/basalt
version=${1:-}

if [[ $(uname -m) != aarch64 ]]; then
    echo "this script is for the arm64 (GB10) build; got $(uname -m)" >&2
    exit 1
fi

if [[ -z $version ]]; then
    version=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" \
        | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')
fi
name=basalt-$version-linux-arm64
dest=$BASALT_ROOT/$name

mkdir -p "$BASALT_ROOT"
if [[ -x $dest/bin/basalt ]]; then
    echo "$name already installed at $dest"
else
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    echo "downloading $name.tar.gz"
    curl -fL --progress-bar -o "$tmp/$name.tar.gz" \
        "https://github.com/$repo/releases/download/$version/$name.tar.gz"
    mkdir "$tmp/x"
    tar -xzf "$tmp/$name.tar.gz" -C "$tmp/x"
    # the archive normally has one top dir named $name; handle a flat archive too
    shopt -s nullglob dotglob
    top=("$tmp/x"/*)
    if [[ ${#top[@]} -eq 1 && -d ${top[0]} ]]; then
        mv "${top[0]}" "$dest"
    else
        mv "$tmp/x" "$dest"
    fi
fi

# Python server venv: `basalt serve` uses <root>/.venv when present. Release archives ship requirements.txt
# (source checkouts have pyproject.toml/uv.lock instead).
if [[ -f $dest/pyproject.toml ]]; then
    (cd "$dest" && uv sync)
else
    uv venv --allow-existing --python '>=3.12' "$dest/.venv"
    uv pip install --python "$dest/.venv/bin/python" -r "$dest/requirements.txt"
fi

ln -sfn "$name" "$BASALT_ROOT/current"
echo "installed: $BASALT_ROOT/current -> $name"

# cuBLAS comes from the host CUDA 13 toolkit
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"$BASALT_ROOT/current/bin/basalt" --version   # (newer releases also have `basalt doctor`)
