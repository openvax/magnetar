#!/usr/bin/env bash
set -euo pipefail
target=$1
lock=$2
mkdir -p "$target"
export MAMBA_ROOT_PREFIX="$target/mamba"
curl -fsSL --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/2.5.0 -o "$target/mamba.tar.bz2"
echo "cec496f2299f9ceb5f5e23fc2ccf081fffda0c4bc87a6fdab575bf1e04f103b6  $target/mamba.tar.bz2" | sha256sum -c -
tar -xjf "$target/mamba.tar.bz2" -C "$target" bin/micromamba
"$target/bin/micromamba" create --no-rc -q -y -p "$target/tools" -f "$lock"
"$target/bin/micromamba" list --no-rc -p "$target/tools" --json > "$target/versions.json"
