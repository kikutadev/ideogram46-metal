#!/bin/bash
# Full-image fidelity regression; compare decoded RGB, not PNG compression.
# Run on an idle GPU. The model is the pinned checkpoint in reference-1024.json.
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:-models/bf16}"
trials="${2:-1}"
[[ "$trials" =~ ^[1-9][0-9]*$ ]] || { echo "trials must be positive" >&2; exit 2; }
reference="${3:-benchmarks/reference-bf16-1024.json}"
expected=$(jq -er .reference_rgb_sha256 "$reference")
export IDEOGRAM_DENSE_TILE=8sg128
unset IDEOGRAM_TEXT_EAGER IDEOGRAM_TRACE_DIR IDEOGRAM_TRACE_LIMIT IDEOGRAM_TRACE_CONDITIONING_ONLY
prompt=$(jq -r .prompt "$reference")
width=$(jq -r .width "$reference")
height=$(jq -r .height "$reference")
steps=$(jq -r .steps "$reference")
seed=$(jq -r .seed "$reference")
cargo build --release --locked --example image_compare
cargo build --release --locked --bin ideogram46
mkdir -p benchmarks/.work
work=$(mktemp -d benchmarks/.work/qualify.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
for (( i=1; i<=trials; i++ )); do
  echo "Trial $i/$trials"
  /usr/bin/time -l target/release/ideogram46 generate "$model" "$prompt" "$width" "$height" "$steps" "$seed" "$work/image.png"
  actual=$(target/release/examples/image_compare --rgb "$work/image.png" | shasum -a 256 | awk '{print $1}')
  echo "RGB SHA-256: $actual"
  if [[ "$actual" != "$expected" ]]; then
    echo "Reference RGB mismatch (expected $expected)" >&2
    exit 1
  fi
done
