<p align="center"><img src="assets/mark.svg" width="100" alt="Interleaved compute tiles"></p>
<h1 align="center">Ideogram46 Metal</h1>

<p align="center"><img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-18243b?style=flat-square&amp;logo=apple&amp;logoColor=white"> <img alt="Rust" src="https://img.shields.io/badge/Rust-171b22?style=flat-square&amp;logo=rust"> <img alt="Metal and MLX" src="https://img.shields.io/badge/Metal%20%2B%20MLX-007d83?style=flat-square"> <img alt="Apache-2.0 code" src="https://img.shields.io/badge/Code-Apache--2.0-5865c4?style=flat-square"></p>

<p align="center"><b>Original BF16 image generation. Just 2.39 GiB peak process footprint.</b></p>
<p align="center"><a href="#quick-start">Quick start</a> · <a href="#performance">Performance</a> · <a href="benchmarks/README.md">Reproduce</a> · <a href="README.ja.md">日本語</a></p>

---

An independent Rust inference engine for [Ideogram 4.6 Dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) on Apple Silicon. It streams original BF16 weights instead of keeping the entire model resident. No additional quantization, Python or Swift runtime.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/memory-dark.svg"><img src="assets/memory-light.svg" width="760" alt="Original BF16: 2.39 GiB peak process physical footprint. Separate Q8 benchmark: mflux 20.63 GiB, Ideogram46 Metal 1.80 GiB, 91% lower."></picture></p>

## Performance

| Checkpoint | Generation | Peak physical footprint | RGB parity |
|---|---:|---:|---:|
| Original BF16 (release) | 188.63 s | 2.39 GiB | 100% |
| Original BF16 (earlier run) | 168.25 s | 2.38 GiB | 100% |

M1 Max (32 GiB) · 1024² · 12 steps · seed 42. RGB parity is against the native control using the same BF16 weights. [Measurement conditions, Q8 comparison and reproduction](benchmarks/README.md).

## Quick start

**Requirements:** Apple Silicon, macOS with Metal 3.1 and BF16 support, Rust, Xcode developer tools, CMake, Git, curl, jq. Tested on M1 Max / macOS 27.2 / Xcode 27.2 / Rust 1.99.1 / MLX 0.32.2. Allow about 35 GB disk space for weights, plus build space.

Accept the terms on the [official model page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). Create a [read-access token](https://huggingface.co/settings/tokens) with access to the gated model; set it securely via `HF_TOKEN` or the Hugging Face token file. From the repository root:

```sh
# If needed: brew install cmake jq
git clone https://github.com/kikutadev/ideogram46-metal.git
cd ideogram46-metal
bash scripts/fetch-bf16.sh
cargo build --release --locked
target/release/ideogram46 generate models/bf16 \
  "A quiet garden at moonrise" 1024 1024 12 42 image.png
```

The downloader resumes interrupted transfers and verifies pinned hashes. Output: `image.png`. Run `target/release/ideogram46 --help` for CLI options. For a smoke test, use 512 × 512 and 2 steps rather than the 12-step quality setting.

## Architecture

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/streaming-dark.svg"><img src="assets/streaming-light.svg" width="760" alt="CPU prefetch overlaps GPU compute using two reusable slots."></picture></p>

- **Weight streaming:** lazy text weight loading and double-buffered DiT layer prefetch.
- **Native compute:** BF16 SIMDgroup matrix multiplication with FP32 accumulation across 34 diffusion layers.
- **Bounded intermediates:** chunked attention, reused scratch buffers and strip-wise VAE decoding. MLX handles text, conditioning and VAE.

## Scope and license

Text-to-image research preview; original BF16 is the primary checkpoint. Historical 8-bit results are in [Benchmarks](benchmarks/README.md). RGB parity refers to the specified regression fixture, not every prompt or upstream pipeline. Other devices and OS versions remain unqualified.

Code: [Apache-2.0](LICENSE), upstream notices: [NOTICE](NOTICE). **Weights are not distributed.** Weight and output use is subject to the separate [Ideogram Non-Commercial Model Agreement](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), including its limited commercial-use exceptions.

Based on the [Ideogram reference](https://github.com/ideogram-oss/ideogram4.6), [mflux](https://github.com/mflux-community/mflux), and [MLX](https://github.com/ml-explore/mlx). Independent project, not endorsed by Ideogram.
