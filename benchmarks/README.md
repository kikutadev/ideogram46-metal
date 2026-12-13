# Benchmarks

## Original BF16

M1 Max (32 GiB), macOS 27.2, MLX 0.32.2, official checkpoint
`3293483fef40536b15b2edbb9696ecb870432493`, 1024 × 1024, 12 steps,
seed 42. Full generation includes model loading, text, denoising, VAE
and PNG encoding. Peak physical footprint is the macOS process metric,
not system-wide file cache.

| Native BF16 geometry | Wall time | DiT GPU total | Peak footprint | RGB parity |
|---|---:|---:|---:|---:|
| Control | 189.98 s | 171.225 s | 2.386 GiB | Reference |
| 128×64, 8 SIMDgroups | 168.25 s | 157.764 s | 2.384 GiB | 100% |

Single sequential samples; the first includes cold-cache effects.
Comparison is against the native control, not the upstream PyTorch
pipeline. [Raw results](rust-bf16-full-and-residency.json).
[Text and DiT qualification](rust-original-bf16-qualification.json)
records exact eager/lazy text outputs and four-layer hidden states.

### Release regression

The cleaned runtime passed the complete pinned 1024-square / 12-step RGB
regression: 188.63 s wall time, 2.389 GiB peak physical footprint, and
exactly the same decoded RGB SHA-256 as both original BF16 runs. This is
a separate run with different host/cache conditions, not a controlled
speed comparison. [Raw record](rust-bf16-release-regression.json).

### Reproduce

```sh
bash scripts/fetch-bf16.sh
bash benchmarks/qualify.sh models/bf16 1
```

The [BF16 reference digest](reference-bf16-1024.json) is from both
matching benchmark PNGs. Run on an idle GPU. Timings and exact arithmetic
can depend on OS, MLX and GPU versions. A model-specific regression
validates decoded RGB bytes, not PNG compression.

### Final optimization experiments

[Raw trials](rust-bf16-final-experiments.json) and
[Metal pipeline resources](rust-metal-resources.json). Four layers,
three timed runs per configuration, with control measurements at both
ends. All tested hidden outputs were exact. The best isolated candidates
(SwiGLU epilogue, precomputed modulation) reduced GPU time by about
3.1% and 2.2%; combined full generation was not qualified. Local
attention and probability-on-load were slower. These experimental
paths are retired from the release runtime. Eight-layer residency
added about 3.8 GiB without a warm wall-time improvement.

## Historical 8-bit checkpoint

The pinned community Q8 checkpoint was
`mlx-community/Ideogram-4.6-dev-8bit`, revision
`0c3fda15552f1982fbce85be07587392c4f08814`. Its final Rust generation
was 176.89 s / 1.796 GiB with RGB parity against the historical
optimized MLX/Swift-Metal reference. [Raw result](rust-native-1024-12-cutover.json).
This is a different checkpoint and must not be used as a BF16 quality
reference.

### Historical matched Q8 memory comparison

| Implementation | Wall time | Peak physical footprint |
|---|---:|---:|
| mflux (MLX) | 191.26 s | 20.63 GiB |
| Ideogram46 Metal (Rust) | 176.89 s | 1.80 GiB |

Both runs used the pinned Q8 checkpoint, M1 Max, 1024 × 1024, 12 steps,
the canonical prompt and seed 42. The native result is 91.3% lower in
measured process footprint. [mflux baseline](mflux-q8-baseline.json)
and [Rust run](rust-native-1024-12-cutover.json) are historical single
measurements, not a controlled latency experiment or a BF16-vs-Q8
quality comparison. The native Q8 RGB regression is against the
historical optimized reference, not exact parity with mflux itself.

If you already have that checkpoint, reproduce its RGB regression:

```sh
bash benchmarks/qualify.sh models/8bit 1 benchmarks/reference-1024.json
```

The JSON records in this directory preserve the earlier migration,
precision, tile and memory experiments. Historical source revisions
identify the original research tree; they are not release commands.
