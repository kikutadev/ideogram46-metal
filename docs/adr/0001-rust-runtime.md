# Rust runtime migration

Goal: native Rust text-to-image inference on Apple Silicon, with no Python or Swift runtime dependency. Preserve the existing 8-bit checkpoint and reference arithmetic; compare the same seed, prompt, resolution and steps against the existing Python/MLX and Swift/Metal profiles. Preserve research results and avoid exposing experiment switches in the production CLI.

Start with the DiT, which dominates measured runtime; reuse the validated Metal shaders rather than changing language and arithmetic simultaneously. Stream directly from safetensors into reusable shared Metal buffers. Then implement tokenizer/text encoder, conditioning/sampler and bounded VAE in Rust (MLX native bindings or Metal, measured individually). Eliminate disk IPC and use resident buffer handoffs when the remaining phases are native. Compare BF16 intermediate bits first, then PNG, peak physical memory and wall time. Optimize FFN GEMM and memory traffic independently after parity. Delete the Python/Swift execution path only once all phases pass parity and reproducible performance checks; the old revision remains in Git for comparison.

Repository layout: src/ for Rust, kernels/ for production Metal, docs/ for specifications, benchmarks/ for current comparison, research/ for historical experiments and migration reference. Models and generated images remain local; never duplicate model weights. No permanent Python compatibility wrapper.

## Current implementation

The Rust worker builds and reads the actual packed transformer checkpoint directly. The port covers all 34 layers, two reusable weight slots, prefetch, bounded command windows, scratch reuse and the validated Metal arithmetic. The reference fixture protocol is temporary. The 512 × 512, 34-layer real-input comparison passed 100% BF16 bit parity with equivalent steady-state speed and Metal allocations. Independent physical-footprint and full-image comparisons remain to be measured. The legacy Python/Swift source, reference outputs and results are isolated in `research/python/`; model weights are shared without copying. Reproduction commands are in [benchmarks](../../benchmarks/README.md).

## Host language decision

Retain Rust: Swift has first-party Metal API ergonomics, but both execute native ARM64 code and dispatch the same MSL kernels. The measured DiT does not favor either host language. Use Rust for ownership and integration; use MLX's native C API through Rust where that preserves numerical parity without a Python runtime. Do not duplicate the Metal shader implementation for Swift.

## Native pipeline preview result

The default Rust build now includes tokenization, 36-layer streamed Qwen text encoding, in-memory DiT, schedule/noise and conditioning, compiled latent update, and row-streamed Flux2 decoding to PNG. A 512² two-step generation completed on M1 Max. Same-latent VAE pixels and isolated text/DiT outputs match exactly; complete native SSIM 0.999589 is close but not bit-exact. FP32 noise and boundary differences remain under investigation. Keep the comparison-only Python tree until full-resolution quality and performance are qualified. Do not claim the old 1024² peak footprint for the native engine. See [benchmarks](../../benchmarks/README.md).

## Qualification and optimization

Next: measure the native 1024²/12-step pipeline against the saved exact optimized reference, with full-process physical footprint and per-step times. Isolate residual rounding differences at sampler boundaries before changing kernels. Use the same checkpoint/seed and retain old code in Git history when retiring it from the working tree. Optimize actual measured bottlenecks without additional quantization.

The initial 1024²/12-step run succeeded at 175.25 s / 1.761 GiB but had
SSIM 0.954415 against the old optimized image. Localized the first-step
difference to erfinv log precision in the MLX JIT build; explicit precise
Metal log restores exact initial noise and the complete first-step latent.
Retain the reference tree until the full twelve-step result is checked.
Three larger projection geometries were exact but slower and removed from
the runtime. See the benchmark records for the exact conditions.

The corrected full 1024²/12-step run measured 175.83 s / 1.735 GiB,
SSIM 0.998364 against the optimized reference. First-step parity is exact
but later-step drift persists. Next isolate all timestep conditioning
and per-step latent outputs; retain Python solely as the reference until
the quality gate passes.

## Completion gate

The remaining work is explicitly threefold: exact optimized-reference
arithmetic on the complete 1024²/12-step run, substantial measured DiT
speed improvement without new quantization, and removal of the legacy
Python/Swift implementation from the active tree. Preserve a pinned
Git reference and native regression data so reference generation is
recoverable without retaining a second implementation in main.
Investigate MLX precompiled vs JIT arithmetic before accumulating
operation-specific rounding workarounds.

## Native cutover

Full 1024²/12-step optimized-reference RGB parity passed at ef585ba.
The decoded RGB digest is preserved in benchmarks/reference-1024.json;
benchmarks/qualify.sh is the Python-free regression. The legacy source and
measurement data were committed and remotely verified at 688b451 before
retirement. Retain the pinned Q8 checkpoint; no new quantization.

The active tree consists of Rust library/CLI, production Metal kernels,
benchmarks/examples, documentation and assets. The old file-worker
protocol, Python/Swift tree and project Python environment are retired.
Native trace fixtures support isolated DiT profiling without the old runtime.
Large speed improvement remains an independent gate; rejected fusion and
tile variants are retained only in Git history.

## Post-cutover kernel qualification

Retain the validated BF16/FP32 computation. Seven alternate packed tile
geometries were exact but did not materially accelerate four real layers;
scaled FP16 was slower and did not preserve exact output. Measurements and
experiment revisions are linked from the benchmark index. Unused shader
entry points have been removed from the production library; its four GEMM
entry points and reference block arithmetic remain.

## Original BF16 qualification

Goal: use the official Ideogram 4.6 Dev BF16 weights without re-quantizing or
rewriting them, keep Q8 regression parity, and optimize dense DiT execution
on M1 Max. Pin official revision 3293483fef40536b15b2edbb9696ecb870432493.
The inference components require ~35.03 GB; prompt-enhancer LoRA is outside
the current text-to-image engine. Authenticated official config request
returned HTTP 403 (account not on authorized list). Do not substitute decoded
Q8 for original BF16. Until access is granted, qualify the dense kernels
against the existing decoded-Q8 BF16 projection fixture on matched inputs,
then separately validate original weights, reference arithmetic, memory and
full-image speed. Preserve both weight paths; no additional quantization.

## Exact attention and FFN epilogue experiments

The full original BF16 generation is pixel-exact at 168.25 s / 2.384 GiB
(157.764 s DiT GPU time); the earlier control took 189.98 s / 171.225 s GPU.
Eight resident layers do not improve warm wall time enough to justify
the additional 3.8 GiB. Streaming remains the default.

Prioritize actual GPU work, not further CPU-only staging optimizations.
The exact attention path has three rounding/ordering constraints:
BF16 QK scores, BF16 normalized probabilities and the original tail-first
16-key PV accumulation. Conventional online FP32 attention is not an
exact substitute. Evaluate the following opt-in candidates against the
same official weights and trace, then qualify winning variants with
full 1024-square/12-step generation.

- Local attention (padded sequence <=1536): eight score rows, 24 KiB
  threadgroup memory, eight SIMDgroups, two-level reference softmax
  reduction, FP32 PV accumulators, direct token-major output.
- Long sequence: retain raw BF16 score rows, store two FP32 normalizers
  per row, generate rounded BF16 probabilities during PV tile loads.
  Compare against the same wider PV geometry without probability fusion
  to separate tile effects from fusion. This trades repeated exp work
  for less intermediate device-memory traffic; speed is not assumed.
- SwiGLU epilogue: round up projection to BF16 before multiplying by the
  exact gate LUT, write directly into the gate buffer. Avoid the 12 MiB
  up-projection scratch allocation for 512-row chunks.
- Compare K16, pad0 and alternative SIMDgroup layouts. Metal reports
  static threadgroup memory and maximum legal thread count, not physical
  register allocation or achieved occupancy. Record real GPU timings.

All variants are disabled by default until numerical and speed gates
pass. See benchmarks/attention.sh and benchmarks/rust-metal-resources.json.

## Release baseline

Final experimental measurements are preserved in
`benchmarks/rust-bf16-final-experiments.json`. Stop speculative tuning
for this release. Retain the fully qualified 8-SIMDgroup BF16 path and
two-slot streaming, plus the original control for reproduction. Retire
rejected and unqualified kernels, residency switches, and experimental
harnesses from the active source. Preserve research history separately.
The release must pass the pinned BF16 RGB regression before publication.
