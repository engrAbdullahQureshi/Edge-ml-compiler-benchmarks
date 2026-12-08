# Edge ML Compiler & Runtime Benchmarks

A CPU-only study of how three different execution stacks take the same two models
from a framework graph down to running kernels, and what that costs in latency,
memory, and accuracy.

The three stacks make fundamentally different choices:

| Stack | Approach | Kernels |
|---|---|---|
| **Apache TVM** (Relax) | Compiles the model ahead of time, generating code per model and target | Generated from loop-level IR, tuned by search |
| **LiteRT** (ex-TensorFlow Lite) | Converts to a portable FlatBuffer, dispatches at run time | Hand-optimized library (XNNPACK / built-ins) |
| **llama.cpp** (ggml) | Builds the graph in C++ at load time from file metadata | Hand-written SIMD kernels per op/type/backend |

Models under test: **ResNet-18** (1×3×224×224) and **GPT-2 small** (batch 1, 128 tokens)
for the compiler comparison, and **Qwen2.5-1.5B-Instruct** for the LLM runtime work.

## What's measured

**Compiler path (TVM vs LiteRT)**
- `torch.export` graph capture; ATen operator histograms before/after `run_decompositions()`
- Relax IR lowering pass by pass — `LegalizeOps` → `AnnotateTIROpPattern` → `FuseOps` →
  `FuseTIR` → `DeadCodeElimination` — tracking operator, `call_tir`, and `PrimFunc` counts
- TensorIR inspection and the generated LLVM IR / assembly (vectorization, FMA, parallel launch)
- MetaSchedule autotuning on the convolution and matmul tasks that dominate the profile
- LiteRT conversion, operator histograms, XNNPACK delegation vs built-in kernels,
  delegate partition counts, and dynamic-range INT8 quantization

**LLM runtime path (llama.cpp)**
- GGUF conversion and tensor-name mapping from the Hugging Face checkpoint
- Block-quantization internals: vectorized NumPy dequantizers written from the
  `ggml-common.h` block layouts for `Q8_0` and `Q4_0`, validated against the reference
- Effective bits per weight derived from block structure vs actual on-disk file sizes
- ggml graph operator counts compared against the fused TVM and LiteRT graphs
- Roofline analysis: measured memory bandwidth, bytes read per generated token,
  predicted vs measured decode throughput, and arithmetic intensity of prefill vs decode
- Perplexity / size / speed trade-off across `F16 … Q2_K`, with and without an
  importance matrix for calibration
- Deployment search under a fixed budget (≤1 GB peak RSS including KV cache,
  ≥8 tok/s on 2 threads at depth 2048, 2048-token context)

## Method notes

- All timings use **2 threads**, batch size 1, with fixed seeds and fixed inputs.
- Inference latency is the median of 20 timed runs after 10 warm-up runs; model
  loading, conversion, and compilation are excluded and reported separately.
- `llama-bench` runs use at least 5 repetitions and report mean ± standard deviation.
- Numerical correctness is verified against PyTorch eager before anything is timed.
- Predictions (e.g. bandwidth-bound decode speed) are written down *before* the
  corresponding measurement is taken.
- Every IR dump, generated-code listing, and profiler output discussed is saved as a
  text artifact rather than quoted from memory.

## Layout

```
notebooks/
  tvm_relax_compilation.ipynb      # Relax lowering, TensorIR, codegen, MetaSchedule tuning
  litert_conversion_profiling.ipynb # .tflite conversion, XNNPACK profiling, INT8 quantization
  llamacpp_gguf_quantization.ipynb  # GGUF, dequantizers, roofline, perplexity, deployment
scripts/
  check_kernels.sh                 # poll run status / live logs for the benchmark jobs
```

The three notebooks install conflicting dependencies (`litert-torch` pins its own PyTorch,
JAX, and Transformers), so each is designed to run in its **own clean session**. Each one
writes an environment report and a verification summary before any measurement is taken.

## Running

CPU-only Linux x86-64. Each notebook installs what it needs and verifies the install
before running any benchmark.

Pinned versions:

| Component | Version |
|---|---|
| apache-tvm | 0.25.0 |
| apache-tvm-ffi | 0.1.12 |
| ai-edge-litert | 2.2.0 |
| litert-torch | 0.9.4 |
| ai-edge-quantizer | 0.9.0 |
| llama.cpp | tag `b12223` |

`apache-tvm-ffi` must be exactly 0.1.12 — a C++ signature changed in 0.1.13 and a newer
release makes `import tvm` fail against apache-tvm 0.25.0.

llama.cpp is built from source with `GGML_NATIVE=ON` (kernels compiled for the host CPU)
and `LLAMA_OPENSSL=OFF` (models are fetched with `huggingface_hub` instead):

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF
cmake --build llama.cpp/build --config Release -j "$(nproc)" --target \
      llama-simple llama-bench llama-quantize llama-perplexity \
      llama-imatrix llama-eval-callback
```

A `GGML_NATIVE=ON` build targets the exact CPU it was compiled on and will fault with
`Illegal instruction` on a different machine, so rebuild per environment.

## Status

Benchmark runs are in progress; measured results and plots will be added here once the
full sweeps complete. No numbers are published until they come from a logged run.

## Notes

Developed with substantial assistance from Claude (Anthropic) via Claude Code.
