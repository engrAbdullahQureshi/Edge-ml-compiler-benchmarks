# Edge ML Compiler & Runtime Benchmarks

A CPU-only study of how three execution stacks take the same models from a framework graph
down to running kernels, and what that costs in latency, memory and accuracy.

Everything here is measured. Each number comes from a logged run included in `results/`, on a
single fixed machine (AMD EPYC 7B12, 4 vCPU, 31 GiB), **2 threads**, batch size 1, median of 20
timed runs after 10 warm-ups.

| Stack | Approach | Kernels |
|---|---|---|
| **Apache TVM** (Relax) | Compiles ahead of time, generating code per model and target | Generated from loop-level IR, tuned by search |
| **LiteRT** (ex-TensorFlow Lite) | Converts to a portable FlatBuffer, dispatches at run time | Hand-optimized library (XNNPACK / built-ins) |
| **llama.cpp** (ggml) | Builds the graph in C++ at load time from file metadata | Hand-written SIMD kernels per op/type/backend |

Models: **ResNet-18** (1×3×224×224) and **GPT-2 small** (batch 1, 128 tokens) for the compiler
comparison; **Qwen2.5-1.5B-Instruct** for the LLM runtime work.

---

## Headline findings

**1. The hand-written kernel library beat the compiler, by a lot.**

| Model | PyTorch eager | TVM (autotuned) | LiteRT + XNNPACK |
|---|---|---|---|
| ResNet-18 | 50.5 ms | 102.1 ms | **20.8 ms** |
| GPT-2 small | 370.3 ms | 1884.7 ms | **195.6 ms** |

**2. But autotuning is what makes a compiler viable at all** — a 34–47× swing:

| Build | ResNet-18 | GPT-2 |
|---|---|---|
| fused, unscheduled | 2706 ms | 70,333 ms |
| + DLight (rule-based) | 2741 ms | 43,839 ms |
| + MetaSchedule (search) | **78 ms** | **1497 ms** |

The generated assembly shows why: FMA instructions go 244 → 2738 and parallel-loop launches
0 → 21 once a schedule is applied.

**3. A compiler is only as good as where you point the search.** TVM's GPT-2 profile is
dominated by `transpose3` at **533 ms — 28% of total runtime for an operator that performs no
arithmetic.** The tuning budget covered matmuls only, so every untuned operator stayed a serial,
unvectorized loop. That single oversight accounts for much of the gap to LiteRT.

**4. Quantization helps memory-bound work and hurts compute-bound work.**
Dynamic-range INT8 made GPT-2 **16% faster** but ResNet-18 **18% slower** — ResNet's weights
already sit in cache, so there is no traffic to save and the quantize/rescale overhead is pure
cost.

**5. The roofline only applies above last-level cache.** Qwen (753 MB–3.5 GB) tracks the
bandwidth bound closely. GPT-2 **exceeds it** — its ~85 MB of weights fit inside the 55 MiB L3,
so decode streams from cache rather than DRAM.

**6. Calibration is a low-bit rescue, not a general fix.** An importance matrix improved
Q3_K_M perplexity by 1.3% but Q2_K by **14.7%** — at 2 bits there are only 4 levels per weight,
so *which* weights absorb the error becomes decisive.

**7. Under a hard 1 GB budget, memory binds before speed.** Of 12 candidate configurations
only `Q2_K` fit; `Q3_K_M` met the throughput target comfortably but missed the memory ceiling
by 366 MB. The naive "weights + KV cache" estimate under-predicted real peak RSS by up to
**44%** — it misses the compute buffer, which scales with context rather than model size.

![Perplexity vs file size](figures/t8_1_ppl_vs_size.png)

---

## What is measured

**Compiler path (TVM vs LiteRT)**
- `torch.export` graph capture; ATen operator histograms before/after `run_decompositions()`
- Relax IR lowering pass by pass — `LegalizeOps` → `AnnotateTIROpPattern` → `FuseOps` →
  `FuseTIR` → `DeadCodeElimination` — tracking operator, `call_tir` and `PrimFunc` counts
- TensorIR inspection and the generated LLVM IR / assembly (vectorization, FMA, parallel launch)
- MetaSchedule autotuning on the convolution and matmul tasks that dominate the profile
- LiteRT conversion, operator histograms, XNNPACK delegation vs built-in kernels, delegate
  partition counts, and dynamic-range INT8 quantization

**LLM runtime path (llama.cpp)**
- GGUF conversion and tensor-name mapping from the Hugging Face checkpoint
- Block-quantization internals: vectorized NumPy dequantizers written from the `ggml-common.h`
  block layouts for `Q8_0` and `Q4_0`, **verified bit-exact** against the reference implementation
- Effective bits per weight derived from block structure vs actual on-disk file sizes
- ggml graph operator counts compared against the fused TVM and LiteRT graphs
- Roofline analysis: measured bandwidth, bytes read per token, predicted vs measured decode
  throughput, arithmetic intensity of prefill vs decode
- Perplexity / size / speed trade-off across `F16 … Q2_K`, with and without an importance matrix
- Deployment search under a fixed budget (≤1 GB peak RSS incl. KV cache, ≥8 tok/s on 2 threads
  at depth 2048, 2048-token context)

## Method notes

- Fixed seeds and fixed inputs throughout; numerical correctness is verified against PyTorch
  before anything is timed (ResNet-18 top-1 agreement 100%, GPT-2 next-token agreement 100%).
- `llama-bench` runs use ≥5 repetitions and report mean ± standard deviation.
- Predictions are written down *before* the corresponding measurement is taken.
- Every IR dump, generated-code listing and profiler output discussed is saved as a text
  artifact in `results/` rather than quoted from memory.
- Where a measurement is unreliable it is labelled as such rather than presented as a bound —
  see the bandwidth caveat in the roofline section.

## Layout

```
notebooks/
  tvm_relax_compilation.ipynb        Relax lowering, TensorIR, codegen, MetaSchedule tuning
  litert_conversion_profiling.ipynb  .tflite conversion, XNNPACK profiling, INT8 quantization
  llamacpp_gguf_quantization.ipynb   GGUF, dequantizers, roofline, perplexity, deployment
results/
  tvm/        per-pass Relax IR, TensorIR, LLVM IR + assembly, tuning records, profiles
  litert/     operator histograms, benchmark_model per-operator profiles
  llamacpp/   bandwidth, llama-bench sweeps, perplexity, imatrix, deployment candidates
figures/      plots referenced above
scripts/      run-status polling, figure generation
```

Notebooks are the executed versions, with outputs inline.

## Running

CPU-only Linux x86-64. The three toolchains pin conflicting dependencies (`litert-torch`
installs its own PyTorch, JAX and Transformers), so **each notebook runs in its own clean
session**. Each installs what it needs, writes an environment report, and runs verification
checks before any measurement.

| Component | Version |
|---|---|
| apache-tvm | 0.25.0 |
| apache-tvm-ffi | 0.1.12 |
| ai-edge-litert | 2.2.0 |
| litert-torch | 0.9.4 |
| ai-edge-quantizer | 0.9.0 |
| torch | 2.11.0+cpu |
| llama.cpp | tag `b12223` (commit `0c6dca2`) |

`apache-tvm-ffi` must be exactly 0.1.12 — a C++ signature changed in 0.1.13 and any newer
release makes `import tvm` fail against apache-tvm 0.25.0.

llama.cpp is built from source with kernels compiled for the host CPU:

```bash
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF
cmake --build llama.cpp/build --config Release -j "$(nproc)" --target \
      llama-simple llama-bench llama-quantize llama-perplexity \
      llama-imatrix llama-eval-callback
```

A `GGML_NATIVE=ON` build targets the exact CPU it was compiled on and faults with
`Illegal instruction` elsewhere, so rebuild per environment.

Model files (`.gguf`, `.tflite`, `.pt2`) are not committed — they run to hundreds of megabytes.
The commands that produce each one are in the notebooks.

## Notes

Developed with substantial assistance from Claude (Anthropic) via Claude Code.
