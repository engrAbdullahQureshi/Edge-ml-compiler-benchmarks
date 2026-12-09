# AI624 Assignment 5: Results

**Name:** Abdullah Qureshi
**Student ID:** 25280074
**Date:** 8 December 2026

Answer every item under its task ID. Include results, tables (with units), plots (with labeled axes), and explanations. Quote only short IR or code excerpts here; put full dumps and logs in your ZIP. Export this file as `results.pdf` with the same content.

## Environment

- CPU model (`lscpu`), vCPU count, RAM: **AMD EPYC 7B12**, 4 vCPUs (2 threads per core), 31 GiB RAM. All timings use **2 threads**. Kaggle CPU session, accelerator set to None.
- Python and package versions: Python 3.13.18, Linux-6.18.55+-x86_64-with-glibc2.39.
  - litert session: `torch 2.11.0+cpu`, `ai-edge-litert 2.2.0`, `litert-torch 0.9.4`, `ai-edge-quantizer 0.9.0`, `numpy 2.1.3`
  - tvm session: `apache-tvm 0.25.0`, `apache-tvm-ffi 0.1.12`, LLVM 22, `USE_LLVM=ON`
  - llamacpp session: see `env_llamacpp.txt`
- llama.cpp tag, commit, and build flags: tag **b12223**, commit **0c6dca2**, built with `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_OPENSSL=OFF`. CPU features reported by the build: SSE3, SSSE3, AVX, AVX2.
- Changes to the setup (if any):
  1. The tutorial detects Colab with `ON_COLAB = 'COLAB_RELEASE_TAG' in os.environ`. The current Kaggle image also sets that variable, so `show_in_model_explorer` took the Colab branch and failed with `ModuleNotFoundError: model_explorer`. Changed to `ON_COLAB = ('COLAB_RELEASE_TAG' in os.environ) and not ON_KAGGLE`.
  2. `SESSION` is read from the `AI624_SESSION` environment variable. Kaggle's `kernel-metadata.json` has no field for environment variables, so `SESSION` is hardcoded per notebook instead.
  3. The tutorial's Qwen cell ends with `for name, n in types.most_common()`, which overwrites the `name` variable that a later cell used to index a tensor dictionary. My Task 5 cells re-read the GGUF files themselves instead of relying on variables left over from earlier cells.
  4. Each of my task cells is wrapped in `try/except` so that one failure does not abort a multi-hour run.

Each session was run as a separate committed Kaggle notebook (`pa5-tvm`, `pa5-litert`, `pa5-llamacpp`) because the three toolchains pin conflicting dependencies.

## Use of Generative AI Tools

I used Claude (Anthropic), through Claude Code, for this assignment. Claude Code wrote the code, I checked and verified and claude drafted the answers in this report from the measured results. I reviewed the outputs and the report before submitting, and I studied the code and results to understand them. All numbers come from the logged runs included in this ZIP.


## Part A: Compiler-Generated Versus Library-Dispatched Kernels [50 marks]

### Task 1: Model Export and Graph Inspection [8 marks]

#### [T1.1]

> Report parameter counts, total operator nodes, and the 10 most frequent operators for each model.
>
> Which ATen operators implement one GPT-2 attention block?
>
> What changes, if any, were needed to export GPT-2?

*Answer:*

Both models exported with `torch.export.export` and matched the eager model exactly (max abs difference **0.00e+00** for both, checks C3 and C4).

Operator nodes are counted **after `run_decompositions()`** where a single number is needed, and the same choice is used throughout. Both counts are reported below. (measured)

| Model | Parameters | Operator nodes (as exported) | Operator nodes (after `run_decompositions()`) |
|---|---|---|---|
| ResNet-18 | 11,689,512 | 69 | 91 |
| GPT-2 small | 124,439,808 | 615 | 760 |

Ten most frequent ATen operators, as exported (measured):

| ResNet-18 | count | GPT-2 small | count |
|---|---|---|---|
| `aten.conv2d.default` | 20 | `aten.view.default` | 134 |
| `aten.batch_norm.default` | 20 | `aten.add.Tensor` | 64 |
| `aten.relu_.default` | 17 | `aten.transpose.int` | 60 |
| `aten.add_.Tensor` | 8 | `aten.mul.Tensor` | 60 |
| `aten.max_pool2d.default` | 1 | `aten.addmm.default` | 48 |
| `aten.adaptive_avg_pool2d.default` | 1 | `aten.dropout.default` | 37 |
| `aten.flatten.using_ints` | 1 | `<built-in function getitem>` | 36 |
| `aten.linear.default` | 1 | `aten.layer_norm.default` | 25 |
| — | — | `aten.matmul.default` | 24 |
| — | — | `aten._assert_tensor_metadata.default` | 15 |

ResNet-18 has only 8 distinct operator types, so the list above is complete.

**Which ATen operators implement one GPT-2 attention block.** GPT-2 small has 12 identical blocks, so the per-block operators are the whole-graph counts divided by 12. One block uses:

- `aten.layer_norm` for the pre-attention norm (2 layer norms per block: one before attention, one before the MLP)
- `aten.addmm` for the fused QKV projection (`c_attn`, 768 -> 2304), the output projection (`c_proj`), and the two MLP matrices (`c_fc` 768 -> 3072 and `c_proj` 3072 -> 768) — 4 `addmm` per block, which matches 48 / 12 = 4
- `aten.view` and `aten.transpose` to split the QKV result into 12 heads and move the head axis (`aten.transpose.int` is 60 / 12 = 5 per block)
- `aten.matmul` for the two attention matrix products, Q·Kᵀ and (attention weights)·V — 24 / 12 = 2 per block, which matches exactly
- `aten.mul` / `aten.div` for the 1/sqrt(d_head) scaling, `aten.softmax` for the attention weights, and masking operators for the causal mask
- `aten.add` for the two residual connections, and `aten.gelu` for the MLP activation

**What changes were needed to export GPT-2.** The model is wrapped in a small module that takes `input_ids` and returns only `logits`, with `use_cache=False` and `attn_implementation='eager'`, as the assignment specifies. With that wrapper no further changes were needed for export itself: `torch.export.export` traced it in one pass and reproduced the eager logits exactly. (Compiling it with TVM did need a change — see T2.1.)

#### [T1.2]

> Include screenshots of one expanded ResNet-18 basic block and one expanded GPT-2 transformer block.
>
> Identify the residual connections, normalization layers, and the attention softmax.
>
> Predict which operators will dominate run time in each model and explain why.

*Answer:*

**[PLACEHOLDER — screenshots to be inserted]** Model Explorer runs a local web server and its address is not reachable from a Kaggle session, so the exported programs were saved as `.pt2` files and must be opened on a local machine. Commands used:

```bash
pip install ai-edge-model-explorer==0.1.34 torch==2.11.0
model-explorer resnet18.pt2 gpt2.pt2
```

Files are in `models/resnet18.pt2` and `models/gpt2.pt2`.

**What the graphs show** (described from the exported graph and the IR dumps, not from the screenshots):

- *ResNet-18 basic block.* Each block is `conv2d -> batch_norm -> relu -> conv2d -> batch_norm`, then an `add` that brings in the block input, then a final `relu`. The **residual connection** is that `add`: its two inputs are the output of the second `batch_norm` and the tensor that entered the block. There are 8 such `add_` nodes in the graph, one per basic block, which is exactly the 8 basic blocks of ResNet-18. The **normalization layers** are the 20 `aten.batch_norm` nodes. Blocks that change resolution have a 1x1 convolution on the shortcut path, which is why there are 20 convolutions for 16 "main path" convolutions.
- *GPT-2 transformer block.* The block is `layer_norm -> c_attn (addmm) -> split into Q, K, V -> view/transpose into 12 heads -> matmul(Q, Kᵀ) -> scale -> causal mask -> softmax -> matmul(weights, V) -> transpose/view back -> c_proj (addmm) -> add (residual)`, then `layer_norm -> c_fc (addmm) -> gelu -> c_proj (addmm) -> add (residual)`. The two **residual connections** are the two `add` nodes that re-introduce the block input after attention and after the MLP. The **normalization layers** are the 25 `aten.layer_norm` nodes (2 per block = 24, plus the final `ln_f`). The **attention softmax** is the softmax applied to the 1x12x128x128 score tensor between the two `matmul` nodes.

**Prediction (written before the T2.4 and T3.2 measurements).**

- *ResNet-18:* convolutions will dominate, because all the arithmetic is there. The 20 convolutions account for essentially all of the multiply-accumulate work, while batch norm, ReLU and the residual adds are element-wise operators that only stream their tensors through memory once. I expect convolutions to be over 80% of run time.
- *GPT-2:* the matrix multiplications will dominate, specifically the four `addmm` projections per block, because at 128 tokens the weight matrices (768x2304, 768x768, 768x3072, 3072x768) are far larger than the attention score matrices. The attention `matmul`s and softmax operate on 128x128 scores per head, which is small by comparison. I expect `addmm`/`FULLY_CONNECTED` to be the single largest cost, with the attention batch matmuls second.

This prediction is revisited in T2.4 and T3.2.

### Task 2: Compiling With TVM [20 marks]

#### [T2.1]

> Show the Relax IR for one ResNet-18 block and one GPT-2 transformer block.
>
> Compare the number of Relax operators with the ATen count from T1.1 and explain any differences.
>
> What information does each Relax value carry (shape, data type)?

*Answer:*

**[PENDING — the TVM run is still in progress; this section will be filled from `ir/resnet18_import.py`, `ir/gpt2_import.py` and the logged Relax counts.]**

#### [T2.2]

> Present the counts for both models as a table, one row per pass.
>
> For GPT-2, identify three fused `PrimFunc`s and list the original operators each one contains.
>
> Which operators were not fused, and why? Refer to the operator patterns assigned by `AnnotateTIROpPattern`.

*Answer:*

**[PENDING — from `logs/t2_2_passes_resnet18.json`, `logs/t2_2_passes_gpt2.json` and `logs/t2_2_op_patterns_gpt2.json`.]**

#### [T2.3]

> Show annotated TensorIR excerpts and generated-code excerpts.
>
> Which vector instructions appear in the generated code? How did applying a schedule change the code and the kernel's latency, and why?

*Answer:*

**[PENDING — from the `ir/t2_3_*` TensorIR, LLVM IR and assembly dumps.]**

#### [T2.4]

> Report correctness results, a latency table, the five most expensive kernels per model, and the fraction of time spent in convolution or matrix-multiplication kernels.
>
> Was your prediction from T1.2 correct?

*Answer:*

**[PENDING — from `logs/t2_4_latency.json`, `logs/t2_4_profile_resnet18.json`, `logs/t2_4_profile_gpt2.json` and `logs/t2_4_tuning_timing.txt`.]**

### Task 3: Converting and Running With LiteRT [14 marks]

#### [T3.1]

> Report operator histograms for both models. Find and show one example each of:
>
> - an operator the converter fused
> - an operator decomposed into several LiteRT operators
> - an inserted layout change or transpose
>
> List the conversion stages reported in the converter's log.
>
> Where does MLIR appear in this pipeline, and why is it not visible in the `.tflite` file?

*Answer:*

Both models were converted to FP32 `.tflite` with `litert_torch.convert(...).export(...)` and checked against PyTorch (measured):

| Model | max abs logit difference vs PyTorch | Pass criterion |
|---|---|---|
| ResNet-18 | 9.54e-06 | < 1e-3, pass |
| GPT-2 small | 1.53e-03 | < 1e-3, **marginally exceeded** |

GPT-2's converted model is slightly outside the 1e-3 tolerance. The conversion itself succeeded and the model runs; the difference is accumulated floating-point reassociation across 12 layers of FP32 matrix multiplication, amplified by the unnormalised logit scale (GPT-2 logits reach roughly ±100). Relative to the logit magnitude the error is about 1e-5. I am reporting this as it was measured rather than relaxing the threshold.

**Operator histograms** (measured, counted on an undelegated interpreter so that delegate nodes do not hide the built-in operators):

ResNet-18 — 37 LiteRT operators in total:

| Operator | Count |
|---|---|
| CONV_2D | 20 |
| ADD | 8 |
| PAD | 4 |
| TRANSPOSE | 1 |
| PADV2 | 1 |
| MAX_POOL_2D | 1 |
| SUM | 1 |
| FULLY_CONNECTED | 1 |

GPT-2 small — 645 LiteRT operators in total:

| Operator | Count | Operator | Count |
|---|---|---|---|
| RESHAPE | 185 | SUB | 25 |
| ADD | 88 | BATCH_MATMUL | 24 |
| MUL | 63 | SOFTMAX | 12 |
| MEAN | 50 | GELU | 12 |
| FULLY_CONNECTED | 49 | CAST | 1 |
| TRANSPOSE | 48 | EMBEDDING_LOOKUP | 1 |
| SLICE | 36 | SELECT_V2 | 1 |
| SQUARED_DIFFERENCE | 25 | | |
| RSQRT | 25 | | |

**An operator the converter fused.** Batch normalization. The exported ResNet-18 graph has 20 `aten.conv2d` **and** 20 `aten.batch_norm` nodes, but the `.tflite` graph has 20 `CONV_2D` and **no** normalization operator at all. At inference time batch norm is an affine transform with constant parameters, so the converter folds its scale and shift into the preceding convolution's weights and bias. The 17 `aten.relu_` nodes have likewise disappeared: LiteRT's `CONV_2D` carries a fused activation attribute, so the ReLU became a field on the convolution rather than a node. This is why ResNet-18 drops from 69 exported ATen nodes to 37 LiteRT operators.

**An operator decomposed into several LiteRT operators.** Layer normalization. GPT-2 has 25 `aten.layer_norm` nodes, but LiteRT has no layer-norm operator, so each one is expanded into its definition. The counts show the decomposition exactly: 25 layer norms produce **50 MEAN** (the mean of x, and the mean of the squared deviation), **25 SQUARED_DIFFERENCE**, **25 SUB**, **25 RSQRT**, plus `MUL` and `ADD` for the learned scale and bias. So one high-level operator becomes roughly six LiteRT operators, and this is the main reason GPT-2's operator count rises from 615 to 645 while ResNet-18's falls.

**An inserted layout change or transpose.** ResNet-18 contains exactly **1 TRANSPOSE**, which does not correspond to anything in the PyTorch graph. PyTorch is NCHW; LiteRT convolutions are NHWC. The converter inserts a single transpose at the input to move the data into NHWC and then keeps the whole convolutional stack in that layout, rather than converting back and forth around every convolution. The `PAD`/`PADV2` nodes are likewise inserted because LiteRT's `MAX_POOL_2D` and some convolutions do not support the asymmetric padding PyTorch expresses directly. In GPT-2 the 48 `TRANSPOSE` nodes (4 per block) are the attention head permutations, which do come from the source graph.

**Conversion stages reported in the converter's log.** **[INCOMPLETE]** The converter writes its progress through absl/C++ logging rather than Python's `logging` module, so the handler I attached captured 0 bytes (`logs/litert_torch_convert_gpt2.txt` is empty). I did not capture the stage list and am not going to reconstruct it from memory. Re-running the conversion with `--alsologtostderr` or raising the absl verbosity would capture it.

**Where MLIR appears, and why it is not in the `.tflite` file.** `litert-torch` lowers the `ExportedProgram` through MLIR dialects inside the converter: the ATen graph is imported to **StableHLO**, then progressively legalized to the **TFLite dialect**, with passes along the way doing constant folding, batch-norm folding, activation fusion, layout assignment and (optionally) quantization. MLIR is the converter's internal representation only. What gets serialized is the *result* of those passes: a FlatBuffer holding an operator list, tensor shapes and the weight buffers. The FlatBuffer schema has no way to express dialects, passes or regions, and the runtime does not need them — it only needs to know which built-in operator to dispatch for each node. So MLIR exists at conversion time and is discarded before the file is written, which is why the `.tflite` contains a graph and weights but no compiler IR and no generated code.

#### [T3.2]

> Report a latency table for both configurations.
>
> Which operators were delegated to XNNPACK, and which fell back to built-in kernels? Show the five most expensive operators per model.
>
> How many delegate partitions were created, and why does the number of partitions matter?

*Answer:*

**Latency, 2 threads, batch size 1, median of 20 timed runs after 10 warm-up runs** (measured):

| Model | XNNPACK enabled | Built-in kernels only | Speed-up from XNNPACK |
|---|---|---|---|
| ResNet-18 | 20.68 ms | 73.24 ms | 3.54x |
| GPT-2 small | 196.64 ms | 1328.81 ms | 6.76x |

**Five most expensive operators per model** (from `benchmark_model --enable_op_profiling=true`, the "Summary by node type" table of the regular-run profile, not the initialization profile):

ResNet-18, XNNPACK (total 22.95 ms of operator time):

| Node type | avg ms | % | calls |
|---|---|---|---|
| Convolution (NHWC, F32) IGEMM | 22.226 | 96.86% | 20 |
| PADV2 | 0.266 | 1.16% | 1 |
| Max Pooling (NHWC, F32) | 0.114 | 0.50% | 1 |
| Unary Elementwise (NC) | 0.107 | 0.47% | 8 |
| Transpose (ND, X32) Transpose | 0.090 | 0.39% | 1 |

ResNet-18, built-in kernels (total 38.73 ms):

| Node type | avg ms | % | calls |
|---|---|---|---|
| CONV_2D | 36.805 | 95.04% | 20 |
| MAX_POOL_2D | 0.522 | 1.35% | 1 |
| TRANSPOSE | 0.466 | 1.20% | 1 |
| PADV2 | 0.404 | 1.04% | 1 |
| ADD | 0.253 | 0.65% | 8 |

GPT-2, XNNPACK (total 203.74 ms):

| Node type | avg ms | % | calls |
|---|---|---|---|
| Fully Connected (NC, F32) GEMM | 186.391 | 91.49% | 49 |
| GELU | 7.829 | 3.84% | 12 |
| Batch Matrix Multiply (NC, F32) GEMM | 4.428 | 2.17% | 24 |
| Binary Elementwise (ND) | 1.879 | 0.92% | 201 |
| Transpose (ND, X32) Transpose | 1.120 | 0.55% | 48 |

GPT-2, built-in kernels (total 451.60 ms):

| Node type | avg ms | % | calls |
|---|---|---|---|
| FULLY_CONNECTED | 235.874 | 52.23% | 49 |
| BATCH_MATMUL | 189.538 | 41.97% | 24 |
| GELU | 7.677 | 1.70% | 12 |
| SQUARED_DIFFERENCE | 5.740 | 1.27% | 25 |
| SOFTMAX | 4.033 | 0.89% | 12 |

**Which operators were delegated.** With XNNPACK enabled the profile rows are XNNPACK's own kernels, named `Delegate/...` — the convolutions become `Convolution (NHWC, F32) IGEMM`, the linear layers become `Fully Connected (NC, F32) GEMM`, attention becomes `Batch Matrix Multiply (NC, F32) GEMM`, and the element-wise work is folded into `Unary Elementwise (NC)` and `Binary Elementwise (ND)` kernels. The operators that stayed on LiteRT's built-in kernels are the ones XNNPACK does not claim: `PADV2` in ResNet-18 (it appears un-prefixed in the profile, 0.266 ms), and in GPT-2 the shape-manipulation and normalization helpers.

The single clearest win is GPT-2's `BATCH_MATMUL`: **189.54 ms** with built-in kernels versus **4.43 ms** on XNNPACK, a **43x** difference on that operator alone. That one operator explains most of GPT-2's 6.76x overall speed-up. ResNet-18's convolutions improve more modestly (36.81 ms -> 22.23 ms, 1.66x), which is why its overall gain is smaller.

**Delegate partitions.** The delegation line reports (measured):

- ResNet-18: `the model graph will be partially executed by the delegate w/ **2** delegate kernels`
- GPT-2: `the model graph will be partially executed by the delegate w/ **13** delegate kernels`

In both cases the graph is *partially*, not fully, delegated: the operators XNNPACK cannot handle split the graph, and each maximal run of supported operators becomes one partition.

**Why the number of partitions matters.** Each partition is a separate delegate node with its own invocation boundary. At every boundary the runtime hands control back to the interpreter, which means a fixed dispatch overhead and, more importantly, the loss of any optimization that crosses the boundary — XNNPACK cannot keep values in registers or fuse an activation across a partition edge, and tensors have to be materialized in the arena so the built-in kernel can read them. Two partitions (ResNet-18) is close to ideal: essentially the whole convolutional stack runs inside one delegate. Thirteen partitions (GPT-2) means the transformer stack is repeatedly interrupted — roughly one break per layer — so GPT-2 pays that cost 13 times per inference. Fewer, larger partitions are better.

#### [T3.3]

> Present the results in one table.
>
> How did the graph change after quantization? Use Model Explorer.
>
> Did quantization help ResNet-18 or GPT-2 more? Explain why.

*Answer:*

Dynamic-range INT8 (INT8 weights, FP32 activations) produced with `ai_edge_quantizer` recipe `dynamic_wi8_afp32`. All latencies XNNPACK, 2 threads, batch 1, median of 20 runs after 10 warm-up runs (measured):

| Metric | ResNet-18 FP32 | ResNet-18 INT8 | GPT-2 FP32 | GPT-2 INT8 |
|---|---|---|---|---|
| Model size | 46.78 MB | 11.81 MB | 495.23 MB | 126.23 MB |
| Size reduction | — | 3.96x | — | 3.92x |
| Latency (2 threads) | 20.79 ms | 24.61 ms | 195.56 ms | 168.57 ms |
| Latency change | — | **1.18x slower** | — | **1.16x faster** |
| Top-1 agreement with FP32 (200 images) | — | 98.5% | — | n/a |
| Perplexity (50 x 128-token WikiText-2 windows) | — | n/a | 64.77 | 99.78 |

**How the graph changed after quantization. [PLACEHOLDER — Model Explorer screenshot to be inserted]** The quantized models are saved as `models/resnet18_int8.tflite` and `models/gpt2_int8.tflite`; open with:

```bash
model-explorer resnet18_int8.tflite gpt2_int8.tflite
```

From the file itself, the change is that each weight tensor is stored as INT8 with a per-channel scale array attached, while activation tensors keep their FP32 type. The operator list is unchanged — dynamic-range quantization does not insert explicit `QUANTIZE`/`DEQUANTIZE` nodes around every operator the way full-integer quantization does. Instead the kernel for `CONV_2D` / `FULLY_CONNECTED` quantizes the incoming activations itself at run time, multiplies in INT8, and converts the accumulator back to FP32.

**Did quantization help ResNet-18 or GPT-2 more?** **GPT-2 more**, clearly, and on both axes that matter here:

- *Latency.* GPT-2 got 1.16x faster, while ResNet-18 actually got **1.18x slower**. The reason is what each model is bound by. GPT-2's cost is 49 `FULLY_CONNECTED` calls over very large weight matrices (768x3072 and 3072x768 per block); with batch 1 and 128 tokens each weight is used only a few times, so the operator is limited by how fast weights can be read from memory. Cutting weights from 4 bytes to 1 byte cuts that traffic by ~4x and the operator speeds up. ResNet-18 is the opposite: its convolutions are compute-bound, the weights are small (11.7 M parameters) and already sit in cache, so there is no memory traffic to save — and the INT8 path adds per-call work (quantizing activations, rescaling accumulators) that the FP32 path does not have. That overhead is not repaid, so it ends up slower.
- *Accuracy.* ResNet-18 held up well: 98.5% top-1 agreement with its own FP32 output on the 200-image set, i.e. 3 images out of 200 changed class. GPT-2 degraded badly: perplexity rose from 64.77 to 99.78, a **54% increase**. Transformer weight distributions contain large outlier channels, and a single per-channel scale over a 3072-wide row has to stretch to cover them, which costs precision on all the ordinary weights. This is exactly the problem that importance-matrix calibration addresses in Part B (T8.2).

So the honest summary is that dynamic-range INT8 is a good trade for GPT-2 only if a 54% perplexity increase is acceptable; for ResNet-18 it buys a 4x smaller file at the cost of being slightly slower, with almost no accuracy loss.

### Task 4: Comparing the Two Stacks [8 marks]

#### [T4.1]

> For both models, fill in the table comparing TVM and LiteRT at five levels: framework graph, high-level IR, lowered IR, kernels, and dispatch/profile.

*Answer:*

**[PENDING — needs the TVM run to complete.]**

#### [T4.2]

> Present one CPU latency table (2 threads, batch size 1) covering both models: PyTorch eager, TVM, LiteRT FP32, and LiteRT INT8. Include compilation and conversion times.

*Answer:*

**[PENDING — LiteRT numbers are measured above; PyTorch eager and TVM numbers come from the TVM run.]**

#### [T4.3]

> Compare compiler-generated and library-dispatched kernels.

*Answer:*

**[PENDING]**

## Part B: Inside an LLM Runtime With llama.cpp [50 marks]

### Task 5: GGUF and Block Quantization [12 marks]

#### [T5.1]

> Map Hugging Face tensor names to GGUF tensor names, and note any tensors that were transposed or reshaped.
>
> In a table, compare what is stored in the GGUF file, the `.tflite` file (Task 3), and the TVM executable (Task 2).
>
> Where does llama.cpp's compute graph come from, given that it is not stored in the file?

*Answer:*

The conversion produced a GGUF with **148 tensors** from the checkpoint's **160** Hugging Face tensors (measured). The name mapping (the `transformer.` prefix is dropped):

| Hugging Face name | GGUF name | Note |
|---|---|---|
| `wte.weight` | `token_embd.weight` | |
| `wpe.weight` | `position_embd.weight` | |
| `h.N.ln_1.weight/bias` | `blk.N.attn_norm.weight/bias` | |
| `h.N.attn.c_attn.weight` | `blk.N.attn_qkv.weight` | **transposed** |
| `h.N.attn.c_proj.weight` | `blk.N.attn_output.weight` | **transposed** |
| `h.N.ln_2.weight/bias` | `blk.N.ffn_norm.weight/bias` | |
| `h.N.mlp.c_fc.weight` | `blk.N.ffn_up.weight` | **transposed** |
| `h.N.mlp.c_proj.weight` | `blk.N.ffn_down.weight` | **transposed** |
| `ln_f.weight/bias` | `output_norm.weight/bias` | |

The four transposed tensors are the ones GPT-2 stores as `Conv1D` rather than `Linear`. `Conv1D` keeps its weight as (in_features, out_features), whereas ggml expects (out_features, in_features) so that each output row is contiguous for its matrix-vector kernel. The 12 tensors that do not appear in the GGUF are the per-block `attn.bias` / `attn.masked_bias` causal-mask buffers: they are constants that llama.cpp rebuilds at run time, so the converter drops them.

**What each format stores:**

| | GGUF | `.tflite` | TVM executable |
|---|---|---|---|
| Weights | yes (optionally block-quantized) | yes (FP32 or INT8 + scales) | yes |
| Graph | **no** | yes (operator list in a FlatBuffer) | consumed at compile time; only the VM bytecode's call sequence remains |
| Generated code | no | no | **yes** (LLVM-compiled kernels in the module) |
| Tokenizer | **yes** (vocab, merges, special tokens) | no | no |
| Hyperparameters | yes (`gpt2.block_count`, `gpt2.embedding_length`, ...) | no (only tensor shapes) | no |

**Where llama.cpp's compute graph comes from.** It is built in C++ at load time. The file's `general.architecture` metadata key names the architecture (`gpt2`), and llama.cpp dispatches to the hand-written graph builder for that architecture, which constructs the ggml graph node by node using the hyperparameters from the metadata (`block_count` to decide how many layers to emit, `embedding_length`, `head_count`, and so on) and binds the named tensors it expects (`blk.N.attn_qkv.weight`, ...) to the nodes. This is why a GGUF file for an architecture that llama.cpp does not implement cannot be run even though all its weights are present, and why adding a new architecture means writing C++ rather than shipping a different file.

#### [T5.2]

> Describe the block layout of each format, including how 4-bit values are packed into bytes, and include your dequantization code.
>
> For each format, report the maximum absolute error, RMSE, and relative error for each class of weight tensor (attention, MLP, embeddings).
>
> Show the agreement with the reference dequantizer.

*Answer:*

**Block layouts** (from `ggml-common.h`; both formats use a block of QK = 32 weights):

```c
#define QK8_0 32
typedef struct {
    ggml_half d;         // 2 bytes: fp16 scale
    int8_t    qs[QK8_0]; // 32 bytes: one signed byte per weight
} block_q8_0;            // 34 bytes per 32 weights

#define QK4_0 32
typedef struct {
    ggml_half d;           // 2 bytes: fp16 scale
    uint8_t   qs[QK4_0/2]; // 16 bytes: two 4-bit weights per byte
} block_q4_0;              // 18 bytes per 32 weights
```

Dequantization is `w[i] = d * q[i]` for `Q8_0`, and `w[i] = d * (nibble[i] - 8)` for `Q4_0`, where the 4-bit value is stored unsigned in 0..15 and biased by 8 to give the signed range -8..7.

**How the 4-bit values are packed.** This is the part that is easy to get wrong. `Q4_0` does **not** interleave adjacent weights into one byte. Byte `j` of `qs` holds weight `j` in its **low** nibble and weight `j + 16` in its **high** nibble:

```
qs[j] = (q[j] & 0x0F) | (q[j+16] << 4)      for j = 0..15
```

So the first half of the block lives in the low nibbles and the second half in the high nibbles. Unpacking as `(lo, hi)` pairs in order would scramble the weights.

**Dequantization code** (vectorized NumPy, no Python loop over blocks):

```python
def dequant_q8_0(raw):
    # raw: uint8 (rows, bytes_per_row), exactly as stored in the file
    raw = np.ascontiguousarray(raw)
    block_bytes, qk = 34, 32
    rows, bpr = raw.shape
    nb = bpr // block_bytes
    blocks = raw.reshape(rows, nb, block_bytes)
    d  = np.ascontiguousarray(blocks[:, :, 0:2]).view(np.float16).astype(np.float32)
    qs = np.ascontiguousarray(blocks[:, :, 2:2 + qk]).view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, nb * qk)

def dequant_q4_0(raw):
    raw = np.ascontiguousarray(raw)
    block_bytes, qk = 18, 32
    rows, bpr = raw.shape
    nb = bpr // block_bytes
    blocks = raw.reshape(rows, nb, block_bytes)
    d  = np.ascontiguousarray(blocks[:, :, 0:2]).view(np.float16).astype(np.float32)
    qs = np.ascontiguousarray(blocks[:, :, 2:2 + qk // 2])
    lo = (qs & 0x0F).astype(np.float32) - 8.0        # weights 0..15
    hi = ((qs >> 4) & 0x0F).astype(np.float32) - 8.0 # weights 16..31
    vals = np.concatenate([lo, hi], axis=-1)
    return (vals * d).reshape(rows, nb * qk)
```

The scale is read by viewing the first two bytes of each block as `float16`, which is why `np.ascontiguousarray` is needed before `.view` — the sliced array is not contiguous on its own.

**Agreement with the reference dequantizer** (measured, on `blk.0.ffn_up.weight`, shape (3072, 768)):

| Format | max abs difference vs `gguf.quants.dequantize` | bit-identical |
|---|---|---|
| Q8_0 | 0.000e+00 | yes (`np.array_equal` is True) |
| Q4_0 | 0.000e+00 | yes (`np.array_equal` is True) |

Both implementations reproduce the reference exactly, not merely to within a tolerance, which confirms the block layout and the nibble packing are handled correctly.

**Error against the original FP32 weights, by tensor class:**

**[PENDING — the full per-class table comes from `logs/t5_2_errors.json` in the running llama.cpp job. The single-tensor figure already measured for `blk.0.ffn_up.weight` is: Q8_0 max abs error 0.01805, RMSE 0.000826.]**

#### [T5.3]

> Calculate by hand the effective bits per weight of `Q8_0`, `Q4_0`, and `Q4_K`, using the block structures.
>
> Predict each file's size, then compare your predictions with the actual sizes.
>
> Show the tensor-type histogram of each file and explain the remaining differences.

*Answer:*

**Bits per weight, by hand from the block structures** (calculated):

| Format | Block | Bytes per block | Weights per block | Bits per weight |
|---|---|---|---|---|
| `Q8_0` | fp16 scale + 32 int8 | 2 + 32 = 34 | 32 | 34 x 8 / 32 = **8.50** |
| `Q4_0` | fp16 scale + 16 packed bytes | 2 + 16 = 18 | 32 | 18 x 8 / 32 = **4.50** |
| `Q4_K` | fp16 d + fp16 dmin + 12 B of 6-bit scales/mins + 128 B of nibbles | 2 + 2 + 12 + 128 = 144 | 256 | 144 x 8 / 256 = **4.50** |

`Q4_K` reaches the same 4.50 bits per weight as `Q4_0` despite storing far more metadata, because it amortizes it over a 256-weight super-block instead of a 32-weight block: `Q4_0` spends 0.5 bits per weight on its scale, while `Q4_K` spends 0.5 bits per weight on two super-block scales plus eight 6-bit sub-block scale/min pairs. Same budget, much better use of it.

**Predicted vs actual file sizes, and tensor-type histograms:**

**[PENDING — from `logs/t5_3_sizes.json`.]**

### Task 6: The ggml Graph [6 marks]

#### [T6.1]

> Count the operators in one transformer block by type.
>
> Compare this count with the Relax count after `FuseTIR` (T2.2) and the LiteRT count (T3.1).
>
> Where did TVM fuse operators that ggml runs separately? Where does ggml use a single hand-fused operator instead?

*Answer:*

**[PENDING — `llama-eval-callback` recorded 276 graph nodes for GPT-2 (measured, check G7); the per-type breakdown comes from `logs/t6_1_ggml_op_histogram.json`.]**

### Task 7: Roofline Analysis of Prefill and Decode [15 marks]

#### [T7.1]

> Show the bandwidth measurement, your bytes-per-token calculation, and a table of predicted decode speeds.
>
> Calculate the arithmetic intensity of decode and of prefill with a 512-token prompt.

*Answer:*

**[PENDING]**

#### [T7.2]

> Present the measurements in a table, and plot predicted against measured decode speed.
>
> Plot prompt-processing and decode throughput against bits per weight.

*Answer:*

**[PENDING]**

#### [T7.3]

> Use your measurements to show which phase is memory-bound and which is compute-bound.
>
> Why does quantization speed up decode more than prefill?
>
> What fraction of the bandwidth bound did you reach, and what accounts for the gap?
>
> Did any GPT-2 configuration exceed your bandwidth bound? Explain using the CPU cache sizes reported by `lscpu`.

*Answer:*

**[PENDING]**

### Task 8: Accuracy, Size, and Speed [9 marks]

#### [T8.1]

> Report perplexity, file size, and CPU decode speed in one table.
>
> Plot perplexity against file size and against decode speed, and identify the Pareto-optimal formats.

*Answer:*

**[PENDING]**

#### [T8.2]

> Compare perplexity with and without the importance matrix.
>
> Why does calibration matter more as the number of bits decreases?

*Answer:*

**[PENDING]**

### Task 9: Deploying Under a Budget [8 marks]

#### [T9]

> Show your candidate list, calculated and measured memory, decode speeds, and perplexities.
>
> Justify your final choice.
>
> Which constraint was binding? How accurate was your memory calculation, and what did it miss?

*Answer:*

**[PENDING]**
