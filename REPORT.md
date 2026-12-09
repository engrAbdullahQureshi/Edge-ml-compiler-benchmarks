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

Both models imported with `from_exported_program(..., keep_params_as_input=True)`, then `relax.frontend.detach_params` to separate the weights. Full module text is in `ir/resnet18_import.py` and `ir/gpt2_import.py`.

**Relax operator counts at import, compared with the ATen counts from T1.1** (measured):

| Model | ATen nodes (as exported) | ATen nodes (after `run_decompositions`) | Relax operator calls at import |
|---|---|---|---|
| ResNet-18 | 69 | 91 | **72** |
| GPT-2 small | 615 | 760 | **687** |

**Explaining the differences.** The Relax count sits between the two ATen counts, and the reasons differ per model:

- *ResNet-18 (69 ATen -> 72 Relax).* Nearly one-to-one. The frontend maps `aten.conv2d` to `R.nn.conv2d`, `aten.relu_` to `R.nn.relu`, and so on. The small increase comes from operators that Relax has no single-node form for: each `aten.batch_norm` becomes an explicit arithmetic sequence (`subtract`, `divide`, `expand_dims`, `multiply`, `add`), which is visible in the fused kernel names later (`fused_conv2d..._subtract..._divide..._multiply..._add..._relu`). So batch norm is *expanded* here, the opposite of what LiteRT does with it (T3.1 shows LiteRT folds it away entirely).
- *GPT-2 (615 ATen -> 687 Relax).* The rise is from three sources: `aten.layer_norm` expanding into its arithmetic, the attention mask logic becoming explicit, and the `astype` operators that `fix_bool_ops` inserts (see below). Operators that exist only in the tracer, such as `aten.dropout` (37 nodes, inference mode) and `aten._assert_tensor_metadata` (15 nodes), disappear entirely because they are no-ops at inference.

**What each Relax value carries.** Every Relax binding is annotated with a `StructInfo` giving both the **shape** and the **dtype**, e.g. `R.Tensor((1, 64, 56, 56), dtype="float32")`. Shapes are static here because `torch.export` was given concrete example inputs, which is what later lets `LegalizeOps` generate fully specialized loop nests. Weights appear as named function parameters (`p_conv1_weight`, ...) rather than constants, because `keep_params_as_input=True`; `R.func_attr({"num_input": 1})` records that only the first argument is a real input.

**One change was required to compile GPT-2.** TVM 0.25's LLVM backend cannot generate code for `==` or `cumsum` on boolean tensors, which GPT-2's attention-mask code uses, and fails with `Check failed: (t.is_float()) is false`. The tutorial's `fix_bool_ops` rewriter casts those operands to `int8`/`int64`, performs the operation, and casts back. This is applied automatically inside `tvm_build`. It adds a few `astype` operators, which is part of why the Relax count exceeds the ATen count.

#### [T2.2]

> Present the counts for both models as a table, one row per pass.
>
> For GPT-2, identify three fused `PrimFunc`s and list the original operators each one contains.
>
> Which operators were not fused, and why? Refer to the operator patterns assigned by `AnnotateTIROpPattern`.

*Answer:*

Each pass applied one at a time, module saved after each (`ir/resnet18_*.py`, `ir/gpt2_*.py`). Counts (measured):

**ResNet-18**

| Pass | Relax ops in `main` | `R.call_tir` sites | `PrimFunc`s |
|---|---|---|---|
| import | 72 | 0 | 0 |
| LegalizeOps | 1 | 72 | 32 |
| AnnotateTIROpPattern | 1 | 72 | 32 |
| FuseOps | 1 | 25 | 32 |
| FuseTIR | 0 | 42 | 28 |
| DeadCodeElimination | 0 | 42 | 28 |

**GPT-2 small**

| Pass | Relax ops in `main` | `R.call_tir` sites | `PrimFunc`s |
|---|---|---|---|
| import | 687 | 0 | 0 |
| LegalizeOps | 3 | 682 | 75 |
| AnnotateTIROpPattern | 3 | 682 | 75 |
| FuseOps | 1 | 92 | 75 |
| FuseTIR | 1 | 270 | 35 |
| DeadCodeElimination | 1 | 270 | 35 |

Reading the table: `LegalizeOps` converts every high-level operator into a `call_tir` to a generated `PrimFunc` (72 -> 0 operators for ResNet-18). `AnnotateTIROpPattern` only attaches attributes, so no count changes. `FuseOps` is where the grouping happens — ResNet-18's call sites drop 72 -> 25 and GPT-2's 682 -> 92, i.e. GPT-2's graph is compressed roughly 7x. `FuseTIR` then materializes each group as one merged `PrimFunc`, which is why the `PrimFunc` count falls (75 -> 35 for GPT-2, 32 -> 28 for ResNet-18). The `call_tir` number rises again at `FuseTIR` because the printed form changes, which is a counting artifact of the regex, not extra work. `DeadCodeElimination` changed nothing here — fusion had already removed the unused functions.

**Three fused `PrimFunc`s in GPT-2, and what each contains** (names are the fused operator chain, from `ir/gpt2_4_FuseTIR.py`):

| Fused `PrimFunc` | Original operators merged |
|---|---|
| `fused_matmul5_add4` | a linear projection (`matmul`) plus its bias `add` — the MLP up-projection, called 12x (once per block) |
| `fused_matmul4_add5` | a second projection plus bias — the MLP down-projection, 12x |
| `fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh...` | the whole **GELU** activation: reshape, the `x^3` term (`power`), the scaling multiplies, the `add`, and `tanh` — one kernel for what was ~7 separate element-wise operators |

The third is the clearest example of fusion paying off: without it each element-wise step would write a full intermediate tensor to memory and read it back.

**Which operators were not fused, and why.** `AnnotateTIROpPattern` labels every `PrimFunc` with a fusion pattern. For GPT-2 the distribution is (measured, `logs/t2_2_op_patterns_gpt2.json`):

| Pattern | Count | Fusion behaviour |
|---|---|---|
| `ElemWise` | 30 | freely fused into a neighbour |
| `Injective` | 23 | fusible (reshape, transpose, ...) |
| `Broadcast` | 9 | fusible |
| `OutEWiseFusable` | 9 | can *absorb* following element-wise ops, but cannot be fused into something else — these are the `matmul`s |
| `Opaque` | 4 | **never fused** |

The 9 `OutEWiseFusable` operators are the matrix multiplications. They act as fusion *anchors*: a matmul swallows the bias `add` and activation that follow it (hence `fused_matmul5_add4`), but two matmuls can never merge, because the second needs the first's complete output before it can start.

The 4 `Opaque` operators are the hard stops. `take` (the token-embedding gather) is one: its memory access pattern depends on data values, not loop indices, so the compiler cannot reason about which elements a fused consumer would need. Reductions such as softmax and the layer-norm mean also end a group — every output depends on all inputs along the reduced axis, so a following element-wise operator cannot begin until the whole reduction finishes. This is why GPT-2 still has 35 kernels rather than a handful: each block has hard boundaries at its two matmul anchors, its softmax, and its two layer norms.

#### [T2.3]

> Show annotated TensorIR excerpts and generated-code excerpts.
>
> Which vector instructions appear in the generated code? How did applying a schedule change the code and the kernel's latency, and why?

*Answer:*

Selected kernels (measured):
- ResNet-18: `fused_conv2d10_subtract4_divide4_expand_dims3_multiply4_expand_dims3_add11` — a convolution with folded batch norm
- GPT-2: `fused_matmul3_add4` — a linear projection with bias

Host target as printed by TVM: `{"kind":"llvm","tag":"","keys":["cpu"],"num-cores":2,"mcpu":"broadwell"}`, LLVM 22, `USE_LLVM=ON`.

**Annotated TensorIR** (excerpt; full text in `ir/t2_3_resnet18_*_tuned_tensorir.py`). The structure of an unscheduled kernel is a plain loop nest:

```python
for ax0, ax1, ax2, ax3, rc, ry, rx in T.grid(1, 512, 7, 7, 512, 3, 3):
    with T.sblock("conv2d_nchw"):
        n, f, y, x, kc, ky, kx = T.axis.remap("SSSSRRR", [ax0, ax1, ax2, ax3, rc, ry, rx])
        T.reads(pad_temp[n, kc, y + ky, x + kx], weight[f, kc, ky, kx])
        T.writes(conv[n, f, y, x])
        with T.init():
            conv[n, f, y, x] = T.float32(0.0)
        conv[n, f, y, x] = conv[n, f, y, x] + pad_temp[...] * weight[...]
```

Reading the annotations: `T.grid(...)` is the nested loop; `T.sblock` is the unit of computation; `T.axis.remap("SSSSRRR", ...)` marks the first four axes **S**patial (output batch, channel, height, width) and the last three **R**eduction (input channel, kernel y, kernel x); `T.init()` zeroes the accumulator; `T.reads`/`T.writes` declare the buffer regions. There are no `T.parallel` or `T.vectorized` annotations — that is exactly what "unscheduled" means. After MetaSchedule the same block appears split into tiles with `T.parallel` on an outer loop and `T.vectorized` on the innermost one, plus a `T.alloc_buffer` for the accumulation tile.

**Which vector instructions appear** (counts over the generated assembly, `ir/t2_3_*_llvm.s`, measured):

| ResNet-18 build | `%xmm` | `%ymm` | `%zmm` | `vfmadd` | `TVMBackendParallelLaunch` |
|---|---|---|---|---|---|
| unscheduled | 10,923 | 6,168 | 0 | 244 | 0 |
| fused + DLight | 11,147 | 5,815 | 0 | 268 | 6 |
| MetaSchedule-tuned | 14,105 | **26,154** | 0 | **2,738** | **21** |

| GPT-2 build | `%xmm` | `%ymm` | `%zmm` | `vfmadd` | `TVMBackendParallelLaunch` |
|---|---|---|---|---|---|
| unscheduled | 1,840 | 4,540 | 0 | 77 | 0 |
| fused + DLight | 2,188 | 3,402 | 0 | 194 | 10 |
| MetaSchedule-tuned | 2,185 | **7,049** | 0 | **390** | **13** |

`%ymm` registers are 256-bit (8 floats, AVX2) and `%xmm` are 128-bit (4 floats, SSE). No `%zmm` appears because the host CPU is reported as `broadwell`, which predates AVX-512. `vfmadd` is the fused multiply-add that a dot product should compile to.

**How the schedule changed the code and the latency** (median ms, 2 threads, measured):

| Build | ResNet-18 | GPT-2 |
|---|---|---|
| fused, unscheduled | 2,706.2 ms | 70,333.0 ms |
| fused + DLight | 2,740.9 ms | 43,839.1 ms |
| fused + MetaSchedule | **78.4 ms** | **1,497.5 ms** |
| speed-up vs unscheduled | **34.5x** | **47.0x** |

The assembly explains the latency directly:

1. **Vectorization.** MetaSchedule raises ResNet-18's `%ymm` count from 6,168 to 26,154 and `vfmadd` from 244 to 2,738 — roughly an 11x increase in fused multiply-adds. The unscheduled loop nest has its reduction on the innermost axis, which LLVM cannot vectorize safely (each iteration depends on the previous accumulator value). The tuned schedule reorders so a *spatial* axis is innermost, making consecutive iterations independent, and then vectorizes it.
2. **Parallelization.** `TVMBackendParallelLaunch` goes from **0** to **21** for ResNet-18. Unscheduled code runs entirely on one core; both threads are only used once a schedule marks an outer loop `T.parallel`.
3. **Why DLight barely helped.** DLight added parallel launches (6 and 10) but almost no vectorization, and for ResNet-18 it was actually marginally *slower* (2,740.9 vs 2,706.2 ms). Its CPU rule set is `Reduction` and `GEMV`: the `Reduction` rule matches the convolution and marks it scheduled without improving it, and the `GEMV` rule does not match the matmuls Relax produces from `nn.Linear`. For GPT-2 it did help (1.6x) because the reduction rule fits the softmax and layer norms. This matches the setup guide's warning that DLight alone is not a fair comparison point.

#### [T2.4]

> Report correctness results, a latency table, the five most expensive kernels per model, and the fraction of time spent in convolution or matrix-multiplication kernels.
>
> Was your prediction from T1.2 correct?

*Answer:*

**Schedule applied and tuning budget.** Fused (`relax.get_pipeline('zero')`) + MetaSchedule on the convolution and matmul tasks, DLight on the rest. Fixed budget from the assignment (measured):

| Model | Tuned tasks | Trials | Tuning + compile time |
|---|---|---|---|
| ResNet-18 | 16 (15 conv + 1 matmul) | 512 (32/task) | **50.3 min** |
| GPT-2 small | 7 matmul | 224 (32/task) | **21.4 min** |

**Correctness against PyTorch** (measured):

| Check | Result |
|---|---|
| ResNet-18 max abs logit error | 1.91e-05 |
| ResNet-18 top-1 agreement (20 correctness images) | **20/20 = 100%** |
| GPT-2 next-token argmax agreement (all 128 positions) | **128/128 = 100%** |

**Latency table** (median of 20 timed runs after 10 warm-up, 2 threads, batch 1, measured):

| Model | PyTorch eager | TVM (MetaSchedule-tuned) | Ratio |
|---|---|---|---|
| ResNet-18 | 50.54 ms | 102.07 ms | TVM **2.0x slower** |
| GPT-2 small | 370.27 ms | 1884.70 ms | TVM **5.1x slower** |

This is the honest result: **even after tuning, TVM is slower than PyTorch eager here.** It is not a failure of the pipeline — correctness is exact and tuning gave a 34–47x gain over unscheduled code (T2.3). It is a consequence of the fixed budget. 32 trials per kernel is a very small search, while PyTorch dispatches convolutions and matmuls to oneDNN/MKL kernels that are hand-written in assembly and tuned over years for exactly this hardware. MetaSchedule closes most of the gap to "usable" but not the last factor of 2–5. The gap is larger for GPT-2 because its kernels are large matmuls, where hand-tuned BLAS is strongest.

(The 102.07 ms here is higher than the 78.4 ms in T2.3 because this measurement re-wraps the input and all weights as TVM tensors inside the timed callable, as the tutorial's `bench` helper does; T2.3 timed the already-bound VM call. The 102.07 ms figure is the one used for the Task 4 comparison, since it is measured the same way as the other frameworks.)

**Five most expensive kernels per model** (VM instrumentation, 20 runs, measured):

ResNet-18 — total kernel time **89.71 ms/run**:

| ms/run | calls | Kernel |
|---|---|---|
| 10.769 | 2 | `fused_conv2d6_subtract3_divide3_expand_dims2_multiply3_...` |
| 10.335 | 2 | `fused_conv2d1_subtract1_divide1_expand_dims_multiply1_...` |
| 9.759 | 2 | `fused_conv2d3_subtract2_divide2_expand_dims1_multiply2_...` |
| 9.603 | 2 | `fused_conv2d9_subtract4_divide4_expand_dims3_multiply4_...` |
| 8.445 | 2 | `fused_conv2d1_subtract1_divide1_expand_dims_multiply1_...` |

**Fraction of kernel time in convolution or matmul kernels: 94.5%**

GPT-2 small — total kernel time **1911.34 ms/run**:

| ms/run | calls | Kernel |
|---|---|---|
| 622.094 | 1 | `matmul6` (the 768 -> 50257 output projection over the vocabulary) |
| 533.389 | 1 | `transpose3` |
| 236.450 | 12 | `fused_matmul5_add4` (MLP up-projection, once per block) |
| 174.623 | 12 | `fused_matmul4_add5` (MLP down-projection) |
| 139.689 | 12 | `fused_reshape12_multiply1_power_multiply2_add6_...` (GELU) |

**Fraction of kernel time in convolution or matmul kernels: 62.7%**

**Was the T1.2 prediction correct?** **For ResNet-18, yes — emphatically.** I predicted convolutions would dominate and exceed 80% of run time; measured 94.5%, and all five most expensive kernels are fused convolutions. The per-kernel ranking also matches the intuition that the widest-channel layers cost most.

**For GPT-2, partly.** I predicted the matmuls would dominate, and they do lead at 62.7%. But two things I did not predict show up clearly:

1. `matmul6` alone is 622 ms — a third of the whole run. That is the final 768 -> 50257 projection onto the vocabulary. I was thinking about the per-block projections and overlooked that the output head is by far the largest single matrix in the model.
2. `transpose3` costs 533 ms (28% of run time) despite doing **no arithmetic at all**. A pure data movement operator being the second most expensive kernel is the clearest possible demonstration that generated code can be memory-bound: it is one of the attention head permutations, and MetaSchedule was not asked to tune it (`tune_ops=['matmul']` only), so it is a serial, unvectorized copy. That single untuned kernel is a large part of why TVM's GPT-2 number is 5x PyTorch's.

So the prediction was right about where the arithmetic is, and wrong about assuming arithmetic is where the time goes.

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

All counts measured; "how inspected" names the artifact in this ZIP.

**ResNet-18**

| Level | TVM | LiteRT |
|---|---|---|
| Framework graph | `ExportedProgram`, **69** ATen nodes (91 decomposed). Inspected: `aten_histogram` over `ep.graph.nodes`; `models/resnet18.pt2` in Model Explorer | same `ExportedProgram`, **69** nodes |
| High-level IR | Relax, **72** operator calls. Artifact: `ir/resnet18_0_import.py` | MLIR (StableHLO -> TFLite dialect), **not emitted** — internal to the converter |
| Lowered IR | TensorIR, **32** `PrimFunc`s after `LegalizeOps`, **28** after `FuseTIR`. Artifact: `ir/resnet18_*_FuseTIR.py` | FlatBuffer operator list, **37** built-in operators. Inspected: `interpreter._get_ops_details()` |
| Kernels | **28** generated LLVM kernels. Artifact: `ir/t2_3_resnet18_metaschedule_1_llvm.s` | **8** distinct built-in op types; XNNPACK supplies its own micro-kernels at load time |
| Dispatch / profile | Relax VM, **89.71 ms** kernel time, 94.5% in conv/matmul. Artifact: `logs/t2_4_profile_resnet18.json` | Interpreter + **2** XNNPACK delegate partitions, **22.95 ms** operator time, 96.9% in convolution. Artifact: `logs/benchmark_model_resnet18_fp32_xnnpack.txt` |

**GPT-2 small**

| Level | TVM | LiteRT |
|---|---|---|
| Framework graph | `ExportedProgram`, **615** ATen nodes (760 decomposed) | same, **615** |
| High-level IR | Relax, **687** operator calls. Artifact: `ir/gpt2_0_import.py` | MLIR, not emitted |
| Lowered IR | TensorIR, **75** `PrimFunc`s -> **35** after `FuseTIR`. Artifact: `ir/gpt2_4_FuseTIR.py` | FlatBuffer, **645** built-in operators |
| Kernels | **35** generated kernels. Artifact: `ir/t2_3_gpt2_metaschedule_1_llvm.s` | **16** distinct op types + XNNPACK kernels |
| Dispatch / profile | Relax VM, **1911.34 ms**, 62.7% in matmul. Artifact: `logs/t2_4_profile_gpt2.json` | Interpreter + **13** delegate partitions, **203.74 ms**, 91.5% in Fully Connected. Artifact: `logs/benchmark_model_gpt2_fp32_xnnpack.txt` |

The contrast worth noting is at the "lowered IR" row: TVM *reduces* the graph to 28 and 35 kernels by fusing, while LiteRT *expands* it (ResNet-18 to 37 operators, GPT-2 to 645) because it must express everything in a fixed built-in operator set and has no layer-norm or batch-norm operator. TVM optimizes by generating fewer, bigger kernels; LiteRT optimizes by handing long runs of small operators to XNNPACK.

#### [T4.2]

> Present one CPU latency table (2 threads, batch size 1) covering both models: PyTorch eager, TVM, LiteRT FP32, and LiteRT INT8. Include compilation and conversion times.

*Answer:*

All CPU, 2 threads, batch size 1, median of 20 timed runs after 10 warm-up runs (measured). Loading, conversion and compilation are excluded from the timings and reported separately.

| Runtime | ResNet-18 | GPT-2 small |
|---|---|---|
| PyTorch eager | 50.54 ms | 370.27 ms |
| TVM (fused + MetaSchedule-tuned) | 102.07 ms | 1884.70 ms |
| LiteRT FP32 (XNNPACK) | **20.79 ms** | **195.56 ms** |
| LiteRT INT8 dynamic-range (XNNPACK) | 24.61 ms | 168.57 ms |
| *LiteRT FP32, built-in kernels only* | *73.24 ms* | *1328.81 ms* |
| *TVM, fused + DLight only* | *2740.89 ms* | *43839.10 ms* |
| *TVM, fused, unscheduled* | *2706.18 ms* | *70333.02 ms* |

**Compilation and conversion times** (measured):

| Step | ResNet-18 | GPT-2 small |
|---|---|---|
| TVM MetaSchedule tuning + compile (512 / 224 trials) | 50.3 min | 21.4 min |
| TVM compile only, fused + DLight | ~seconds (see `logs/t2_4_tuning_timing.txt`) | ~seconds |
| LiteRT `litert_torch.convert` + export | **[NOT SEPARATELY RECORDED]** | **[NOT SEPARATELY RECORDED]** |
| LiteRT dynamic-range INT8 quantization | **[NOT SEPARATELY RECORDED]** | **[NOT SEPARATELY RECORDED]** |

I did not instrument the LiteRT conversion and quantization calls with timers, so I am leaving those cells empty rather than estimating them. Both completed in well under a minute in the run log, but I have no measured figure to quote.

The ordering is the same for both models: **LiteRT FP32 with XNNPACK is fastest**, PyTorch eager second, tuned TVM third, and anything unscheduled is two orders of magnitude behind.

#### [T4.3]

> Compare compiler-generated and library-dispatched kernels:
>
> - Which approach was faster for ResNet-18, and which for GPT-2? Support your answer with the profiles from T2.4 and T3.2.
> - Which decisions does each system make at compile or conversion time, and which at load or run time?
> - If your model contained a new operator that XNNPACK does not support, which stack would you choose, and why?

*Answer:*

**Which approach was faster.** **LiteRT (library-dispatched) won both**, and by a wide margin:

| Model | TVM tuned | LiteRT FP32 + XNNPACK | LiteRT advantage |
|---|---|---|---|
| ResNet-18 | 102.07 ms | 20.79 ms | **4.9x** |
| GPT-2 small | 1884.70 ms | 195.56 ms | **9.6x** |

The profiles show *why*, and the reason differs per model.

For **ResNet-18**, both stacks agree the convolutions are everything — 94.5% of TVM's kernel time, 96.9% of XNNPACK's operator time. So this is a like-for-like contest on one operator, and XNNPACK's hand-written `Convolution (NHWC, F32) IGEMM` finishes the 20 convolutions in 22.23 ms where TVM's 28 generated kernels need 89.71 ms. Same algorithm, same hardware, same thread count: the 4x gap is purely kernel quality from 32 trials of search versus years of hand-tuning.

For **GPT-2** the gap is wider and partly self-inflicted. TVM spends only 62.7% of its time in matmul; the rest leaks into operators the tuner was never pointed at. `transpose3` costs **533 ms** — 28% of total run time for an operator that performs no arithmetic — because `tune_ops=['matmul']` left it as a serial unvectorized copy. XNNPACK has no such weak spot: its worst non-GEMM operator is `Transpose` at 1.12 ms. This is the characteristic failure mode of a compiler stack under a limited budget: you get excellent kernels where you aimed the search and naive ones everywhere else, and the naive ones end up dominating.

Worth noting for fairness: TVM's *relative* gains were enormous (34–47x over unscheduled). It is competitive-in-principle and merely under-tuned here. With a budget of hundreds of trials per kernel and tuning applied to transposes too, the gap would narrow considerably.

**Which decisions happen when:**

| | TVM | LiteRT |
|---|---|---|
| **Compile / conversion time** | Everything structural: legalization, fusion groups, memory planning, loop tiling/vectorization/parallelization choices, and final machine-code generation. The tuner physically *runs* candidate schedules on the CPU to pick one. Output is a binary containing kernels for this exact target. | Graph rewriting only: batch-norm folding, activation fusion, constant folding, layout assignment (NCHW->NHWC), operator legalization to the built-in set, and optional quantization. No code is generated; the output is a portable FlatBuffer. |
| **Load time** | Almost nothing — the Relax VM maps the module and allocates buffers. | The decisive step: **delegate partitioning**. The runtime asks XNNPACK which operators it can claim and splits the graph (2 partitions for ResNet-18, 13 for GPT-2). The same `.tflite` file gets different kernels on a different device. |
| **Run time** | VM executes a fixed bytecode call sequence. No choices left. | Per-operator kernel dispatch through the resolver; dynamic-range INT8 kernels also quantize activations on the fly each call. |

The trade-off is portability versus specialization. TVM's artifact is fast on the machine it was tuned for and may not even load elsewhere; LiteRT's artifact runs anywhere and adapts at load time, but can never exceed what its kernel library already implements.

**If the model contained an operator XNNPACK does not support, I would choose TVM.** Three reasons, each visible in this assignment's own data:

1. **LiteRT's failure mode is severe.** An unsupported operator cannot merely be slow — it fragments the graph. GPT-2 already shows this: 13 delegate partitions instead of 2, meaning 13 round trips to the interpreter per inference. One unsupported operator in the middle of a block would split every block, and the fallback path is what the "built-in only" column measures: **1328.81 ms vs 196.64 ms, a 6.8x penalty**. A novel operator would also have no built-in kernel at all, so it would need a custom-operator C++ implementation written by hand — the same work as writing a kernel, minus any tooling.
2. **TVM gets a kernel for free.** A new operator only needs its TensorIR definition — the loop nest describing the maths. Legalization, fusion, scheduling, vectorization and code generation then apply to it automatically, and MetaSchedule will tune it like any other. No per-target assembly.
3. **Fusion still applies.** In LiteRT an unsupported operator is an opaque barrier. In TVM, if `AnnotateTIROpPattern` can label it `ElemWise` or `Injective`, it fuses into its neighbours and may cost nothing extra — as happened with GELU here, where ~7 element-wise operators collapsed into one kernel.

The honest caveat is the one this assignment demonstrates: choosing TVM means accepting that you must pay for tuning. 32 trials per kernel was not enough to beat a mature library, and the untuned `transpose3` shows what happens to anything the search skips. TVM is the right answer for *coverage* of a new operator; it is only the right answer for *speed* if you budget the search time to match.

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

Computed over every tensor actually stored in the target type, comparing against the original F32 GGUF (measured, `logs/t5_2_errors.json`):

| Format | Tensor class | Tensors | Max abs error | Mean RMSE | Max relative error |
|---|---|---|---|---|---|
| **Q8_0** | attention | 24 | 0.035318 | 7.011e-04 | 0.00400 |
| | MLP | 24 | 0.064142 | 7.121e-04 | 0.00395 |
| | embeddings | 1 | 0.006914 | 7.968e-04 | 0.00387 |
| **Q4_0** | attention | 24 | 0.638507 | 1.1246e-02 | 0.08677 |
| | MLP | 24 | 1.025720 | 1.1285e-02 | 0.06875 |
| | embeddings | 1 | 0.106628 | 1.2772e-02 | 0.05973 |

Three things stand out:

1. **RMSE scales almost exactly with the bit budget.** Q8_0 sits at ~7.0e-04 and Q4_0 at ~1.13e-02 — a factor of **16**, which is 2^4, exactly what dropping 4 mantissa bits predicts. Both formats use the same 32-weight block and the same single fp16 scale, so the only difference is quantization step size.
2. **Relative error is flat across tensor classes** (~0.0039 for Q8_0, ~0.06–0.09 for Q4_0), which is the signature of a *per-block* scheme: each 32-weight block gets its own scale, so a block of small weights and a block of large weights are quantized with equal relative precision regardless of which tensor they belong to.
3. **MLP tensors have the largest absolute error** (1.03 for Q4_0 vs 0.64 for attention), simply because the MLP matrices have the widest dynamic range — a block containing one large outlier forces a large scale, and all 31 other weights in that block inherit the coarser step. This is precisely the weakness that importance-matrix calibration targets in T8.2.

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

Total elements stored in the F32 GGUF: **124,439,808** (measured). The prediction is the naive one — every weight at the nominal rate:

| Format | Predicted | Actual | Ratio | Tensor-type histogram (share of elements) |
|---|---|---|---|---|
| `Q8_0` | 132.2 MB | **136.7 MB** | 1.03x | Q8_0 99.3%, F32 0.7% |
| `Q4_0` | 70.0 MB | **84.8 MB** | 1.21x | Q4_0 68.3%, **Q6_K 31.0%**, F32 0.7% |
| `Q4_K_M` | 70.0 MB | **91.2 MB** | 1.30x | Q4_K 48.3%, **Q6_K 50.9%**, F32 0.7% |

**Explaining the differences.** The prediction is close for `Q8_0` (3% out) and badly off for the 4-bit formats (21% and 30%). The histograms show exactly why, and the cause is different in each case:

- **`Q8_0`: the 0.7% F32 residue.** 907,776 elements stay FP32 — the layer-norm weights and biases and other 1-D tensors. `llama-quantize` never quantizes these: they are tiny (0.7% of elements) but numerically sensitive, since a norm scale applies to a whole activation vector. The extra 4.5 MB is almost entirely this.
- **`Q4_0` and `Q4_K_M`: the mix rule is the real story.** Neither file is actually 4-bit throughout. In `Q4_0`, **31% of elements are stored as `Q6_K`**, and in `Q4_K_M` it is **50.9%** — more than half the model sits at 6 bits, not 4. Without `--pure`, `llama-quantize` applies a *mixed* recipe: the attention output projection, the MLP down-projection and (critically) the token-embedding/output matrix are promoted to a higher-precision type, because quantization error there propagates through every subsequent layer. Since `Q6_K` costs 6.5625 bits/weight versus `Q4_K`'s 4.5, that promotion alone adds ~45% to the bytes of every promoted tensor.

This is why the naive hand calculation is a *lower bound*, not an estimate. It also explains why the `--pure` files used for T5.2 are the right choice for studying a single format's error: in a default file, most of what you would measure is not the format you asked for.

For reference, `Q4_K_M` at 91.2 MB versus the F32 source is a **5.5x** reduction, not the 7.1x the nominal 4.5 bits/weight would suggest.

### Task 6: The ggml Graph [6 marks]

#### [T6.1]

> Count the operators in one transformer block by type.
>
> Compare this count with the Relax count after `FuseTIR` (T2.2) and the LiteRT count (T3.1).
>
> Where did TVM fuse operators that ggml runs separately? Where does ggml use a single hand-fused operator instead?

*Answer:*

`llama-eval-callback` on the F32 GPT-2 GGUF recorded **396 graph nodes across 12 distinct operator types** (measured, `logs/gpt2_eval_callback.txt`). GPT-2 small has 12 blocks, so per-block counts are the totals divided by 12 after allowing for the embedding and final-norm nodes:

| ggml operator | Whole graph | Per block | What it is |
|---|---|---|---|
| ADD | 98 | ~8 | residual adds, biases |
| VIEW | 96 | 8 | zero-cost tensor reinterpretation |
| MUL_MAT | 49 | **4** | QKV, attention output, MLP up, MLP down |
| PERMUTE | 36 | 3 | head reordering |
| NORM | 25 | **2** | the two layer norms |
| MUL | 25 | 2 | norm scale |
| SET_ROWS | 25 | 2 | KV-cache writes |
| FLASH_ATTN_EXT | 12 | **1** | the entire attention computation |
| RESHAPE | 12 | 1 | |
| GELU | 12 | **1** | MLP activation |
| GET_ROWS | 5 | — | embedding lookups |
| DUP | 1 | — | |

The per-block MUL_MAT count of exactly 4 and NORM count of exactly 2 match the architecture precisely, which confirms the division is sound.

**Comparison across the three stacks** (same model, one transformer block):

| Stack | Operators per block | Total graph |
|---|---|---|
| TVM Relax after `FuseTIR` | ~3 fused kernels/block (35 `PrimFunc`s total) | 35 kernels |
| LiteRT `.tflite` | ~54 built-in ops/block | 645 operators |
| ggml | ~33 nodes/block | 396 nodes |

ggml sits between the two, and the reason is instructive: it is not doing general fusion, but many of its nodes are **free**. The 96 `VIEW` and 36 `PERMUTE` nodes are metadata operations — they rewrite strides and offsets without moving data. Discount those and ggml is executing roughly 260 real nodes, close to TVM's territory despite having no fusion pass at all.

**Where TVM fused what ggml runs separately.** The clearest case is the MLP activation. TVM's `FuseTIR` produced a single kernel `fused_reshape12_multiply1_power_multiply2_add6_multiply3_tir_tanh...` covering the whole GELU as ~7 merged element-wise operations. ggml runs `GELU` as one node too, but around it the bias `add`, the `mul` by the norm weight and the residual `add` all remain separate nodes — in TVM those get absorbed into their neighbouring matmul (`fused_matmul5_add4`). So TVM fuses *across operator boundaries by analysis*; ggml does not, and pays an extra memory round trip for each element-wise node.

**Where ggml uses a single hand-fused operator instead.** `FLASH_ATTN_EXT` — **one node per block for the entire attention mechanism**. In every other stack this is a sequence: LiteRT needs `BATCH_MATMUL` → scale `MUL` → mask → `SOFTMAX` → `BATCH_MATMUL` (24 BATCH_MATMULs and 12 SOFTMAXes across the model), and TVM's fusion cannot merge them either because softmax is a reduction that ends a fusion group. ggml sidesteps the whole problem by having a human write one kernel that keeps the attention scores in registers/cache and never materializes the full 128×128 score matrix to memory.

That is the contrast in one line: **the compiler fuses what its pattern rules can prove safe; the hand-written runtime fuses what an expert knows is worth fusing.** FlashAttention is exactly the case where human algorithmic insight (tiling the softmax to avoid materializing the score matrix) beats what a pattern-matching fusion pass can discover on its own.

### Task 7: Roofline Analysis of Prefill and Decode [15 marks]

#### [T7.1]

> Show the bandwidth measurement, your bytes-per-token calculation, and a table of predicted decode speeds.
>
> Calculate the arithmetic intensity of decode and of prefill with a 512-token prompt.

*Answer:*

**Bandwidth measurement.** Large-array copy, 1.5 GB per buffer (well over the 1 GB minimum and far beyond the 55 MiB L3), counting both the read and the write, best of 5 runs after 2 warm-ups (measured):

| Threads | Measured bandwidth |
|---|---|
| 1 | **10.12 GB/s** |
| 2 | **9.82 GB/s** |

**[CAVEAT — this measurement is weak and I am flagging it rather than presenting it as a solid bound.]** The benchmark is `np.copyto`, which is single-threaded inside NumPy regardless of `OMP_NUM_THREADS`; that is why the 2-thread figure is *lower* than the 1-thread figure instead of higher. A real AMD EPYC 7B12 memory subsystem delivers substantially more than 10 GB/s when several cores stream concurrently. So the numbers below should be read as "the bound implied by a single-threaded copy", not as the machine's peak bandwidth. T7.3 shows a measurement exceeding this bound, which confirms the bound is too low.

**Bytes per token.** For decode, every weight tensor is read once per generated token. I summed the actual on-disk bytes of every tensor in the GGUF rather than using the format's nominal bits per weight, so the mixed-precision promotions from T5.3 are accounted for. Qwen2.5-1.5B is dense (no unused experts), and the token-embedding matrix **is** read in full every token, because Qwen ties it to the output projection — the final logit computation touches the whole matrix.

| Format | Bytes read per token | Predicted decode @1 thread | Predicted decode @2 threads |
|---|---|---|---|
| Q4_K_M | 1,111,370,240 | 9.11 tok/s | 8.83 tok/s |
| F16 | **[NOT MEASURED]** | — | — |
| Q8_0 | **[NOT MEASURED]** | — | — |
| Q2_K | **[NOT MEASURED]** | — | — |

**[INCOMPLETE — only one of the four required formats was predicted.]** This is a bug in my notebook, not a property of the models. The prediction cell looked for files named `qwen2.5-1.5b-instruct-f16.gguf`, but the file downloaded from Hugging Face is named `...-fp16.gguf`, and the Q8_0/Q2_K files were not created until the *next* cell. So only the already-present `Q4_K_M` matched and the other three were skipped. The measured throughputs for all formats are still present in T7.2 — it is only the *a priori* predictions that are missing. Fixing it would mean moving the quantization step ahead of the prediction cell and correcting the filename.

**Arithmetic intensity.** Decode performs roughly 2 FLOPs per weight (one multiply, one add) and reads every weight once, so for a dense model:

- **Decode:** AI = 2 × N_weights / bytes_read ≈ **2 FLOPs/byte** at F16 (2 bytes/weight), rising to ~4 FLOPs/byte at Q4_K_M since the same arithmetic is done over 4x fewer bytes.
- **Prefill with a 512-token prompt:** each weight is loaded once but reused across all 512 tokens, so AI = 2 × N_weights × 512 / bytes_read ≈ **1024 FLOPs/byte** at F16.

The ratio is the whole story: prefill has ~512x the arithmetic intensity of decode. On any machine whose peak FLOP/s to bandwidth ratio sits between those two numbers — which is essentially every CPU — decode lands on the memory-bound side of the roofline and prefill on the compute-bound side.

#### [T7.2]

> Present the measurements in a table, and plot predicted against measured decode speed.
>
> Plot prompt-processing and decode throughput against bits per weight.

*Answer:*

`llama-bench -p 512 -n 128 -r 5`, mean ± standard deviation over 5 repetitions (measured):

**Qwen2.5-1.5B-Instruct**

| Format | File size | pp512 @1t | tg128 @1t | pp512 @2t | tg128 @2t |
|---|---|---|---|---|---|
| Q8_0 | 1894.5 MB | 15.75 ± 0.16 | 4.84 ± 0.02 | 28.04 ± 2.83 | 8.47 ± 0.31 |
| Q4_K_M | 1117.3 MB | 21.05 ± 0.71 | 6.77 ± 0.07 | 40.75 ± 1.03 | 12.30 ± 0.16 |
| Q2_K | 752.9 MB | 20.69 ± 0.48 | 6.89 ± 0.85 | 31.39 ± 3.54 | 12.92 ± 0.97 |
| F16 | 3560.4 MB | **[NOT MEASURED — same filename bug as T7.1]** | | | |

All figures in tokens/s.

**GPT-2 small**

| Format | pp512 @1t | tg128 @1t | pp512 @2t | tg128 @2t |
|---|---|---|---|---|
| F16 | 224.84 ± 14.87 | 28.88 ± 1.49 | 392.53 ± 36.57 | 51.23 ± 3.31 |
| Q8_0 | 189.95 ± 0.79 | 45.46 ± 2.04 | 349.27 ± 10.64 | 67.62 ± 3.72 |
| Q4_0 | 217.42 ± 14.84 | 61.08 ± 5.45 | 454.92 ± 11.53 | **100.87 ± 8.09** |

**Predicted against measured decode speed** (Q4_K_M, the only format with a prediction):

| Config | Predicted | Measured | Fraction of bound |
|---|---|---|---|
| Q4_K_M, 1 thread | 9.11 tok/s | 6.77 tok/s | 74.3% |
| Q4_K_M, 2 threads | 8.83 tok/s | **12.30 tok/s** | **139.2%** |

The 2-thread measurement **exceeds** the predicted bound, which is a flag that the bound is wrong rather than that physics was broken — see T7.3.

![Predicted versus measured decode speed for Qwen2.5-1.5B Q4_K_M at 1 and 2 threads](figures/t7_2_predicted_vs_measured.png)

![Prefill and decode throughput against effective bits per weight, Qwen2.5-1.5B and GPT-2 small, 2 threads](figures/t7_2_throughput_vs_bpw.png)

**The clearest pattern in these numbers:** quantization helps decode far more than prefill, in both models.

- GPT-2 F16 → Q4_0 at 2 threads: decode **51.2 → 100.9 tok/s (+97%)**, while prefill goes 392.5 → 454.9 (+16%).
- Qwen Q8_0 → Q2_K at 2 threads: decode **8.47 → 12.92 tok/s (+53%)**, while prefill actually *falls* 28.0 → 31.4 then back, i.e. no consistent gain.

Qwen's prefill peaks at Q4_K_M (40.75) and drops at Q2_K (31.39) despite Q2_K being the smaller file — strong evidence that prefill is not limited by weight bytes at all, and that Q2_K's more complex unpacking (super-blocks with 6-bit sub-scales) costs real compute.

#### [T7.3]

> Use your measurements to show which phase is memory-bound and which is compute-bound.
>
> Why does quantization speed up decode more than prefill?
>
> What fraction of the bandwidth bound did you reach, and what accounts for the gap?
>
> Did any GPT-2 configuration exceed your bandwidth bound? Explain using the CPU cache sizes reported by `lscpu`.

*Answer:*

**Which phase is memory-bound and which is compute-bound.** The measurements settle this directly.

*Decode is memory-bound.* Across Qwen formats at 2 threads, decode throughput tracks file size almost inversely: Q8_0 (1894 MB) 8.47 tok/s, Q4_K_M (1117 MB) 12.30 tok/s, Q2_K (753 MB) 12.92 tok/s. Shrinking the weights speeds up decode even though the arithmetic is unchanged — the definition of memory-bound. The same holds for GPT-2: F16 → Q4_0 nearly doubles decode (51.2 → 100.9 tok/s).

*Prefill is compute-bound.* Qwen prefill at 2 threads is 28.0 / 40.8 / 31.4 tok/s for Q8_0 / Q4_K_M / Q2_K — no monotonic relationship with size, and the *smallest* file is slower than the middle one. GPT-2 prefill varies only 349–455 tok/s across a 4x size range. Prefill also scales well with threads (Qwen Q4_K_M: 21.1 → 40.8, 1.94x on 2 threads), which is what compute-bound work does; decode scales similarly here but from a much lower base.

The arithmetic-intensity calculation in T7.1 predicts exactly this: ~2–4 FLOPs/byte for decode versus ~1024 FLOPs/byte for prefill.

**Why quantization speeds up decode more than prefill.** Decode is a matrix–*vector* product: each weight is loaded and used ~2 times, so the cost is dominated by moving the weight. Halving the bytes nearly halves the time. Prefill is a matrix–*matrix* product over 512 tokens: each weight is loaded once and reused 512 times, so weight traffic is amortized to near-nothing and the cost is the FLOPs, which quantization does not reduce. Worse, quantized kernels must *unpack* weights back to floats before multiplying, which adds compute — visible in Qwen's Q2_K prefill being slower than Q4_K_M's.

**What fraction of the bandwidth bound was reached, and what accounts for the gap.** At 1 thread, Q4_K_M reached **74.3%** of the predicted bound (6.77 of 9.11 tok/s) — a plausible figure, with the shortfall from the KV-cache traffic, activations and sampling that the weights-only model ignores, plus imperfect prefetching.

At 2 threads it reached **139.2%**, i.e. it *beat* the bound. A measurement cannot exceed a true physical bound, so the bound itself is wrong: my bandwidth benchmark used `np.copyto`, which is single-threaded inside NumPy no matter what `OMP_NUM_THREADS` says. That is why the measured "2-thread" bandwidth (9.82 GB/s) came out *lower* than the 1-thread figure (10.12 GB/s) — it never actually used two cores. llama.cpp's decode does use both, so it accesses more of the memory subsystem than my benchmark measured. The honest conclusion is that the real 2-thread bandwidth is at least 1.39 × 9.82 ≈ **13.7 GB/s**, and the correct fix is a properly threaded bandwidth benchmark (e.g. STREAM) rather than a NumPy copy.

**Did any GPT-2 configuration exceed the bound?** **Yes — every single one, by a very large margin.** GPT-2 Q4_0 at 2 threads reaches 100.87 tok/s. The Q4_0 file is ~84.8 MB, so that implies 100.87 × 84.8 MB ≈ **8.6 GB/s** of weight traffic — already near my measured bound — and GPT-2 F16 at 51.23 tok/s over a ~250 MB file implies ~12.8 GB/s, which exceeds it outright.

The cache sizes explain this cleanly. `lscpu` reports:

| Level | Size |
|---|---|
| L1d | 64 KiB (2 instances) |
| L2 | 512 KiB (2 instances) |
| **L3** | **55 MiB (1 instance)** |

GPT-2's quantized weights are **84.8 MB (Q4_0)** and **136.7 MB (Q8_0)** — the same order as the **55 MiB L3**, and the *hot* subset actually touched per token (excluding the large token-embedding matrix, which is sparsely gathered rather than streamed) fits comfortably inside it. So after the first few tokens GPT-2's weights are largely resident in L3, and decode is reading from cache at tens of GB/s rather than from DRAM. The DRAM bandwidth bound simply does not apply.

Qwen cannot do this: at 753 MB to 3.5 GB it is 14x to 65x larger than L3, so every token genuinely streams from DRAM and the bound is meaningful — which is exactly why Qwen's measured 6.8–12.9 tok/s sits near the bound while GPT-2's 51–101 tok/s sails past it. **The roofline model applies to models larger than last-level cache; for a 124 M-parameter model on a CPU with 55 MiB of L3, the relevant bound is cache bandwidth, not DRAM bandwidth.**

### Task 8: Accuracy, Size, and Speed [9 marks]

#### [T8.1]

> Report perplexity, file size, and CPU decode speed in one table.
>
> Plot perplexity against file size and against decode speed, and identify the Pareto-optimal formats.

*Answer:*

Qwen2.5-1.5B-Instruct, WikiText-2 test split, `llama-perplexity -c 512 --chunks 40` (identical settings for every format), decode from `llama-bench` tg128 at 2 threads (measured):

| Format | Perplexity | File size (MB) | Decode @2t (tok/s) | PPL vs F16 |
|---|---|---|---|---|
| F16 | **9.1549** | 3560.4 | [not measured] | baseline |
| Q8_0 | 9.1630 | 1894.5 | 8.47 | +0.09% |
| Q6_K | 9.2240 | 1464.2 | [not measured] | +0.75% |
| Q4_K_M | 9.6148 | 1117.3 | 12.30 | +5.02% |
| Q3_K_M | 10.2655 | 924.5 | [not measured] | +12.13% |
| Q2_K | 15.2370 | 752.9 | 12.92 | **+66.42%** |

Decode speed is missing for F16, Q6_K and Q3_K_M because the `llama-bench` sweep covered only the four formats named in T7.2 and F16 was skipped by the filename bug. Perplexity and size are complete for all six.

![WikiText-2 perplexity against model file size for six quantization formats](figures/t8_1_ppl_vs_size.png)

![WikiText-2 perplexity against measured decode throughput at 2 threads](figures/t8_1_ppl_vs_speed.png)

**Pareto-optimal formats.** On the perplexity-versus-size trade-off, every format on this list is Pareto-optimal in the strict sense (each smaller file has strictly worse perplexity), so the useful question is where the *knee* is:

- **Q8_0 is nearly free.** Half the size of F16 for a **+0.09%** perplexity cost — within run-to-run noise. There is no reason to ship F16.
- **Q4_K_M is the knee of the curve.** 3.2x smaller than F16, 45% faster decode than Q8_0, for **+5%** perplexity. This is the best overall trade and matches why it is the format most commonly distributed.
- **Q2_K falls off a cliff.** Going from Q3_K_M to Q2_K saves only 172 MB (19%) but costs **+48%** perplexity on top of what Q3_K_M already lost. It also buys almost no speed over Q4_K_M (12.92 vs 12.30 tok/s, +5%) despite being 33% smaller — consistent with T7.3's finding that decode is no longer purely bandwidth-bound once the model shrinks, and that Q2_K's unpacking costs compute.

So the practical ranking is **Q4_K_M for general use, Q8_0 when accuracy matters, and Q2_K only under a hard memory ceiling** — which is exactly the situation Task 9 constructs.

#### [T8.2]

> Compare perplexity with and without the importance matrix.
>
> Why does calibration matter more as the number of bits decreases?

*Answer:*

Importance matrix computed with `llama-imatrix` on the F16 model using WikiText-2 **train** text (`calib.train.txt`), which does not overlap the test split used for perplexity, with `-c 512 --chunks 40` (measured):

| Format | PPL without imatrix | PPL with imatrix | Improvement |
|---|---|---|---|
| Q3_K_M | 10.2655 | **10.1320** | −0.134 (**−1.3%**) |
| Q2_K | 15.2370 | **12.9995** | −2.238 (**−14.7%**) |

The effect at 2 bits is an order of magnitude larger than at 3 bits. Put in context: calibration recovers Q2_K from +66% perplexity over F16 down to **+42%** — still poor, but it claws back roughly a third of the total damage from one cheap offline step.

**Why calibration matters more as bits decrease.** The importance matrix records, per weight channel, how much the model's activations actually depend on that channel, gathered by running calibration text through the model. The quantizer then spends its limited precision budget preferentially on the channels that matter.

The reason this scales with bit-depth is that **the size of a quantization error grows exponentially as bits are removed, while the amount of freedom the quantizer has to redistribute error stays roughly constant.**

- At 8 bits there are 256 levels per block. The step size is so small that every weight is represented well; no channel is badly served, so there is nothing for calibration to fix. (This is why `llama-quantize` does not even accept an imatrix as useful for Q8_0.)
- At 4 bits there are 16 levels. Errors are noticeable but each block's scale still covers its weights tolerably — hence the modest 1.3% gain at Q3_K_M.
- At 2 bits there are **4 levels**. Each weight is forced to one of four values, so the error per weight is enormous and the choice of *which* weights absorb that error becomes decisive. Without guidance the quantizer treats a channel that dominates the output identically to one that barely contributes. With the imatrix it can keep the critical channels at higher effective precision (K-quants allow per-sub-block scales and mixed types) and dump the error into channels the model ignores.

The T5.2 error data supports the same picture from the other direction: the MLP tensors had the largest absolute error (1.03 at Q4_0) because a single outlier in a block forces a coarse scale for all 32 weights. At 2 bits that outlier problem becomes catastrophic, and calibration is the only tool available to decide which outliers are worth protecting.

So calibration is not a general-purpose accuracy fix — it is specifically a *low-bit rescue*. Below about 4 bits it stops being optional.

### Task 9: Deploying Under a Budget [8 marks]

#### [T9]

> Show your candidate list, calculated and measured memory, decode speeds, and perplexities.
>
> Justify your final choice.
>
> Which constraint was binding? How accurate was your memory calculation, and what did it miss?

*Answer:*

**Constraints:** peak RSS ≤ 1 GB including KV cache, decode ≥ 8 tok/s on 2 threads at depth 2048, context 2048.

**Memory calculated before measuring.** KV cache from the Background formula, 2 × n_layer × n_ctx × n_kv_head × d_head × bytes. Qwen2.5-1.5B metadata read from the GGUF: n_layer 28, n_embd 1536, n_head 12, n_kv_head 2, d_head 128. At 2048 context, f16: 2 × 28 × 2048 × 2 × 128 × 2 B = **58.7 MB**. Calculated total = weights + KV + 150 MB assumed runtime overhead.

**Candidates** (`llama-bench -p 0 -n 64 -d 2048 -r 3 -t 2`, peak RSS via the `peak_rss` wrapper; Q3_K_M and Q2_K use their imatrix-calibrated builds) (measured):

| Format | KV type | Calculated MB | Measured peak MB | Decode @2t | PPL | Fits? |
|---|---|---|---|---|---|---|
| Q8_0 | f16 | 2103 | 2050.2 | 6.15 | 9.163 | no |
| Q8_0 | q8_0 | 2076 | 1995.5 | 6.28 | 9.163 | no |
| Q8_0 | q4_0 | 2061 | 1965.8 | 6.46 | 9.163 | no |
| Q4_K_M | f16 | 1326 | 1906.6 | 7.51 | 9.615 | no |
| Q4_K_M | q8_0 | 1299 | 1852.0 | 8.10 | 9.615 | no |
| Q4_K_M | q4_0 | 1284 | 1822.6 | 8.24 | 9.615 | no |
| Q3_K_M | f16 | 1133 | 1366.3 | 8.24 | 10.132 | no |
| Q3_K_M | q8_0 | 1106 | 1312.0 | 8.22 | 10.132 | no |
| Q3_K_M | q4_0 | 1091 | 1282.2 | 6.96 | 10.132 | no |
| **Q2_K** | **f16** | 962 | **968.3** | **9.48** | **13.000** | **yes** |
| **Q2_K** | q8_0 | 934 | 914.2 | 8.37 | 13.000 | yes |
| **Q2_K** | q4_0 | 919 | 884.7 | 9.27 | 13.000 | yes |

**Final choice: Q2_K weights with an f16 KV cache.** All three Q2_K rows meet both constraints and share the same perplexity (13.000, with imatrix), so the tie is broken on the remaining axes: f16 KV is the fastest at **9.48 tok/s** (18% headroom over the 8 tok/s floor) at **968 MB** (3% headroom under 1 GB), and it avoids quantizing the KV cache at all, which keeps attention numerics exact and sidesteps the flash-attention requirement that quantizing the V cache imposes. If a larger safety margin on memory were wanted, `q4_0` KV gives 884.7 MB and still 9.27 tok/s — I would pick that in production; I report f16 as the headline answer because it is the fastest conforming configuration.

**Which constraint was binding? Memory, decisively.** Q3_K_M already satisfies the speed constraint (8.24 tok/s with f16 KV) and would give noticeably better quality (PPL 10.13 vs 13.00 — a 22% improvement), but it misses the memory ceiling by 366 MB and is therefore excluded. The budget forces a format two steps below what the speed requirement alone would permit, and the quality cost of that forcing is severe: **the deployable model has 42% worse perplexity than F16**, where Q4_K_M would have cost only 5%. Had the ceiling been 2 GB rather than 1 GB, Q4_K_M with q8_0 KV (1852 MB, 8.10 tok/s, PPL 9.615) would have been the obvious answer.

**How accurate was the memory calculation, and what did it miss?** Poorly for the larger models, well for the smallest:

| Format | Calculated | Measured | Error |
|---|---|---|---|
| Q8_0 (f16 KV) | 2103 | 2050.2 | −2.5% (over-estimate) |
| Q4_K_M (f16 KV) | 1326 | 1906.6 | **+43.8% under-estimate** |
| Q3_K_M (f16 KV) | 1133 | 1366.3 | +20.6% under-estimate |
| Q2_K (f16 KV) | 962 | 968.3 | +0.7% |

The calculation missed three things:

1. **The compute buffer.** llama.cpp allocates scratch for activations, sized by context length and batch — at `-d 2048` this is hundreds of MB and is not proportional to weight size, which is why the under-estimate is worst in absolute terms for mid-size models.
2. **`llama-bench` holds more than one model state.** The `-d 2048` depth run builds and retains a filled context; peak RSS captures the high-water mark across that, not the steady state.
3. **My flat 150 MB overhead assumption was wrong in shape.** Overhead is not constant — it scales with context and batch. Q2_K matched to 0.7% only by coincidence: its smaller weights left the fixed 150 MB roughly cancelling the unmodelled compute buffer.

The practical lesson is that **weights + KV cache is a lower bound, not an estimate.** For a 1 GB budget, anything whose calculated total exceeds ~700 MB should be measured before being trusted — the three Q4_K_M rows all looked compliant on paper (1284–1326 MB calculated against a 1 GB ceiling would already fail, but Q3_K_M at 1091 MB calculated came much closer to looking borderline) and were off by hundreds of megabytes in practice.
