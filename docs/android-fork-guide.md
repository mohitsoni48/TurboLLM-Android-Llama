# Android guide for this fork

This fork carries Android work on top of upstream llama.cpp: a faster CPU backend whose results are unchanged, and GPU paths for
phones that are switched on explicitly. This page is for people who put it into an app. Build instructions that are the same as
upstream are in [android.md](android.md).

## 1. What you can rely on

**Same results as upstream by default.** For the same model, prompt, thread count and build options the fork computes the same bytes
as upstream. The faster CPU kernels do the operations of the code they replace in the same order and only regroup the work.
Checked on a Tensor G4 phone against an upstream build of the same commit:

- logits of 13 model files (Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ4_XS; Qwen3, Llama 3.2, Gemma 3, Granite 4, LFM2, SmolLM2) for prompts
  of 300 to 2100 tokens followed by single-token steps, with 2, 3, 4 and 8 threads, with the f16 and the q8_0 cache: identical;
- randomized attention and matrix multiplication cases (all quantization types, repacked and plain weights, masks, sinks, NaN and
  infinity in the activations) for each CPU variant an app build can load (armv8.0, armv8.2 with and without fp16, armv8.6, armv9.0):
  identical;
- embeddings, several sequences per batch, coupled sequences: identical;
- Vulkan on a Mali-G715 with all layers on the GPU and `GGML_VK_DISABLE_MALI_PATHS=1`: identical to upstream's Vulkan backend.

Not covered: the SME variants (armv9.2) could not be run on that phone, builds with KleidiAI were not compared (the fork does not touch
the KleidiAI code), and other GPUs were not available.

**Three defaults differ from upstream on purpose.** The first two are settings, not arithmetic:

| setting | upstream | this fork on Android | effect on results |
|---|---|---|---|
| default thread count of the tools (`common`) | physical cores | cores above the slowest class | none with the same `-t` |
| `op_offload` | on | off | with layers on the CPU, results are those of a build without a GPU |
| Vulkan paths on Arm Mali | fp16 cooperative matrix matmul | integer dot matmul, chosen at run time | last digits differ from upstream's Vulkan results on Mali (section 4.1) |

On the CPU nothing that changes results is on by default.

## 2. Building for an app

The example app (`examples/llama.android`) builds the library with

```
-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_LLAMAFILE=OFF -DBUILD_SHARED_LIBS=ON
```

and, for arm64, `GGML_OPENMP=ON` and `GGML_CPU_KLEIDIAI=ON`. With these options the CPU backend is built once per instruction set
(`libggml-cpu-android_armv8.0_1.so` to `..._armv9.2_2.so`) and the best one the phone supports is loaded at run time. All of the
variants contain the work of this fork; the i8mm variants (armv8.6 and later) have the fastest K-quant kernels, the dotprod ones
(armv8.2) have their own.

For the GPU add `-DGGML_VULKAN=ON` and/or `-DGGML_OPENCL=ON`. Nothing else is needed: the GPU paths below are chosen at run time.

Environment variables named on this page must be set before the backends are loaded, e.g. with `setenv` in the native code before
`llama_backend_init()`.

## 3. Running on the CPU

- **Threads.** `llama_context_default_params()` still says 4 threads. Use one thread per core that is not a small core: on a 1+3+4
  phone that is 4, and 8 threads are slower there because the small cores hold the others back at every synchronization point.
  `common_cpu_get_num_math()` (library `llama-common`) returns that number from `/sys/devices/system/cpu/cpu*/cpu_capacity`; the
  command line tools use it as their default. Set `n_threads` and `n_threads_batch` to the same value.
- **Prompts.** Batches of 64 tokens or more per sequence use the fast prompt path of the attention, so evaluate a prompt in large
  batches (the default `n_batch` of 2048 with `n_ubatch` 512 is fine), not token by token.
- **Long contexts.** Every generated token reads the whole cache of every layer, so generation slows down as the context fills, on
  any backend. What helps: a context no larger than needed, and the 8-bit cache (`type_k = type_v = GGML_TYPE_Q8_0`, `-ctk q8_0
  -ctv q8_0`), which halves that memory traffic. The 8-bit cache changes results (it is a quantization of the cache, as upstream)
  and currently runs upstream's code at upstream's speed.
- **Fixed prompts.** Keep the state of a system prompt with `llama_state_seq_get_data` / `llama_state_seq_set_data` (or a session
  file) instead of evaluating it at every start.
- **Memory.** Weights that are copied into another buffer (repacked for the CPU kernels, or offloaded) are unmapped from the model
  file mapping, and a cleared cache takes memory only where it has been written. Nothing to configure.

## 4. Using the GPU

### 4.1 All layers on the GPU (Vulkan)

`n_gpu_layers` as upstream. An Arm Mali GPU is recognized at run time and gets the paths that are fast on it; nothing has to be set.

| path | on other devices (upstream's default) | on Mali |
|---|---|---|
| matmul on quantized weights, prompts | fp16 cooperative matrix shader | integer dot product: activations quantized to 8 bits per 32 values, as the CPU kernels do |
| Q4_K matmul, single token | MMVQ (8-bit activations) | dequantized weights, activations not quantized |
| attention, prompts | upstream tile sizes | smaller tiles: sums grouped differently, last bits change |

Mali reports cooperative matrix support without having the hardware for it, which makes upstream's default path very slow there.
The results of the Mali paths differ in the last digits from those of upstream's Vulkan backend on the same phone;
`GGML_VK_DISABLE_MALI_PATHS=1` selects upstream's paths, with results identical to upstream's.

With the Arm proprietary driver, which keeps no shader cache on disk, compiled pipelines are cached in `$XDG_CACHE_HOME/llama.cpp/vk-cache`
or `$HOME/.cache/llama.cpp/vk-cache`. An app should set `GGML_VK_PIPELINE_CACHE_DIR` to a directory inside its own cache directory;
`GGML_VK_PIPELINE_CACHE_DIR=off` disables the cache. The cache does not change results.

### 4.2 Hybrid: layers on the CPU, large prompt matmuls on the GPU

This is `op_offload` (`--op-offload` on the command line, `llama_context_params.op_offload = true` in code, `--no-op-offload 0` in
`llama-bench`). Upstream has it on by default; on Android this fork has it off, because the offloaded matrix products quantize the
activations differently from the CPU kernels, so the results change, and because the GPU shares memory, bus and heat with the CPU.

What it does when it is on, with layers on the CPU (`n_gpu_layers = 0`) and a Vulkan device on unified memory that can import host
memory (Arm Mali): the GPU reads the repacked Q4_0, Q4_K and Q6_K weights and the cache of the CPU layers in place, without copying
them for every graph, and takes the matmuls of prompt batches of 32 tokens or more on weights with both dimensions of at least 1024.
Generation stays on the CPU.

What to expect: the work of long prompts moves from the CPU cores to the GPU, at the price of more memory in use and of different
results. It is not necessarily faster than the CPU alone. Measure with your model on your target phones before enabling it.

`GGML_VK_DISABLE_HOST_IMPORT=1` turns the in-place reading off. Then nothing is offloaded on Arm GPUs unless
`GGML_OP_OFFLOAD_MIN_BATCH=<n>` is set, because copying the weights for every graph costs more than it saves there.

### 4.3 OpenCL on Arm Mali

Upstream's OpenCL backend does not accept Mali. With `GGML_OPENCL_MALI=1` this fork does; without it the GPU is refused and the log
says how to enable it. It is another implementation than the CPU path (8-bit activations in the matrix products, fp16 in parts of the
attention), so its results are close to those of the CPU but not the same. On the test phone it is the fastest way to process long
prompts and slower than the CPU for generation. The paths used on Adreno and Intel GPUs are not meant to change; that was reviewed
in the source but not run on such a device.

### 4.4 Which one

| goal | choice |
|---|---|
| results exactly as upstream, lowest memory | CPU (default) |
| long prompts faster on Mali, results may differ slightly | Vulkan with `n_gpu_layers`, or OpenCL with `GGML_OPENCL_MALI=1` |
| prompt work on the GPU while generation stays on the CPU | CPU with `--op-offload` (Vulkan) |
| everything on the GPU | Vulkan with `n_gpu_layers` |

## 5. Switches added by this fork

| switch | default | what it does | changes results |
|---|---|---|---|
| `op_offload` / `--op-offload` | off on Android (upstream: on) | section 4.2 | yes |
| `GGML_VK_DISABLE_MALI_PATHS=1` | unset | upstream's Vulkan paths on Mali instead of the fast ones (section 4.1) | yes, back to upstream's |
| `GGML_VK_DISABLE_HOST_IMPORT=1` | unset | no in-place reading of CPU buffers by Vulkan | only together with `op_offload` |
| `GGML_VK_PIPELINE_CACHE_DIR=<dir>` or `off` | per-user cache directory with the Arm driver | where compiled Vulkan pipelines are kept | no |
| `GGML_OPENCL_MALI=1` | unset | accept an Arm Mali GPU in the OpenCL backend | it is another backend |
| `-t`, `n_threads` | section 3 | | no |
