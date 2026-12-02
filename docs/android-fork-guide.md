# Android guide for this fork

This fork carries Android work on top of upstream llama.cpp: a faster CPU backend whose results are unchanged, and GPU paths for
phones, mainly Arm Mali through OpenCL and Vulkan. This page is for people who put it into an app. Build instructions that are the
same as upstream are in [android.md](android.md).

## 1. What you can rely on

**Same results as upstream on the CPU.** For the same model, prompt, thread count and build options the fork computes the same
bytes on the CPU as upstream. The faster CPU kernels do the operations of the code they replace in the same order and only regroup
the work. The one exception is the optional 8-bit cache, which has its own kernels (section 3); `GGML_CPU_EXACT=1` in the
environment gives upstream's bytes there too.
Checked on a Tensor G4 phone against an upstream build of the same commit:

- logits of 13 model files (Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ4_XS; Qwen3, Llama 3.2, Gemma 3, Granite 4, LFM2, SmolLM2) for prompts
  of 300 to 2100 tokens followed by single-token steps, with 2, 3, 4 and 8 threads, with the f16 cache, and with the q8_0 cache under
  `GGML_CPU_EXACT=1`: identical;
- randomized attention and matrix multiplication cases (all quantization types, repacked and plain weights, masks, sinks, NaN and
  infinity in the activations) for each CPU variant an app build can load (armv8.0, armv8.2 with and without fp16, armv8.6, armv9.0):
  identical;
- embeddings, several sequences per batch, coupled sequences: identical;
- Vulkan on a Mali-G715 with all layers on the GPU and `GGML_VK_DISABLE_MALI_PATHS=1`: identical to upstream's Vulkan backend.

Not covered: the SME variants (armv9.2) could not be run on that phone, builds with KleidiAI were not compared (the fork does not touch
the KleidiAI code), and other GPUs were not available.

**These defaults differ from upstream on purpose:**

| setting | upstream | this fork on Android | effect on results |
|---|---|---|---|
| default thread count of the tools (`common`) | physical cores | cores above the slowest class | none with the same `-t` |
| `op_offload` | on | off | with layers on the CPU, results are those of a build without a GPU |
| Vulkan paths on Arm Mali | fp16 cooperative matrix matmul | integer dot matmul, chosen at run time | last digits differ from upstream's Vulkan results on Mali (section 4.1) |
| GPUs the OpenCL backend accepts | Adreno and Intel | also Mali and other GPUs with 16-wide subgroups, reported as integrated GPUs | a build with OpenCL and without Vulkan runs all layers on a Mali GPU when the app sets nothing (section 4.5): results close to the CPU's, not the same; `GGML_OPENCL_DISABLE_GENERIC_GPUS=1` refuses these GPUs |
| OpenCL prompt matmul on Adreno and Intel | vendor kernels | the half precision matmul where it is faster (section 4.3) | last digits of prompt results can differ |
| size of a cache on a GPU | `n_ctx` at once | grows with use (section 4.6) | none |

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
With OpenCL the build has two OpenCL plugins, `libggml-opencl.so` with Qualcomm's kernels for Adreno and
`libggml-opencl-generic.so` for other GPUs; the loader loads the generic one on a phone whose GPU is not an Adreno, and
`libggml-opencl.so` on a phone with an Adreno. On a phone without OpenCL neither loads, and the app runs as without it.

An app that targets Android 12 (API level 31) or later can load the vendor's OpenCL library only if its manifest asks for it,
inside `<application>`:

```xml
<uses-native-library android:name="libOpenCL.so" android:required="false"/>
```

With `android:required="false"` the app still installs on phones that do not have the library. A phone whose vendor does not list
the library in `/vendor/etc/public.libraries.txt` does not let apps load it either; there, too, no OpenCL plugin loads.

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
  -ctv q8_0`), which halves that memory traffic. The 8-bit cache changes results (it is a quantization of the cache, as upstream).
  The fork has its own kernels for it. On prompts they multiply the stored 8-bit keys with the unrounded query, where upstream
  also rounds the query to 8 bits, so the results differ from upstream's and are closer to what the stored values give in exact
  arithmetic; single-token steps round the query as upstream does and differ from it in the last bits.
- **Fixed prompts.** Keep the state of a system prompt with `llama_state_seq_get_data` / `llama_state_seq_set_data` (or a session
  file) instead of evaluating it at every start.
- **Memory.** Weights that are copied into another buffer (repacked for the CPU kernels, or offloaded) are unmapped from the model
  file mapping, and a cleared cache takes memory only where it has been written. A context does not start the GPU backends it
  cannot use (no layer offloaded and `op_offload` off). Nothing to configure for these. One setting is the app's: the context
  reserves an output row for every token of a batch unless told otherwise, so an app that only samples the next token sets
  `n_outputs_max = 1` in `llama_context_params` (on a GPU the reserve is real memory from the start: about 190 MB for a
  vocabulary of 150 thousand tokens).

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

### 4.2 Hybrid: layers on the CPU, prompt batches on the GPU

This is `op_offload` (`--op-offload` on the command line, `llama_context_params.op_offload = true` in code, `--no-op-offload 0` in
`llama-bench`) with `n_gpu_layers = 0`. Upstream has `op_offload` on by default; on Android this fork has it off, because the GPU
computes with other precisions than the CPU kernels, so the results change, and because the GPU shares memory, bus and heat with
the CPU.

The idea: a long prompt is fastest on the GPU and single tokens are fastest on the CPU. With the model's layers on the CPU and a
GPU on unified memory that reads the CPU's buffers in place, one model and one context do both. There is one copy of the weights
and one cache; nothing is handed over.

**OpenCL on Arm Mali** (section 4.3). The app must name the OpenCL device in `llama_model_params.devices` (`-dev GPUOpenCL` on the
command line): only then does the model put its weights where the GPU reads them. With the automatic device choice they stay in CPU
memory, and the context runs on the CPU. The CPU's repacked Q4_0, Q8_0, Q4_K and Q6_K weights, the cache and the CPU's compute
buffer are allocated in memory that OpenCL owns and the CPU uses through a mapping. A batch of at least 128 tokens runs on the GPU as one chain of layers,
attention included; smaller batches and single tokens run on the CPU, as without a GPU. Flash attention stays on (the default).
The GPU reads the layouts of CPUs with the int8 matrix multiply extension (armv8.6: Cortex-X2 / A710 / A510 and later) and of
CPUs with the dot product extension only (armv8.2: Cortex-A55 / A76 / A78 / X1), which group the bytes of the rows differently.
A CPU with neither repacks only Q4_0 weights; models of other types then stay on the CPU (the 90% rule below).
The 8-bit cache (`type_k = type_v = GGML_TYPE_Q8_0`) works in this mode: the GPU writes and reads the 8-bit blocks in place.
The results of a prompt are those of the OpenCL backend (section 4.3), the results of the tokens generated after it are computed
by the CPU kernels from the cache the GPU wrote. `GGML_OPENCL_DISABLE_HOST_BUFFER=1` turns the shared memory off; the details are
in [backend/OPENCL.md](backend/OPENCL.md).

**Vulkan on Arm Mali.** The GPU imports the repacked Q4_0, Q4_K and Q6_K weights and the cache of the CPU layers and takes the
matmuls of batches of 32 tokens or more on weights with both dimensions of at least 1024, and with them the rest of the layers.
It reads the layouts of both CPU kinds above. Before the first such weight of a type is offloaded, a small matmul on a weight the
CPU repacked is checked against a reference computed on the CPU; a type that fails (logged) stays on the CPU.
`GGML_VK_DISABLE_HOST_IMPORT=1` turns the in-place reading off. Then nothing is offloaded on Arm GPUs unless
`GGML_OP_OFFLOAD_MIN_BATCH=<n>` is set, because copying the weights for every graph costs more than it saves there.

A context uses the GPU this way only if it can take at least 90% of the weight matmuls of the model's layers (by size). With
weights of other types, for example Q5_K, IQ4_XS, or the Q5_0 that a K-quant file holds for tensors whose rows are not a multiple
of 256 wide, every layer would go back and forth between the CPU and the GPU, which is slower than the CPU alone; the same holds
for models with recurrent layers (Mamba, the convolution layers of LFM2), whose operations stay on the CPU. The log then says
that `op_offload` is not used, and the context runs on the CPU.

What to expect: the work of long prompts moves from the CPU cores to the GPU, at the price of more memory in use than a CPU-only
context and of different results. On the test phone the OpenCL mode processes prompts much faster than the CPU and the
Vulkan mode a little faster than the CPU; generation is the CPU's in both. Measure with your model on your target phones before
enabling it.

### 4.3 OpenCL on Arm Mali

Upstream's OpenCL backend does not accept Mali. This fork accepts Mali and other GPUs that pass its hardware checks (OpenCL 2.0,
half precision, 16-wide subgroups, which on Mali means Mali-G57, G77 and later; the older Bifrost and Midgard GPUs are refused) and
runs them on its generic kernels. `GGML_OPENCL_DISABLE_GENERIC_GPUS=1` refuses them. It is another implementation than the CPU path (half precision weights and activations in the prompt
matmuls and in the attention of prompts), so its results are close to those of the CPU but not the same. On the test phone it is
the fastest way to process long prompts; with all layers on the GPU, generation is about as fast as on the CPU with a short
context and faster with a long one.

Flash attention runs on the GPU on Mali (prompts in query tiles on the half precision matmul kernel, single tokens with their own
kernel). `GGML_OPENCL_DISABLE_FLASH_ATTN=1` gives the graph without flash attention back.

On Adreno and Intel GPUs the vendor kernels stay, except that the half precision prompt matmul and the prompt soft_max with the
row in registers run there too. The matmul is timed against the vendor kernels for each weight type when the backend starts and
takes over only where it is faster and passes its check (on Adreno only for weights not kept in the Adreno layouts), so prompt
results can differ in the last digits; `GGML_OPENCL_DISABLE_F16_MATMUL=1` turns it off. None of this was run on such a device; it
was reviewed in the source.

### 4.4 Two contexts: prompt on the GPU, generation on the CPU

Where the hybrid of section 4.2 is not available (a GPU or driver that cannot share memory with the CPU), an app can still have a
GPU prompt and CPU generation by loading the model twice, once with `n_gpu_layers` set and once with `n_gpu_layers = 0`, and
handing the cache of a sequence from one context to the other:

```c
// 1. evaluate the prompt on ctx_gpu, in large batches
// 2. hand the sequence over
const size_t n = llama_state_seq_get_size(ctx_gpu, 0);
std::vector<uint8_t> state(n);
llama_state_seq_get_data(ctx_gpu, state.data(), n, 0);
llama_state_seq_set_data(ctx_cpu, state.data(), n, 0);
// 3. sample the first token from the logits of ctx_gpu, then evaluate token by token on ctx_cpu,
//    which continues at the next position of the sequence
```

The two contexts need the same cache types (`type_k`, `type_v`) and enough context for the sequence. They do not need the same
flash attention setting: a context without flash attention stores the value cache transposed, and the fork converts between the
two layouts while the state is loaded (upstream refuses such a state). The hand-over copies the used part of the cache once, so
its time grows with the prompt. The price is memory: the weights exist twice (on the GPU and for the CPU) and so does the cache.
Free the GPU context and model when no further long prompt is expected.

### 4.5 Which one

| goal | choice |
|---|---|
| results exactly as upstream, lowest memory | CPU (default) |
| fastest prompts with generation as fast as the CPU, one copy of the weights (Mali) | OpenCL hybrid: the OpenCL device in `devices`, `n_gpu_layers = 0`, `op_offload` |
| the same with less memory for long contexts and faster generation in them | the OpenCL hybrid with the 8-bit cache |
| CPU cores free during prompts and generation | OpenCL or Vulkan with `n_gpu_layers` |
| a GPU that cannot share memory with the CPU | two contexts (section 4.4) |

**What llama picks when the app sets nothing.** `n_gpu_layers` is all layers, and the device is the first GPU found. Devices that
report themselves as GPUs come first; integrated GPUs are used only when there is none, and then only those of the first backend
(Vulkan before OpenCL). Vulkan reports Mali as integrated, and so does the OpenCL backend for Mali and the other GPUs on its generic
kernels; it reports Adreno as a GPU. So on a Mali phone a build with Vulkan runs all layers on Vulkan and a build with OpenCL only
runs them on OpenCL, and on an Adreno phone a build with OpenCL runs them on OpenCL. `op_offload` is off. Generation with all layers
on a phone GPU can be slower than on the CPU, so an app should set `devices`, `n_gpu_layers` and `op_offload` itself. A policy by
the description of the GPU (`ggml_backend_dev_description`):

- Mali, with an OpenCL device: the OpenCL hybrid (`devices` = the OpenCL device, `n_gpu_layers = 0`, `op_offload = true`);
- Adreno: measure OpenCL with all layers on the GPU against the CPU on the target phones;
- any other GPU: the CPU (`devices` = a list with only the terminating `NULL`, `n_gpu_layers = 0`).

### 4.6 Memory of a context on the GPU

GPU drivers on phones take the memory of a buffer when it is created, not when it is first written. Three things follow from that
in this fork:

- A cache on the GPU, or in memory that a GPU shares with the CPU (section 4.2), starts with 256 cells and gets more when a batch
  does not fit (half as much again each time, up to `n_ctx`), so a large `n_ctx` costs nothing until it is used. Growing copies
  the cache once; `llama_memory_clear` gives the memory back. Applies on Android to the plain cache of one sequence or a unified
  cache; caches of other kinds have their full size from the start. While the cache is moved, the old and the new one are both
  held for a moment: the Mali driver returns released memory about half a second later. `LLAMA_KV_GROW=0` gives the cache its
  full size at once instead.
- OpenCL kernels are built when they are first used, not all at start.
- Set `n_outputs_max = 1` if the app reads the logits of one token per step (section 3).

## 5. Switches added by this fork

| switch | default | what it does | changes results |
|---|---|---|---|
| `op_offload` / `--op-offload` | off on Android (upstream: on) | section 4.2 | yes |
| `GGML_VK_DISABLE_MALI_PATHS=1` | unset | upstream's Vulkan paths on Mali instead of the fast ones (section 4.1) | yes, back to upstream's |
| `GGML_VK_DISABLE_HOST_IMPORT=1` | unset | no in-place reading of CPU buffers by Vulkan | only together with `op_offload` |
| `GGML_VK_PIPELINE_CACHE_DIR=<dir>` or `off` | per-user cache directory with the Arm driver | where compiled Vulkan pipelines are kept | no |
| `GGML_OPENCL_DISABLE_GENERIC_GPUS=1` | unset | refuse Mali and the other GPUs on the generic kernels in the OpenCL backend (section 4.3) | where that GPU was used |
| `GGML_OPENCL_DISABLE_HOST_BUFFER=1` | unset | no memory shared between OpenCL and the CPU (section 4.2); CPU memory as without OpenCL | only together with `op_offload` |
| `GGML_OPENCL_DISABLE_FLASH_ATTN=1` | unset | no flash attention in the OpenCL backend on Mali (section 4.3) | yes, in the last digits |
| `GGML_OPENCL_EAGER_KERNELS=1` | unset | build every OpenCL kernel at start instead of when it is first used (slower start, more memory) | no |
| `LLAMA_KV_GROW=0` / `1` | unset | section 4.6: `0` gives a cache on a GPU its full size at once, `1` lets a cache in CPU memory grow too | no |
| `GGML_CPU_EXACT=1` | unset | upstream's code also for the 8-bit cache | yes, back to upstream's with the 8-bit cache |
| `GGML_CPU_FAST=1` | unset | attention kernels for the f16 and f32 cache that sum in another order and take exp from a polynomial | yes, in the last bits |
| `-t`, `n_threads` | section 3 | | no |
