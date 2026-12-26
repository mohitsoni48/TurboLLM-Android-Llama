# Android guide for this fork

This fork carries Android work on top of upstream llama.cpp: a faster CPU backend whose results are unchanged, and GPU paths for
phones, mainly Arm Mali through OpenCL and Vulkan. This page is for people who put it into an app. Build instructions that are the
same as upstream are in [android.md](android.md).

On Windows, macOS and desktop Linux the fork's memory and scheduling changes are off: the model loader reads and keeps the file as
upstream, the CPU backend runs every op on all threads, and the default thread count and the flash attention setting of the cache
are upstream's. The faster CPU kernels (same results) and the GPU paths for Arm GPUs apply on every platform.

## 1. What you can rely on

**Same results as upstream on the CPU.** For the same model, prompt, thread count and build options the fork computes the same
bytes on the CPU as upstream. The faster CPU kernels do the operations of the code they replace in the same order and only regroup
the work. The one exception is the optional 8-bit cache, which has its own kernels (section 3); `GGML_CPU_EXACT=1` in the
environment gives upstream's bytes there too.
Checked on a Tensor G4 phone against an upstream build of the same commit:

- logits of 13 model files (Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ4_XS; Qwen3, Llama 3.2, Gemma 3, Granite 4, LFM2, SmolLM2) for prompts
  of 300 to 2100 tokens followed by single-token steps, with 2, 3, 4 and 8 threads, with the f16 cache, and with the q8_0 cache under
  `GGML_CPU_EXACT=1`: identical;
- logits of low-bit and MoE files (Q2_K, Q3_K_M, IQ2_M, IQ3_XXS; Granite MoE Q4_K_M without repacking; LFM2.5-8B-A1B IQ3_XXS) for
  shorter prompts followed by single-token steps: identical;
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
| Vulkan paths on Arm Mali | fp16 cooperative matrix matmul | integer dot matmul, chosen at run time | last digits differ from upstream's Vulkan results on Mali (section 4.1) |
| GPUs the OpenCL backend accepts | Adreno and Intel | also Mali and other GPUs with 16-wide subgroups, reported as integrated GPUs | a build with the OpenCL plugins (section 2) runs all layers on a Mali GPU when the app sets nothing (section 4.5): results close to the CPU's, not the same; `GGML_OPENCL_DISABLE_GENERIC_GPUS=1` refuses these GPUs |
| GPU used when the app names none | the integrated GPUs of the first backend that has one (Vulkan before OpenCL) | an integrated GPU that OpenCL offers is taken from OpenCL, by the model and by an image projector (section 4.5) | on Mali with both backends built: OpenCL's results instead of Vulkan's; the hybrid (`n_gpu_layers = 0` with `op_offload`) needs the device named, or the context runs on the CPU (section 4.2) |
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
(armv8.2) have their own. In Android builds the SVE variants (armv9) run the NEON code of a few kernels instead of their SVE code
(the q6_K single-token matmul, the q3_K and q4_K dot products), as it is faster on the Cortex cores of Android phones; the results
are the same.

For the GPU add `-DGGML_VULKAN=ON` and/or `-DGGML_OPENCL=ON`: both are off by default, in upstream and in the example app. Nothing
else needs a build option: the GPU paths below, the backend that runs the phone's GPU (section 4.5) and the CPU variant are chosen
at run time. `GGML_CPU_ALL_VARIANTS=ON` builds the CPU variants and needs `GGML_BACKEND_DL=ON`, which also builds the OpenCL
variants; without them the build has one CPU variant, and its OpenCL backend, with the Adreno kernels
(`GGML_OPENCL_USE_ADRENO_KERNELS`, on by default), refuses every GPU but Adreno. `GGML_NATIVE=OFF` is needed too: with it on, the
code is built for the CPU of the build machine.

With plugins and OpenCL the build has two OpenCL plugins, `libggml-opencl.so` with Qualcomm's kernels for Adreno and
`libggml-opencl-generic.so` for other GPUs; the loader loads the generic one on a phone whose GPU is not an Adreno, and
`libggml-opencl.so` on a phone with an Adreno. On a phone without OpenCL neither loads, and the app runs as without it. Vulkan is a
plugin of its own (`libggml-vulkan.so`): it loads on any phone with a Vulkan driver, whether or not OpenCL is there, and needs no
entry in the manifest (`libvulkan.so` is one of the NDK's public libraries). Leave the other OpenCL options at their defaults: the
kernels are embedded in the library, and the download of Qualcomm's binary kernels is for Windows on Arm only.

The build machine needs, for OpenCL, the Khronos OpenCL headers and a `libOpenCL.so` to link against, which the NDK does not have
([backend/OPENCL.md](backend/OPENCL.md) shows how to add both to the NDK), and for Vulkan `glslc`, the Vulkan headers with the C++
header `vulkan/vulkan.hpp`, and the SPIRV-Headers CMake package.

An app that targets Android 12 (API level 31) or later can load the vendor's OpenCL library only if its manifest asks for it,
inside `<application>`:

```xml
<uses-native-library android:name="libOpenCL.so" android:required="false"/>
```

With `android:required="false"` the app still installs on phones that do not have the library. A phone whose vendor does not list
the library in `/vendor/etc/public.libraries.txt` does not let apps load it either; there, too, no OpenCL plugin loads.

A build with plugins has the app load them from its native library directory (`ApplicationInfo.nativeLibraryDir`, with
`android:extractNativeLibs="true"` in the manifest so that the libraries are files there) with `ggml_backend_load_all_from_path()`
before it calls `llama_backend_init()` or loads a model, as the example app does
(`examples/llama.android/lib/src/main/cpp/ai_chat.cpp`). Environment variables named on this page must be set before the backends
are loaded, e.g. with `setenv` in the native code before that call.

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
  `n_outputs_max = 1` in `llama_context_params` (the reserve is n_vocab x n_ubatch floats, on a GPU real memory from the start:
  about 300 MB for a vocabulary of 150 thousand tokens at the default `n_ubatch` of 512). A context keeps at least one row per
  sequence, so with `n_seq_max` above 1 a smaller value is raised to `n_seq_max`.
- **MoE models larger than the memory.** Repacked weights are copies in the process's own memory, so a MoE model whose weights
  do not fit next to the rest of the phone's memory use cannot load with the default settings. With `--no-repack`
  (`use_extra_bufts = false` in `llama_model_params`) the weights stay in the model file mapping: the kernel keeps the experts in
  use in the page cache and reads the others from storage when a token selects them. On Android and Linux the fork then reads
  the selected experts of each MoE layer ahead while pages are missing (only the missing pages, an I/O hint; Linux reports
  which pages are in memory only for files the app owns or can write, so keep the model in the app's storage), and prompts
  multiply the experts four tokens at a time where the weights are q2_K, q3_K, q4_0, q4_K, q5_0, q5_1, q5_K, q6_K, iq2_xxs,
  iq2_xs, iq2_s, iq3_xxs, iq3_s or iq4_xs. Results are those of `--no-repack` without these changes; speed depends on the
  storage. Experts of the types the CPU does not repack (q2_K, q3_K, q5_0, q5_1, the iq2 and iq3 types, iq4_xs) stay in the
  mapping with the default settings as well, with the same read-ahead and four-token products, so a MoE model in these types
  that is larger than the free memory runs with little process memory, the rest being page cache.

## 4. Using the GPU

Which mode to use depends on the model and the context length; measure on the phones you target. On the test phone (Mali-G715,
OpenCL): with all layers on the GPU (section 4.3) generation was fastest for models from about 1B parameters, for low-bit files
and for long contexts, and prompts were fastest in every model; for the smallest models (a few hundred million parameters) at a
short context, the CPU alone or the hybrid of section 4.2, which generates on the CPU, generated faster. The hybrid keeps the
CPU's results for generation and uses the least GPU memory. MoE models generated faster on the CPU (section 4.3).

### 4.1 All layers on the GPU (Vulkan)

`n_gpu_layers` as upstream; with OpenCL in the build too, an integrated GPU that OpenCL offers runs on OpenCL unless the app names
the Vulkan device (`-dev Vulkan0`, section 4.5). An Arm Mali GPU is recognized at run time and gets the paths that are fast on it;
nothing has to be set.

| path | on other devices (upstream's default) | on Mali |
|---|---|---|
| matmul on quantized weights, prompts | fp16 cooperative matrix shader | integer dot product: activations quantized to 8 bits per 32 values, as the CPU kernels do |
| attention, prompts | upstream tile sizes | smaller tiles: sums grouped differently, last bits change |

Mali reports cooperative matrix support without having the hardware for it, which makes upstream's default path very slow there.
The results of the Mali paths differ in the last digits from those of upstream's Vulkan backend on the same phone;
`GGML_VK_DISABLE_MALI_PATHS=1` selects upstream's paths, with results identical to upstream's.

With the Arm proprietary driver, which keeps no shader cache on disk, compiled pipelines are cached in `$XDG_CACHE_HOME/llama.cpp/vk-cache`
or `$HOME/.cache/llama.cpp/vk-cache`. An app should set `GGML_VK_PIPELINE_CACHE_DIR` to a directory inside its own cache directory;
`GGML_VK_PIPELINE_CACHE_DIR=off` disables the cache. The cache does not change results.

### 4.2 Hybrid: layers on the CPU, prompt batches on the GPU

This is `op_offload` (`--op-offload` on the command line, `llama_context_params.op_offload = true` in code, `--no-op-offload 0` in
`llama-bench`) with `n_gpu_layers = 0`. `op_offload` is on by default, as upstream. The GPU computes with other precisions than the
CPU kernels, so the results change, and it shares memory, bus and heat with the CPU: an app whose CPU mode should give the CPU's
results without a GPU names no device for it (below), or sets `op_offload = false`.

The idea: a long prompt is fastest on the GPU and single tokens are fastest on the CPU. With the model's layers on the CPU and a
GPU on unified memory that reads the CPU's buffers in place, one model and one context do both. There is one copy of the weights
and one cache; nothing is handed over.

**OpenCL on Arm Mali** (section 4.3). The app must name the OpenCL device in `llama_model_params.devices` (`-dev GPUOpenCL` on the
command line; `llama_default_gpu_device()` returns it, section 4.5): only then does the model put its weights where the GPU reads
them. With the automatic device choice they stay in CPU memory, and the context runs on the CPU. The CPU's repacked Q4_0, Q8_0,
Q4_K, Q5_K, Q6_K and IQ4_NL weights, the weights it does
not repack that the GPU reads (Q2_K, Q3_K, Q4_1, Q5_0, Q5_1, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, float weights), the cache and the CPU's
compute buffer are allocated in memory that OpenCL owns and the CPU uses through a mapping. A batch of at least 128 tokens runs on the GPU as one chain of layers,
attention included, and in MoE models with the router and the expert matmuls once the batch holds about 32 tokens per expert
(experts in Q4_0, Q8_0, Q4_K, Q6_K and the Q4_1 that a Q4_0 file holds for some of them); smaller batches and single tokens run on
the CPU, as without a GPU. Flash attention stays on (the default).
The GPU reads the layouts of CPUs with the int8 matrix multiply extension (armv8.6: Cortex-X2 / A710 / A510 and later) and of
CPUs with the dot product extension only (armv8.2: Cortex-A55 / A76 / A78 / X1), which group the bytes of the rows differently.
A CPU with neither repacks only Q4_0 weights; models whose weights are mostly Q8_0, Q4_K, Q5_K or Q6_K then stay on the CPU (the
90% rule below).
The 8-bit and 4-bit caches (`GGML_TYPE_Q8_0`, `GGML_TYPE_Q4_0`) work in this mode: the GPU writes and reads their blocks in place.
The results of a prompt are those of the OpenCL backend (section 4.3), the results of the tokens generated after it are computed
by the CPU kernels from the cache the GPU wrote. `GGML_OPENCL_DISABLE_HOST_BUFFER=1` turns the shared memory off; the details are
in [backend/OPENCL.md](backend/OPENCL.md).

**Vulkan on Arm Mali.** The GPU imports the repacked Q4_0, Q4_K and Q6_K weights and the cache of the CPU layers and takes the
matmuls of batches of 32 tokens or more on weights with both dimensions of at least 1024, and with them the rest of the layers.
It reads the layouts of both CPU kinds above. Before the first such weight of a type is offloaded, a small matmul on a weight the
CPU repacked is checked against a reference computed on the CPU; a type that fails (logged) stays on the CPU.
`GGML_VK_DISABLE_HOST_IMPORT=1` turns the in-place reading off. Then nothing is offloaded on Arm GPUs unless
`GGML_OP_OFFLOAD_MIN_BATCH=<n>` is set, because copying the weights for every graph costs more than it saves there.

Which of the two a context uses: the device the app names in `llama_model_params.devices`. With none named and both backends
built, the default device on Mali is OpenCL's (section 4.5), which takes prompt batches only when named: the context then does not
start it and runs on the CPU (logged). The Vulkan hybrid needs `-dev Vulkan0` (the Vulkan device in `devices`) there.

A context uses the GPU this way only if it can take at least 90% of the weight matmuls of the model's layers (by size). With
weights of other types, for example the IQ1 types, or float weight matrices larger than 8 MB, every layer would go back and
forth between the CPU and the GPU, which is slower than the CPU alone; the same holds for models with recurrent layers (Mamba,
Granite 4.0-H, LFM2-MoE, Qwen3.5-MoE and others), whose operations stay on the CPU. The log then says that `op_offload` is not
used, and the context runs on the CPU. LFM2, LFM3 and Qwen3.5 are the exceptions: with `n_ubatch` of at least 192 (LFM3: 128; the
default is 512), their recurrent state is allocated in the shared memory like the cache, and the layers of a batch of 192
tokens or more (LFM3: 128) run on the GPU, recurrent operations included (the small copies that keep each sequence's recurrent
state stay on the CPU); smaller batches and single tokens run on the CPU, as without a GPU. On the test phone, with OpenCL, the
GPU was slower for LFM2 and Qwen3.5 at 128 tokens and faster from 192, and faster for LFM3-1.7B from 128; the Vulkan hybrid
also takes them but was slower than the CPU alone for LFM2-350M. The expert matmuls of MoE layers do not count: experts of
types the GPU does not take run on the CPU inside each offloaded layer, which on the test phone was about as fast as the CPU
alone.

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
context and faster with a long one. MoE models are the exception in generation: each token runs many small expert matmuls, and
on the test phone (a 1B model with 32 experts) the CPU generated faster than the GPU at every tested context length. Their prompts
run the expert matmuls of a batch sorted by expert: with a few tokens per expert on kernels that unpack the weights of an expert
once for 2 to 4 of its tokens (q4_0; 2 or 3 for q4_K and q6_K), from about 32 tokens per expert (40 on q4_0; with 8 of 32 experts per
token, 128 and 160 tokens) on the half precision matmul kernel. The CPU was faster up to 128 tokens, the two were even at about
192, and the GPU was faster from 256 tokens on, by a margin that grew with the batch. The hybrid of section 4.2 combines the two:
the CPU generates and the GPU takes these prompt batches, which on the test phone was faster than the CPU alone at 512 tokens and
more, by a margin that grew with the prompt length.

Flash attention runs on the GPU on Mali (prompts in query tiles on the half precision matmul kernel, single tokens with their own
kernel), on f16, 8-bit and 4-bit caches (`type_k` and `type_v` each `GGML_TYPE_F16`, `GGML_TYPE_Q8_0` or `GGML_TYPE_Q4_0`),
which it reads in place. With other quantized cache types the attention of every layer runs on the CPU, which makes generation
much slower. The 4-bit cache changes results more than the 8-bit one: on the test phone, its results on the GPU were about as far
from those of the f16 cache as the results of the CPU's own 4-bit cache. It saves memory, not time.
`GGML_OPENCL_DISABLE_FLASH_ATTN=1` gives the graph without flash attention back.

The OpenCL backend's work runs at low priority on GPUs that take priority hints (`cl_khr_priority_hints`, which Mali has), so
the drawing of the app and of the system goes first and the phone stays responsive while a model runs; when nothing else uses
the GPU, it runs as fast. On the test phone a load that draws at 60 Hz missed frames next to generation at the driver's default
priority and none at low priority, with generation as fast. While the app draws a lot itself, generation can be slower.
`GGML_OPENCL_QUEUE_PRIORITY=default` leaves the priority to the driver.

The thread that runs a graph on the OpenCL backend stays on the fast cores of the CPU after the graph (upstream pins it there
only while it enqueues the graph). Between graphs that thread samples the next token and enqueues the next graph, and Android
moves a thread that mostly waits for the GPU to the slow cores, where this work takes longer: on the test phone single-token
generation through `llama-server` was then slower than through `llama-completion`. An affinity that the app sets for the
thread stays in force: the backend only narrows it to the fast cores within it. `GGML_OPENCL_PIN_DRIVER_CORES=0` turns the
pinning off. Results do not change.

Prompts run faster with `n_ubatch = 1024` than with the default 512, also when the OpenCL device takes the prompt batches of
the hybrid of section 4.2 (`n_batch` at least as large, and prompts passed to `llama_decode` in pieces of that size): the
weight matmuls run as fewer, wider launches, which fill the GPU better, and the weights are expanded to half precision once
per ubatch. The compute buffers grow in proportion to `n_ubatch`. The results are the same, except that a piece smaller than
where the half precision matmul starts (next paragraph) runs on other matmul kernels: where the split into ubatches leaves such
a remainder with one size and not with the other, the results differ in the last digits. On the CPU the size makes no
difference to speed or results.

Batches of a few tokens (a short message in a chat, the end of a prompt split into ubatches, the draft tokens that speculative
decoding checks) on q4_0, q4_K and q6_K weights, the types of most Q4_0 and Q4_K_M models, of layers on the GPU (the hybrid of
section 4.2 leaves batches this small on the CPU) run on kernels that take 2 to 4 tokens at a time (q4_K and q6_K: 2 or 3) and
unpack each weight once for them: up to 39 tokens on q4_0, 31 on q4_K and 29 on q6_K. Weights of the other types run each token
through the single-token kernels up to 19 tokens. Larger batches expand the weights to half precision as for long prompts. Where
the GPU accelerates signed 8-bit dot products (Mali-G715 does), batches of 2 to 39 tokens on q4_0, q4_K, q5_K, q6_K and q8_0
weights run on kernels that round the tokens to 8 bits, in blocks of 32 values (the CPU rounds them too, per 256 values for the
k-quants), and multiply the weights as integers. On the test phone a batch of 4 tokens then cost little more than one, and
larger batches far less than without them, so speculative decoding (a drafter proposes a few tokens, the model checks them in
one batch) speeds up generation with the model on the GPU, which it did not before. The rounding moves the results about as far
from the CPU's as the other GPU kernels are; `GGML_OPENCL_DISABLE_INT8_BATCH=1` keeps the kernels without it. Per token such
batches still cost more than long prompts: on the test phone the CPU processed the small batches of Qwen3-0.6B, and those of 16
tokens and more of Llama-3.2-1B, faster than the GPU. On Adreno and Intel GPUs the half precision matmul starts at 32 tokens,
and the smaller batches run on the backend's other kernels (on Adreno, its GEMMs for weights in the Adreno layouts).

The drafter of speculative decoding scores the whole vocabulary for each token it proposes. With a large vocabulary this
output head is most of a draft step: the MTP head of Qwen3.5-2B reads the 248K rows of the output matrix, a third of the
model, for every proposed token. `--spec-draft-vocab N` (`llama_set_draft_vocab()` on the draft context) makes the draft
score the first N tokens only; BPE vocabularies put the frequent tokens first. The model still checks the proposed tokens
against the whole vocabulary, so what it generates does not change (at temperature 0 the same text), only how many
proposals are accepted. `common_speculative` gives
the draft the whole vocabulary again while more than a fifth of the last 128 tokens of the text lie past the first N, as with
text in another script, and the first N again below 15%: rare tokens are seldom drafted right anyway, so a few of them cost
less than the whole head. On the test phone N = 32768 sped up Qwen3.5-2B with its MTP head on English text and code, on the
GPU and on the CPU, with the same text; Chinese text and Nanbeige4.3-3B, whose frequent tokens are not first, kept the whole
vocabulary. Three proposed tokens were faster than four on the GPU: a check of five tokens cost a third more than a check of
four. In the server a check of four tokens of Qwen3.5-2B took about 1.3 times one token (`llama-bench` about 1.2
times: the server also keeps the recurrent state of each token, for a rejected proposal, and samples four rows), and it was
about 70% of an MTP step; the three proposals took most of the rest.

On Adreno and Intel GPUs the vendor kernels stay, except that the half precision prompt matmul and the prompt soft_max with the
row in registers run there too. The matmul is timed against the vendor kernels for each weight type when the backend starts and
takes over only where it is faster and passes its check (on Adreno only for weights not kept in the Adreno layouts), so prompt
results can differ in the last digits; `GGML_OPENCL_DISABLE_F16_MATMUL=1` turns it off. None of this was run on such a device; it
was reviewed in the source.

The OpenCL backend keeps its compiled programs and the outcome of its start-up checks (`docs/backend/OPENCL.md`) in the directory
named by `GGML_OPENCL_KERNEL_CACHE_DIR`, by default `llama.cpp/cl-cache` under the temp directory (`TMPDIR`). Where an app process
has no `TMPDIR` it can write, the cache is off: every start then compiles each kernel it uses from source and runs the checks
again, which makes the start much slower and leaves the compiler's memory in the process. An app should set
`GGML_OPENCL_KERNEL_CACHE_DIR` to a directory inside its own cache directory before it loads the backends. The cache does not
change results.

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

The mode is the app's choice; llama picks the device.

| goal | choice |
|---|---|
| results exactly as upstream, lowest memory | CPU |
| fastest prompts with generation as fast as the CPU, one copy of the weights (Mali) | OpenCL hybrid: the OpenCL device in `devices`, `n_gpu_layers = 0`, `op_offload` |
| the same with less memory for long contexts and faster generation in them | the OpenCL hybrid with the 8-bit cache |
| fastest generation for models from about 1B parameters, least energy per token, CPU cores free (Mali) | all layers on the GPU (`n_gpu_layers`) |
| a GPU that cannot share memory with the CPU | two contexts (section 4.4) |

**The device.** When the app names none (`llama_model_params.devices` is `NULL`), llama takes the first GPU it finds: devices that
report themselves as GPUs come first, integrated GPUs are used only when there is none. The OpenCL backend reports Adreno and Intel
as GPUs, and Mali and the other GPUs on its generic kernels as integrated GPUs; Vulkan reports phone GPUs as integrated. Where both
backends offer an integrated GPU, this fork takes it from OpenCL (upstream takes it from the first backend, Vulkan): on the test
phone OpenCL ran prompts faster than Vulkan and with less memory, with all layers on the GPU (where it also generated faster) and in
the hybrid. So with both backends built (OpenCL as plugins, section 2), a phone whose GPU the OpenCL backend accepts (Adreno, or a
GPU with 16-wide subgroups such as a recent Mali; OpenCL 2.0 and half precision in both cases:
[backend/OPENCL.md](backend/OPENCL.md)) runs on OpenCL, and other phones, such as older Malis or a phone whose OpenCL library apps
cannot load (section 2), run on Vulkan. `llama_default_gpu_device()` returns that device, or `NULL` when there is no GPU (the hybrid
below then runs as the CPU mode). Call it after the app has loaded the backends (section 2).

**The mode.** The defaults put all layers on that device. The three modes, in code:

```c
struct llama_model_params   mp = llama_model_default_params();
struct llama_context_params cp = llama_context_default_params();
ggml_backend_dev_t          none[1] = { NULL };
ggml_backend_dev_t          gpu[2]  = { llama_default_gpu_device(), NULL };

switch (mode) {
    case MODE_CPU:    // results of a build without a GPU; no GPU backend is started
        mp.devices = none; mp.n_gpu_layers = 0; break;
    case MODE_HYBRID: // layers on the CPU, prompt batches on the GPU (section 4.2: Mali)
        mp.devices = gpu; mp.n_gpu_layers = 0; cp.op_offload = true; break;
    case MODE_GPU:    // all layers on the GPU (the defaults)
        break;
}
```

An image or audio projector (`mtmd_init_from_file` with `mtmd_context_params`) takes its GPU the same way when `device` is `NULL`,
and runs on it in every mode while `use_gpu` is on, which is its default: the CPU mode sets `use_gpu = false`, or a GPU backend is
started for the projector. An app that names a device for the model passes the same one in `mtmd_context_params.device`.

The hybrid needs the device named: the model puts its weights where the GPU reads them only for a device the app named, so that a
run on the CPU never keeps its weights in the driver's memory. Generation with all layers on a phone GPU can be slower than on the
CPU (section 4); measured on the test phone, a policy by the GPU (`ggml_backend_dev_description`) and its backend
(`ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))`, `"OpenCL"` or `"Vulkan"`):

- Mali on OpenCL: all layers on the GPU for models from about 1B parameters, the hybrid for smaller ones and for MoE models;
- Adreno on OpenCL: measure all layers on the GPU against the CPU on the target phones;
- any other GPU or backend: the CPU.

**Heat and battery.** On the test phone, generation with all layers on the GPU (OpenCL) took less energy per token than
generation on the CPU, which the hybrid also uses, and drew less power. The OpenCL backend runs at low priority on the GPU
(section 4.3), so the app and the system keep drawing smoothly while a model runs. An app that wants the phone cooler during
long answers can generate slower than the GPU can: wait between `llama_decode` calls up to a target rate. A moderate cut of the
rate lowered the power in proportion, at the same energy per token; a large cut cost more energy per token. Measure the rate on
the target phones. Pacing does not change results. Speculative decoding with a drafter for the model (a small model that
proposes a few tokens per step, such as the DFlash drafters, `common_speculative` in `common/`) also cut the energy per token on
the GPU, where the model checks the proposed tokens in one batch for little more than the cost of one token (section 4.3):
Nanbeige4.3-3B with its DFlash2 drafter, both on the GPU and three tokens proposed per step, generated much faster than plain
and at less energy per token, with the drafter on the CPU a little less so; more proposed tokens were accepted less often and
gained less. Self-speculation from repeated n-grams of the context (`ngram-map-k`, no drafter) sped generation up only where the
answer repeats text of the prompt, as in editing code, and slowed it down on fresh text. The text can differ from plain
generation once a batch rounds differently.

### 4.6 Memory of a context on the GPU

GPU drivers on phones take the memory of a buffer when it is created, not when it is first written. Three things follow from that
in this fork:

- A cache on the GPU, or in memory that a GPU shares with the CPU (section 4.2), starts with 256 cells and gets more when a batch
  does not fit (half as much again each time, up to `n_ctx`), so a large `n_ctx` costs nothing until it is used. Growing copies
  the cache once; `llama_memory_clear` gives the memory back. Applies on Android to the plain cache of one sequence or a unified
  cache; caches of other kinds have their full size from the start. The rows in use move one layer at a time, by a copy in the
  GPU's memory where its backend has one (OpenCL, Vulkan), else through host memory, so the old and the new cache never exist
  at once (one layer at most twice); but while a long prompt keeps the GPU busy, the Mali driver keeps part of
  the memory the old layers released and gives it back only when the GPU goes idle. A prompt that fills the whole context can
  therefore take somewhat more GPU memory at its peak than a cache with its full size from the start, and the moves take some
  of the prompt time, most of it the driver's commit of the new memory, which the first prompt after loading pays in full.
  `LLAMA_KV_GROW=0` gives the cache its full size at once instead (the time moves to the context creation), for an app that will
  fill the context or wants its first prompt as fast as later ones.
  When the memory for the larger cache cannot be allocated, the cache keeps its size and contents and the `llama_decode` that
  needed the space returns 1, as for a full cache of fixed size; the app can then shorten the context and continue.
- OpenCL kernels are built when they are first used, not all at start; with the program cache (section 4.3), a later
  start does not create the kernels the backend only asks about either. On Mali every kernel object holds GPU memory.
- Set `n_outputs_max = 1` if the app reads the logits of one token per step (section 3).

## 5. Switches added by this fork

| switch | default | what it does | changes results |
|---|---|---|---|
| `GGML_VK_DISABLE_MALI_PATHS=1` | unset | upstream's Vulkan paths on Mali instead of the fast ones (section 4.1) | yes, back to upstream's |
| `GGML_VK_DISABLE_HOST_IMPORT=1` | unset | no in-place reading of CPU buffers by Vulkan | only together with `op_offload` |
| `GGML_VK_PIPELINE_CACHE_DIR=<dir>` or `off` | per-user cache directory with the Arm driver | where compiled Vulkan pipelines are kept | no |
| `GGML_OPENCL_DISABLE_GENERIC_GPUS=1` | unset | refuse Mali and the other GPUs on the generic kernels in the OpenCL backend (section 4.3) | where that GPU was used |
| `GGML_OPENCL_DISABLE_HOST_BUFFER=1` | unset | no memory shared between OpenCL and the CPU (section 4.2); CPU memory as without OpenCL | only together with `op_offload` |
| `GGML_OPENCL_DISABLE_FLASH_ATTN=1` | unset | no flash attention in the OpenCL backend on Mali (section 4.3) | yes, in the last digits |
| `GGML_OPENCL_QUEUE_PRIORITY=default` / `low` / `medium` / `high` | `low` where the GPU takes priority hints | the priority of the OpenCL backend's GPU work against the drawing of the app and the system (section 4.3); `default` leaves it to the driver, as upstream | no |
| `GGML_OPENCL_DISABLE_INT8_BATCH=1` | unset | batches of 2 to 39 tokens on q4_0, q4_K, q5_K, q6_K and q8_0 weights without rounding the tokens to 8 bits (section 4.3) | yes, slightly |
| `GGML_OPENCL_EAGER_KERNELS=1` | unset | build every OpenCL kernel at start instead of when it is first used (slower start, more memory) | no |
| `LLAMA_KV_GROW=0` / `1` | unset | section 4.6: `0` gives a cache on a GPU its full size at once, `1` lets a cache in CPU memory grow too | no |
| `GGML_CPU_EXACT=1` | unset | upstream's code also for the 8-bit cache | yes, back to upstream's with the 8-bit cache |
| `GGML_CPU_FAST=1` | unset | attention kernels for the f16 and f32 cache that sum in another order and take exp from a polynomial; MoE prompt matmuls through the repacked gemm also where it sums in another order than the gemv (q4_K, q5_K) | yes, in the last bits |
| `-t`, `n_threads` | section 3 | | no |
