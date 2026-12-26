# llama.cpp for OpenCL

- [llama.cpp for OpenCL](#llamacpp-for-opencl)
  - [Background](#background)
    - [Llama.cpp + OpenCL](#llamacpp--opencl)
  - [OS](#os)
  - [Hardware](#hardware)
    - [Adreno GPU](#adreno-gpu)
  - [DataType Supports](#datatype-supports)
  - [Model Preparation](#model-preparation)
  - [Binary Kernel Library](#binary-kernel-library)
  - [CMake Options](#cmake-options)
  - [Android](#android)
    - [I. Setup Environment](#i-setup-environment)
    - [II. Build llama.cpp](#ii-build-llamacpp)
  - [Windows 11 Arm64](#windows-11-arm64)
    - [I. Setup Environment](#i-setup-environment-1)
    - [II. Build llama.cpp](#ii-build-llamacpp-1)
  - [Linux](#linux)
    - [I. Setup Environment](#i-setup-environment-2)
    - [II. Build llama.cpp](#ii-build-llamacpp-2)
  - [Known Issues](#known-issues)
  - [TODO](#todo)

## Background

OpenCL (Open Computing Language) is an open, royalty-free standard for cross-platform, parallel programming of diverse accelerators found in supercomputers, cloud servers, personal computers, mobile devices and embedded platforms. OpenCL specifies a programming language (based on C99) for programming these devices and application programming interfaces (APIs) to control the platform and execute programs on the compute devices. Similar to CUDA, OpenCL has been widely used to program GPUs and is supported by most GPU vendors.

### Llama.cpp + OpenCL

The llama.cpp OpenCL backend is designed to enable llama.cpp on **Qualcomm Adreno GPU** firstly via OpenCL. Thanks to the portabilty of OpenCL, the OpenCL backend can also run on certain Intel GPUs such as those that do not have [SYCL](/docs/backend/SYCL.md) support although the performance is not optimal.

## OS

| OS      | Status  | Verified                                       |
|---------|---------|------------------------------------------------|
| Android | Support | Snapdragon 8 Gen 3, Snapdragon 8 Elite         |
| Windows | Support | Windows 11 Arm64 with Snapdragon X Elite       |
| Linux   | Support | Ubuntu 22.04 WSL2 with Intel 12700H            |

## Hardware

### Adreno GPU

**Verified devices**

| Adreno GPU                            | Status  |
|:-------------------------------------:|:-------:|
| Adreno 750 (Snapdragon 8 Gen 3)       | Support |
| Adreno 810 (Snapdragon 7s Gen 3)      | Support |
| Adreno 830 (Snapdragon 8 Elite)       | Support |
| Adreno 840 (Snapdragon 8 Elite Gen 5) | Support |
| Adreno X1-85 (Snapdragon X Elite)     | Support |
| Adreno X2-90 (Snapdragon X2 Elite)    | Support |

> A6x GPUs with a recent driver and compiler are supported; they are usually found in IoT platforms.
However, A6x GPUs in phones are likely not supported due to the outdated driver and compiler.

### Mali and other GPUs

GPUs other than Adreno and Intel (Mali, and any other GPU with OpenCL 2.0+, `cl_khr_fp16` and 16-wide subgroups) run the generic
kernels. They are accepted by default (by the generic variant of the plugin build, and by a build without the Adreno kernels) and
reported as integrated GPUs, so llama uses them by default only when no backend offers a GPU that reports itself as one, and then
through OpenCL also where Vulkan offers the same GPU (see `docs/android-fork-guide.md`, section 4.5);
`GGML_OPENCL_DISABLE_GENERIC_GPUS=1` refuses them.
On the phones measured so far (Mali-G715) the prompt runs faster than on the CPU, and token generation is about as fast as on the
CPU with a short context and faster with a long one.

Mali GPUs of the Valhall architecture and later (Mali-G57, G68, G77, G78, G310, G510, G610, G710, G615, G715 and newer, Immortalis
included) have 16-wide subgroups. The Bifrost GPUs (Mali-G31, G51, G52, G71, G72, G76) have 4 or 8-wide subgroups and the Midgard
GPUs (Mali-T series) only OpenCL 1.2; the backend refuses them. Only Mali-G715 has been tested.

Beyond these, an OpenCL 3.0 GPU must support non-uniform work-groups (optional in 3.0), or it is refused. The image paths
need read-write `CL_RGBA` / `CL_HALF_FLOAT` 2D images, the kernels that use `sub_group_shuffle` need a subgroup shuffle
extension, and a kernel whose work-group limit (`CL_KERNEL_WORK_GROUP_SIZE`) is below its launch size is not used; the
paths concerned are then off, with a log line.

| Mali GPU                         | Status  |
|:--------------------------------:|:-------:|
| Mali-G715 (Tensor G4, Pixel 9a)  | Support |

### Generic paths and their switches

Once per process, when the device is first asked which operations it takes (in llama: before a model places its weights) or when
a backend is created, the paths below that have a check (the single-token q4_0 matmul, the launches of several single-token q4_0
or q4_K matmuls, the few-token matmuls (fp32 and 8-bit) and MUL_MAT_IDs, the small f32 matmul, the attention, soft_max and
flash attention paths, and the fp16 weight matmul of each weight type) run on a small problem and are compared with a CPU
computation; a path that does not build, does not run or does not match is disabled for the session with a log line, and a GPU
whose 16-wide kernels fail takes no operations. The fp16 weight matmul is also timed against the kernel it would replace
(1024x1024 weights, 512 tokens) per weight type and used where it is at most 10% slower and its error at most twice that of the
kernel it would replace; where it is at least 1.5 times as fast with the error of fp16 inputs, even if the kernel it would
replace is more accurate (the kernels for q2_K, q3_K, q5_0, q5_1, q5_K, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_nl and
iq4_xs expand the weights to fp32, and on Mali-G715 the fp16 matmul is several times faster); or where the kernel it would
replace fails the check. The result is stored next to the program binary cache (see below), keyed by device, driver and build.

When every check passed and every program built, a file `self-check-passed-<hash>` is written in the program binary cache
directory; its name is made from the device, driver and platform, the build and every `GGML_OPENCL_*` variable of the
environment, and it lists which of the checked kernels exist and which switches decided the checks. A later start that finds
the file with the same list runs no check and leaves every path on, as passing checks leave them (the fp16 matmul choices are
read from their own file). A start with another build, driver, setting or set of kernels runs the checks, and a start in which
a check failed or a program did not build writes no file. Without the program binary cache (`GGML_OPENCL_KERNEL_CACHE_DIR=0`)
the checks run at every start; the CPU-layout checks of the hybrid (next section) are not recorded and run at every start.

The backend asks the driver about some kernels while it starts (work-group size, subgroup size) to choose its paths. The
answers are kept in a file `kernel-queries-<hash>` next to the self-check file, with the same name rule, and a later start
reads them there instead of creating those kernels: a kernel is created only when it is first used. On Mali every kernel
object holds GPU memory for the whole run (the private and local memory of all the work-items the GPU can run), and most of
the kernels the backend asks about are never used by a given model. Without the program binary cache every start asks the
driver.

The five prompt attention rows of the table (from `rms_norm_rows.cl` to the f16 soft_max output) are checked against
the kernels they replace instead: the results must be equal bit for bit, except for the norm + RoPE kernel, which must
be equal to rounding. `GGML_OPENCL_DISABLE_FUSION=1` turns these five off as well. The two norm rows also run for
single-token graphs (generation) on Mali and other GPUs with 16-wide subgroups; `GGML_OPENCL_ATTN_SINGLE_TOKEN=0` turns that
off, `=1` turns it on for any GPU. `GGML_OPENCL_ATTN_DEBUG=1` prints the first uses of the five rows.

Programs and kernels are built when a graph first uses them, which keeps start-up short and avoids the memory of kernels a model
never runs. `GGML_OPENCL_EAGER_KERNELS=1` builds everything when the backend starts, as before. The fp16 prompt matmul decodes
the sub-block scales of q4_K, q5_K and q6_K weights while it expands them. A table of half-precision scales per weight (one bit
per weight, kept with the weight) is made only for the int8 matmul with `arm_matrix_multiply` (q4_K, q6_K), and where the
kernel that decodes the scales did not build, when a matmul first takes the weight.

| Path | GPUs | Switch |
|:-----|:-----|:-------|
| Prompt weight matmul in fp16 with image activations (`mul_mm_f16_img.cl`): weights expanded to fp16 per matmul, fp16 sums over at most 512 inputs, a power-of-two scale per token row against fp16 overflow; Q/K/V and gate/up that share an input run as one matmul; 4 tokens per work-item on Mali and other GPUs (2 for matmuls with few work-groups, and on Adreno and Intel), the same sums either way. Batches of at least 20 tokens on Mali and other GPUs, 32 on Adreno and Intel: expanding every weight costs about as much at 20 tokens as at 32, and on Mali-G715 the single-token kernels that take the smaller batches cost as much at 16 to 19 tokens; on Mali and other GPUs from 40 tokens on q4_0 weights, 32 on q4_K and 30 on q6_K in GPU memory, where the few-token kernels (next rows) stop being faster, and from 40 on q4_K, q5_K, q6_K and q8_0 where the 8-bit few-token kernels run | all with image support (Adreno: not for weights kept in the Adreno layouts) | `GGML_OPENCL_DISABLE_F16_MATMUL=1` turns it off, `GGML_OPENCL_FORCE_F16_MATMUL=1` skips the timing |
| q4_0, q4_K and q6_K weights in GPU memory (not the CPU's layouts that the hybrid reads) times batches of 2 tokens up to where the fp16 matmul starts (`mul_mv_q4_0_f32_ncol.cl`, `mul_mv_q4_k_f32_ncol.cl`, `mul_mv_q6_k_f32_ncol.cl`): 2 rows and 2, 3 or 4 tokens per work-group (q4_K, q6_K: 2 or 3; more spill registers on Mali-G715), each weight unpacked once for its tokens instead of once per token; fp32 sums like the single-token kernels, in another order (results differ in the last digits); checked when the backend starts | Mali and other GPUs (16-wide subgroups) | - |
| q4_0, q4_K, q5_K, q6_K and q8_0 weights in GPU memory times batches of 2 to 39 tokens, ahead of the row above and of the single-token kernels (`mul_mv_q8_ncol.cl`): the tokens are rounded to 8 bits first, in blocks of 32 values with a scale per block and the sum of the block (the q8_1 activations of the Vulkan and CUDA integer matmuls; the CPU rounds the tokens to 8 bits too, per 256 values for the k-quants), and the weights stay 8-bit integers, so four products take one signed 8-bit dot product (`cl_khr_integer_dot_product`); 2 rows and 4 tokens per work-group (2 for a batch of 2), built with 64 registers per thread where the compiler takes `-fregister-allocation` (Arm), as fewer made it spill on Mali-G715. On Mali-G715 a batch of 4 tokens costs little more than a single token and larger batches far less than on the fp32 kernels, which makes speculative decoding with the model on the GPU pay off. The rounding of the tokens changes the results more than the order of the sums does: on the test models about as far from the CPU's results as the fp32 kernels, perplexity unchanged; checked when the backend starts | Mali and other GPUs (16-wide subgroups) whose signed 8-bit dot products are accelerated | `GGML_OPENCL_DISABLE_INT8_BATCH=1` keeps the kernels of the rows above |
| q4_0 batches of 3 to 19 tokens that the few-token kernels do not take (a view of a weight, an odd number of rows) on the single-token kernel (`mul_mv_q4_0_f32_8x_flat.cl`, one launch per token) instead of the 16-row kernel Intel takes (`mul_mv_q4_0_f32_1d_16x_flat.cl`): the same sums, faster on Mali-G715 | Mali and other GPUs (16-wide subgroups) | - |
| MoE expert matmuls (`MUL_MAT_ID`) of prompt batches with at least 32 (token, expert) pairs per expert on average (40 for q4_0 experts in GPU memory) on the fp16 matmul above (every expert is expanded, so fewer pairs run faster with the kernels of the next rows): the (token, expert) pairs are sorted into tiles of 32 per expert (`moe_sort_by_expert.cl`), their input rows copied into the image (the gate and up matmuls of a layer share the sort and the copied rows, the down matmul the sort), and each tile multiplied by the weights of its expert, which are expanded to fp16 a few experts at a time (at most 16 MB); q4_0, q4_1, q8_0, q4_K and q6_K experts, with the fp16 sums of the row above; also experts the CPU holds in the hybrid (next section) | Mali and other GPUs with image support | `GGML_OPENCL_DISABLE_F16_MATMUL=1` |
| q4_0, q4_K and q6_K experts in GPU memory (not the CPU's layouts that the hybrid reads) with 2 (token, expert) pairs per expert on average up to where the fp16 matmul takes over (`mul_mv_id_q4_0_f32_ncol.cl`, `mul_mv_id_q4_k_f32_ncol.cl`, `mul_mv_id_q6_k_f32_ncol.cl`): the pairs sorted by expert as for the fp16 matmul (the matmuls of a layer share the sort), 2 rows of an expert and 2, 3 or 4 of its pairs per work-group (q4_K, q6_K: 2 or 3), each weight unpacked once for those pairs instead of once per pair, as the few-token kernels above do for dense weights; fp32 sums like the per-pair kernels, in another order (results differ in the last digits); checked when the backend starts | Mali and other GPUs (16-wide subgroups) | - |
| Expert matmuls of single tokens and of the batches the kernels above do not take: one 16-wide subgroup per group of rows of a token and expert, for q4_1, q4_K, q5_K and q6_K (`mul_mv_id_*_f32_flat.cl`), like the existing q4_0 kernel | Mali, Intel and other GPUs | - |
| f32 weights of at most 256 rows (MoE routers) times batches of 2 tokens and more (`mul_mm_f32_f32_small.cl`): 2 x 2 or 4 x 4 rows and tokens per 16-wide work-group instead of the 64 x 64 tiles of the tiled f32 matmul, which leave a router of a few dozen rows with a handful of work-groups; fp32 sums in another order; checked when the backend starts | Mali and other GPUs (16-wide subgroups) | - |
| Single-token matmuls of other weight types on 16-wide subgroups: fewer rows per subgroup than the Intel kernels take, so that more work-groups are in flight (q4_K and q5_K, and the q4_K and q5_K expert kernels of the row above; q6_K by the shape of the matrix, with the Intel launch for output heads; q8_0 one row for matrices of at most 256 rows), the rows of q4_K and q5_K without arrays in private memory; q2_K, q3_K, iq4_nl and iq4_xs have kernels of their own in which the 16 lanes read the activations as contiguous `float4` and the 4-bit iq4 values come from an exact polynomial instead of a table. The flat kernels of the iq1, iq2 and iq3 types read their grids through a read-only 1-D image (where the device cannot make it, from the table in constant memory, whose lookups Mali serves one lane after the other). The q4_K, q6_K and q8_0 kernels and the q4_K and q6_K expert kernels give the same results as before bit for bit (on Mali-G715); those of q2_K, q3_K, q5_K (also the expert kernel), iq4_nl, iq4_xs and the grid types can differ in the last bits (sums in another order, or multiply-adds the compiler orders differently) | Mali and other GPUs; the q8_0 part also Intel; the grid images all GPUs with image support | - |
| int8 weight matmul with `arm_matrix_multiply` (`mul_mm_q8_1_mma.cl`), where the fp16 path does not run | Mali with `cl_arm_matrix_multiply` | - |
| fp16 attention matmuls with `arm_matrix_multiply` (`mul_mm_f16_f32_mma.cl`) | Mali with `cl_arm_matrix_multiply` | - |
| Single-token attention as one kernel (`attn_decode.cl`); up to three single-token q4_0 matmuls on one input in one launch (`mul_mv_q4_0_f32_8x_flat_multi.cl`) | all (the batched matmuls not with the Adreno q4_0 layouts) | `GGML_OPENCL_DISABLE_FUSION=1` |
| Single-token q4_0 matmuls with two rows per 64-wide work-group (`mul_mv_q4_0_f32_sg16.cl`), up to three on one input in one launch; before the graph is allocated, the single-token matmuls on one input (Q, K and V) are moved next to each other, so that those of q4_0 (or q4_K, next row) weights run as one launch and the norm + RoPE of Q and K and the V cache row after them run as one launch too (`kernel_qkv_norm_rope_f32`, below), also where the three have different weight types (the q6_K V of some layers of Q4_K_M files); a node moves only if it reads nothing computed between its old and its new place, so the values do not change (`GGML_OPENCL_DISABLE_GRAPH_OPTIMIZE=1` keeps the order). The launch also adds the residual that follows a matmul, the FFN gate and up matmuls run with the SwiGLU as one kernel, and the `rms_norm` + `mul` after a residual add runs in the last work-group of the matmul (`GGML_OPENCL_DISABLE_GEMV_NORM=1`; checked bit for bit against the separate kernels at start). The matmul sums can differ from the other q4_0 kernels in the last bits; the add, SwiGLU and norm do the same float operations as the separate kernels | GPUs with 16-wide subgroups (Mali); the norm in the last work-group needs device-scope acquire/release atomics | `GGML_OPENCL_DISABLE_FUSION=1` |
| Single-token q4_K matmuls (`mul_mv_q4_k_f32_flat.cl`): up to three on one input in one launch (`kernel_mul_mv_q4_K_f32_flat_multi`), which also adds the residual that follows a matmul, and the FFN gate and up matmuls with the SwiGLU as one kernel (`kernel_mul_mv_q4_K_f32_flat_swiglu`), as for q4_0 in the row above but without the norm; each row is computed by the code of the single matmul kernel and the add and SwiGLU do the same float operations as the separate kernels, so the results are the same bit for bit | Mali and other GPUs | `GGML_OPENCL_DISABLE_FUSION=1` |
| Prompt soft_max with the row in registers (`softmax_4_wg.cl`) | all | - |
| `rms_norm` + `mul` of per-head rows of several tokens, with several rows per work-group (`rms_norm_rows.cl`) | all | `GGML_OPENCL_DISABLE_NORM_ROWS=1` |
| Per-head `rms_norm` + `mul` + RoPE of several tokens (all values of the head rotated, normal or neox pairs, no frequency factors) as one kernel (`qk_norm_rope.cl`); results can differ from the separate kernels in the last bits | all | `GGML_OPENCL_DISABLE_QK_NORM_ROPE=1` |
| K/V cache writes: the kernel above writes the f16 K cache rows itself; the transposed f16 V cache is written in 16x16 tiles, with the index layout tested on the device (`set_rows_vt.cl`) | all | `GGML_OPENCL_DISABLE_KV_WRITE_FUSION=1`; `GGML_OPENCL_DISABLE_QKV_POST_FUSION=1` turns this and the row above off |
| Single token: the kernel above for Q and for K (with its f16 cache row) and the copy of V into its f16 cache row as one launch (`kernel_qkv_norm_rope_f32`), where only views lie between the three in the graph; the same values as the launches one by one (checked bit for bit at start) | Mali and other GPUs; any GPU with `GGML_OPENCL_ATTN_SINGLE_TOKEN=1` | `GGML_OPENCL_DISABLE_QKV_NORM_ROPE=1`; also off with either switch of the two rows above |
| Prompt attention matmuls read the K/V cache views and the permuted Q in place, and write the attention output in the layout of the following `CONT` (no copy kernels) | Mali with `cl_arm_matrix_multiply` | `GGML_OPENCL_DISABLE_ATTN_STRIDED=1` |
| Prompt soft_max stores f16 probabilities for the matmul that reads them (that matmul rounds them to f16 in any case) | Mali with `cl_arm_matrix_multiply` | `GGML_OPENCL_DISABLE_SOFTMAX_F16=1` |
| `FLASH_ATTN_EXT` (f32 Q, f16 K and V in the flash attention cache layout, or K and V in plain q8_0 or q4_0 blocks, f16 mask, no sinks, ALiBi or soft cap): a prompt runs in tiles of queries on the fp16 image GEMM above, with K and V of the active rows copied into its weight layout and the probabilities of one tile kept in scratch in half precision (the score kernel scales each run of 16 keys by its own maximum, a per-run factor brings them to the row maximum in the P x V matmul, so no score matrix is stored) (`GGML_OPENCL_FA_TILE_MB`, 32 MB by default, half of it while the cache has at most 2048 rows), so no tensor of n_kv x n_q x n_head floats is needed; a single token runs as split-KV kernels in fp32 (`flash_attn_img.cl`), where a 16-wide subgroup takes 16 keys at a time if the device has 18560 bytes of local memory, a work-group takes two query heads of a KV head where their number per KV head is even, else three or one (one where it is 2, with an f16 cache whose rows of 113 to 128 values go by 16-wide subgroups); rows of at most 64 values take two keys per subgroup at a time where the device has clustered subgroup sums and subgroup shuffles, with two or three query heads per work-group in a build of the kernel without the path for longer rows (whose registers made it spill to memory on Mali-G715); and with one query head per work-group the last work-group of each head merges the splits where the device has device-scope acquire/release atomics (`GGML_OPENCL_DISABLE_FA_FOLD=1` keeps a separate merge kernel), with two or three a separate merge kernel does (faster on Mali-G715: the last work-group would merge every head of its group). Results differ from the separate matmuls and soft_max in half precision rounding | GPUs without their own flash attention kernels here (Mali and other GPUs); needs the fp16 image GEMM | `GGML_OPENCL_DISABLE_FLASH_ATTN=1` reports the op as unsupported again, so the graph with separate matmuls runs; also off with `GGML_OPENCL_DISABLE_FUSION=1` or `GGML_OPENCL_DISABLE_F16_MATMUL=1` |
| Recurrent layers: `GATED_DELTA_NET` (Qwen3.5 and other gated delta net models) with one 16-wide subgroup per state column, reduced with `sub_group_reduce_add`, and two columns per lane group for prompts (upstream's 8 lanes per column suit 64-wide subgroups), results can differ in the last bits (sums in another order); the prompt concat of the convolution state with the transposed input and the 4-wide `SSM_CONV` (Qwen3.5, LFM2, Mamba2) through local-memory tiles (`kernel_concat_b4_tr`, `kernel_ssm_conv_f32_f32_4_tile`). Fused launches: `GATED_DELTA_NET` writes its final state into the recurrent cache itself and the `CPY` after it is skipped; the short convolution of a single token (the concat with the state, the copy of the new state into the cache, `SSM_CONV` and the `SILU` where one follows) as one kernel (`kernel_ssm_conv_cat_dec`); in gated delta net layers the `RMS_NORM` + `SCALE` of q and of k as one launch (`kernel_rms_norm_scale2`), the gate (`ADD` of a row, `SOFTPLUS`, `MUL` by a row) as one kernel (`kernel_add_softplus_mul_row_f32_4`) and the `SILU` + `MUL` of the output as one kernel (`kernel_silu_mul_f32_4`). The tiles and the fused launches do the same float operations as the separate kernels (same results bit for bit on Mali-G715) | the delta net layout: Mali and other GPUs (16-wide subgroups); the rest: all | the fused launches: `GGML_OPENCL_DISABLE_FUSION=1` |
| A `clFlush` after graph nodes 2, 4, 8, 16 and 32, then every 64 nodes (Mali starts queued work only on a flush) | all | - |
| Waiting for the queue by `clFinish` instead of an enqueued barrier and its event, which takes a round trip through the GPU also when the queue has finished (the scheduler waits before the inputs of each split) | Mali and other GPUs | - |
| The host inputs of a split (token ids, positions, mask, cache indices) written without waiting and the queue waited for once (`fast_async_host_input`); f32, f16 and integer tensors in device buffers, the other types as before | Mali and other GPUs | - |
| Outputs read without waiting (`get_tensor_async`: the logits after each token are read behind the graph and the read is waited for with it); f32, f16 and integer tensors in device buffers, the other types as before | Mali and other GPUs | - |
| Buffers cleared (a new K/V cache, and each step of a cache that grows) with a 16-byte fill pattern, which fills faster than a 1-byte one on Mali | all | - |
| Copies within the device's memory (the buffer's `cpy_tensor`) by a kernel that copies 32-bit words, faster than `clEnqueueCopyBuffer` on Mali, for f32, f16, i32 and plain q8_0 / q4_0 tensors outside weight buffers: a cache that grows moves its rows to its new buffer this way instead of through host memory | all | - |
| `CONCAT` of few long rows (such as the full logits row of a draft that scores part of the vocabulary) with each row split over several work-groups instead of one | all | - |
| `ADD` of two contiguous tensors of the same shape (the residual adds of a batch) as one pass over float4s instead of one work-group per row | all | - |
| `TOP_K` (backend sampling): the search for the bucket of the k-th value sums groups of 16 of the 256 buckets in 16 threads, then one thread looks at 16 groups and 16 buckets instead of all 256 | all | - |
| `CPY` between contiguous f32 and q8_0 / q4_0 tensors, plain blocks or the converted layout (SET_ROWS's quantizers, so the cache gets the same rounding as its writes; the dequantization is exact): the context shift of a quantized cache casts K to f32, rotates it and copies it back, and aborted on the GPU without it | all (the converted layout: not with the Adreno kernels, which may keep it transposed) | - |

### Hybrid with the CPU: one copy of the weights and of the cache

With no layer on the GPU (`n_gpu_layers = 0`) and `op_offload` on (`-ngl 0 -nopo 0` in `llama-bench`), prompt batches run on
the GPU and single tokens on the CPU, with one model and one context:

- The device offers a host buffer type: `CL_MEM_ALLOC_HOST_PTR` buffers that the CPU uses through a mapping. When the model has no
  layer on the GPU, the CPU backend allocates its repacked Q4_0, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL weights there, and the loader
  puts there the weights the CPU does not repack that the GPU reads (plain q4_1, the q2_K, q3_K, q5_0, q5_1, iq2_xxs, iq2_xs, iq2_s,
  iq3_xxs, iq3_s and iq4_xs of dense matmuls, and float weights); the context puts the cache and the CPU's compute buffer there.
- A matmul of at least 128 tokens (`GGML_OP_OFFLOAD_MIN_BATCH=<n>` changes this; on Mali-G715 the GPU is slower than the CPU below
  that) on such a weight is offloaded, and the scheduler then gives the whole layer chain of a prompt batch to the GPU. The fp16
  weight matmul reads the weights in the CPU's layouts (`kernel_f16_dequant_cpu` in `mul_mm_f16_img.cl`: q4_0, q8_0 and iq4_nl in
  groups of 4 rows, q4_K, q5_K and q6_K in groups of 8, with 8 byte chunks from CPUs with the int8 matrix multiply extension and
  4 byte chunks from CPUs with the dot product extension only, and plain q2_K, q3_K, q4_1, q5_0, q5_1, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s and iq4_xs)
  and expands them to the same fp16 values as from the OpenCL layouts. The matmuls of float weights of up to 8 MB (small float
  models, MoE routers) read them in place as well. Single-token graphs stay on the CPU.
- MoE layers: the expert matmuls (`MUL_MAT_ID`) of a batch with at least 32 (token, expert) pairs per expert on average run on
  the MoE path of the fp16 matmul (table above) with the experts read the same way, in the repacked layouts above except q5_K and
  iq4_nl, or as plain q4_1 (which the loader then puts in the host buffer type, as for other weights the CPU does not repack); the router matmul,
  whose small float weight is in the host buffer type, runs on the GPU with them, so a MoE layer is not cut either.
- llama.cpp uses the device this way only for a model whose layer weights it reads nearly all (90% by size); otherwise the
  layers would be cut between the CPU and the GPU.
- Models with recurrent layers stay on the CPU (their convolution and scan operations would cut every layer), except LFM2,
  LFM3 and Qwen3.5 (not their MoE versions): when `n_ubatch` is at least 192 (LFM3: 128), the recurrent state of their CPU
  layers is allocated in the host buffer type like the cache, their short convolutions go where the matmuls around them go,
  and no operation of a batch of fewer than 192 tokens (LFM3: 128) is offloaded (on Mali-G715 the layer chain of LFM2 and
  Qwen3.5 is slower on the GPU below that; that of LFM3-1.7B was already faster at 128 tokens, the smallest batch the
  backend takes). The layers of a batch of at least that size then run on the GPU, recurrent operations and attention
  included; the small copies that keep each sequence's recurrent state stay on the CPU. Smaller batches and single
  tokens run on the CPU as without the GPU. With a smaller `n_ubatch` the log says so and the context runs on the CPU.
- The host buffers a graph uses are unmapped while it runs and mapped again when it ends, as the OpenCL specification requires
  (on Mali a buffer that stays mapped while kernels write it gives the CPU stale data); weights stay mapped for reading only, which
  kernels may read. Such a graph returns when it has finished.
- The self-check runs this matmul once per weight type on a small weight, next to the same weight in the OpenCL layout; a type whose
  result is not equal to the CPU's within the check limit, or not bit for bit equal to that of the OpenCL layout, stays on the CPU.
- Host buffers are committed when they are created, CPU memory only when it is touched. The cache of a context therefore starts
  small and grows (see `docs/android-fork-guide.md`, section 4.6). A buffer larger than the free memory stays in CPU memory; the
  GPU then gets copies of what it reads, which is slower.
- The attention of a prompt batch runs on the GPU as `FLASH_ATTN_EXT` (table above), on the cache in place. An 8-bit or 4-bit cache
  (`type_k`, `type_v` `GGML_TYPE_Q8_0` or `GGML_TYPE_Q4_0`) is written by the `SET_ROWS` kernels in plain blocks and expanded to
  fp16 when the keys and values are copied into the weight layout; the rotations that llama.cpp puts around a quantized cache
  run on the GPU with the rest of the layer. Single tokens are computed by the CPU.

- The model allocates its weights in host buffers only when the application named the OpenCL device itself
  (`llama_model_params.devices`, `-dev GPUOpenCL`; `llama_default_gpu_device()` returns the device llama would choose); with
  the automatic device choice they stay in CPU memory.
- The tensors in a host buffer keep their CPU addresses while the buffer is unmapped and mapped again, and OpenCL guarantees the same
  address only for `CL_MEM_USE_HOST_PTR` buffers: each host buffer is therefore mapped twice when it is created, and if the driver
  maps it at another address, the host buffers of the process stay in CPU memory (with a log line).

`GGML_OPENCL_DISABLE_HOST_BUFFER=1` turns the mode off; the device then behaves as without it. It is off on Adreno and Intel
GPUs, where it has not been measured.

## DataType Supports

| DataType               | Status                     |
|:----------------------:|:--------------------------:|
| Q1_0                   | Support                    |
| Q4_0                   | Support                    |
| Q4_1                   | Support                    |
| Q5_0                   | Support                    |
| Q5_1                   | Support                    |
| Q8_0                   | Support                    |
| Q4_K                   | Support                    |
| Q5_K                   | Support                    |
| Q6_K                   | Support                    |
| MXFP4                  | Support                    |
| IQ4_NL                 | Support                    |

`MUL_MAT` supports F32 weight scales per tensor or per output channel. `MUL_MAT_ID` supports F32 weight scales per tensor, per expert, or per output channel of each expert.

`MUL_MAT_ID` accepts an expert id of `-1` and writes zeros to that slot (not zeroed first when the ids are the indices of a sort, such as a router's top-k, which are never `-1`). `ADD_ID` adds no bias for `-1`, including in fused MoE operations.

## Model Preparation

Since common quantizations are supported now, it is recommanded to download GGUF models directly from Huggingface.

## Binary Kernel Library

A prebuilt binary kernel library has been introduced for Adreno GPUs.
It currently targets X2 GPUs (X2-90, X2-85 and X2-45) found in Snapdragon X2 SoC.
The library currently contains kernels for MUL_MAT_ID with Q4_0, Q4_1, Q4_K, MXFP4.
The library is published at https://softwarecenter.qualcomm.com/catalog/item/Adreno_Kernel_Library_GGML.
Its use is subject to the license in the `license.txt` file shipped with it.

The library is enabled by default (`GGML_OPENCL_USE_ADRENO_BIN_KERNELS=ON`).
On Windows on ARM64, CMake downloads the library version pinned in `ggml/src/ggml-opencl/CMakeLists.txt` during configuration (`GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=ON`).
The download is verified against a SHA256 hash, and the build copies `adreno-opencl-kernels.dll` and `LICENSE-adreno-opencl-kernels.txt` alongside the executables.
If the download fails, configuration continues with a warning.
To skip the download, add `-DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF`, then extract `adreno-opencl-kernels.dll` from the zip file downloaded from the above URL and put it alongside the executables yourself.
If kernels compatible with the current GPU are found in the library, they will be loaded and used.
If the library is missing, the builtin kernels are used.
Add `-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF` to disable the library entirely.


## CMake Options

The OpenCL backend has the following CMake options that control the behavior of the backend.

| CMake options                          | Default value  | Description                                             |
|:--------------------------------------:|:--------------:|:--------------------------------------------------------|
| `GGML_OPENCL_EMBED_KERNELS`            | `ON`           | Embed OpenCL kernels into the executable.               |
| `GGML_OPENCL_USE_ADRENO_KERNELS`       | `ON`           | Use kernels optimized for Adreno.                       |
| `GGML_OPENCL_USE_ADRENO_BIN_KERNELS`   | `ON`           | Allow using binary kernel lib for Adreno.               |
| `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` | `ON`           | Download the binary kernel lib for Adreno (Windows ARM64). |

In a build with backend plugins (`GGML_BACKEND_DL=ON`) and `GGML_OPENCL_USE_ADRENO_KERNELS=ON`, the backend is built twice:
`ggml-opencl` with the Adreno kernels (and the binary kernel library) and `ggml-opencl-generic` without them. The loader
loads `ggml-opencl-generic` when the GPUs present are not Adreno, and `ggml-opencl` when an Adreno is present; with no GPU it
loads neither.

## Decomposed Flash Attention

The P8 path rounds scratch row pitches for P and transposed V up to a multiple of 32 KiB before adding the existing 64-byte padding. This reduces cache conflicts when the KV length exceeds 16384 and the V head size is at most 256. Larger V heads keep the previous layout. The extra scratch space is less than 32 KiB per row at the default granule.

`GGML_OPENCL_FA_KV_PITCH_ROUND` sets the rounding granule in bytes to a positive power of two; `0` restores the previous layout. `GGML_OPENCL_FA_KV_PITCH_ROUND_MIN` sets the KV-length threshold (default `16384`), and `GGML_OPENCL_FA_KV_PITCH_ROUND_MAX_DV` sets the largest V head size to round (default `256`). These settings do not change the existing attention dispatch conditions.

## Queue priority

On devices with `cl_khr_priority_hints` (Mali has it) the backend creates its command queue with
`CL_QUEUE_PRIORITY_LOW_KHR`, so that the drawing of the app and of the system goes first while a model runs; with nothing
else on the GPU its work runs as fast (Mali-G715: a 60 Hz drawing load next to generation missed frames at the driver's
default priority and none at low, with the same generation speed). `GGML_OPENCL_QUEUE_PRIORITY` selects `low` (the
default), `medium`, `high` or `default` (no hint: the driver's default, as upstream). Results do not change.

On Android the thread that computes a graph stays on the fast cores after the graph instead of getting its previous affinity
back: there it samples and enqueues the next graph, where Android would move a thread that mostly waits for the GPU to the
slow cores. The backend only narrows the affinity of the thread, so an affinity that the app sets stays in force.
`GGML_OPENCL_PIN_DRIVER_CORES=0` turns the pinning off.

## Program Binary Cache

Compiled `cl_program` binaries are cached on disk, so subsequent runs skip the expensive
compile-from-source step when nothing relevant has changed (kernel source, compile options,
device, driver, or platform version).

The cache is controlled with the `GGML_OPENCL_KERNEL_CACHE_DIR` environment variable:

| Value                                  | Behavior                                       |
|:---------------------------------------|:-----------------------------------------------|
| unset / empty / `1` / `default`        | Enabled in the platform default cache directory: `%LOCALAPPDATA%\llama.cpp\cl-cache` (Windows), `~/Library/Caches/llama.cpp/cl-cache` (macOS), `<temp dir>/llama.cpp/cl-cache` elsewhere. |
| `0` / `off` / `none` / `disable(d)`    | Disabled.                                      |
| any other value                        | Used verbatim as the cache directory path.     |

If the chosen directory cannot be created or used, the cache disables itself for the process
and kernels are compiled from source as usual. Set `GGML_OPENCL_KERNEL_CACHE_DEBUG=1` to
print a HIT/MISS/SAVE trace to stderr.

## Android

Ubuntu 22.04 is used for targeting Android. Make sure the following tools are accessible from command line,

* Git
* CMake 3.29
* Ninja
* Python3

### I. Setup Environment

1. **Install NDK**

```sh
cd ~
wget https://dl.google.com/android/repository/commandlinetools-linux-8512546_latest.zip && \
unzip commandlinetools-linux-8512546_latest.zip && \
mkdir -p ~/android-sdk/cmdline-tools && \
mv cmdline-tools latest && \
mv latest ~/android-sdk/cmdline-tools/ && \
rm -rf commandlinetools-linux-8512546_latest.zip

yes | ~/android-sdk/cmdline-tools/latest/bin/sdkmanager "ndk;26.3.11579264"
```

2. **Install OpenCL Headers and Library**

```sh
mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-Headers && \
cd OpenCL-Headers && \
cp -r CL ~/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include

cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && \
cd OpenCL-ICD-Loader && \
mkdir build_ndk26 && cd build_ndk26 && \
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/android-sdk/ndk/26.3.11579264/build/cmake/android.toolchain.cmake \
  -DOPENCL_ICD_LOADER_HEADERS_DIR=$HOME/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=24 \
  -DANDROID_STL=c++_shared && \
ninja && \
cp libOpenCL.so ~/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android
```

### II. Build llama.cpp

```sh
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && \
cd llama.cpp && \
mkdir build-android && cd build-android

cmake .. -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/android-sdk/ndk/26.3.11579264/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_OPENCL=ON

ninja
```

## Windows 11 Arm64

A Snapdragon X Elite device with Windows 11 Arm64 is used. Make sure the following tools are accessible from command line,

* Git
* CMake 3.29
* Clang 19
* Ninja
* Visual Studio 2022
* Powershell 7
* Python

Visual Studio provides necessary headers and libraries although it is not directly used for building.
Alternatively, Visual Studio Build Tools can be installed instead of the full Visual Studio.

> Note that building using Visual Studio's cl compiler is not supported. Clang must be used. Clang depends on libraries provided by Visual Studio to work. Therefore, Visual Studio must be installed. Alternatively, Visual Studio Build Tools can be installed instead of the full Visual Studio.

Powershell 7 is used for the following commands.
If an older version of Powershell is used, these commands may not work as they are.

### I. Setup Environment

1. **Install OpenCL Headers and Library**

```powershell
mkdir -p ~/dev/llm

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-Headers && cd OpenCL-Headers
mkdir build && cd build
cmake .. -G Ninja `
  -DBUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && cd OpenCL-ICD-Loader
mkdir build && cd build
cmake .. -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install
```

### II. Build llama.cpp

```powershell

mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
mkdir build && cd build

cmake .. -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/dev/llm/llama.cpp/cmake/arm64-windows-llvm.cmake" `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DBUILD_SHARED_LIBS=OFF `
  -DGGML_OPENCL=ON
ninja
```

## Linux

The two steps just above also apply to Linux. When building for linux, the commands are mostly the same as those for PowerShell on Windows, but in the second step they do not have the `-DCMAKE_TOOLCHAIN_FILE` parameter, and then in both steps the backticks are replaced with back slashes.

If not installed already, install Git, CMake, Clang, Ninja and Python, then run in the terminal the following:

### I. Setup Environment

1. **Install OpenCL Headers and Library**

```bash
mkdir -p ~/dev/llm

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-Headers && cd OpenCL-Headers
mkdir build && cd build
cmake .. -G Ninja \
  -DBUILD_TESTING=OFF \
  -DOPENCL_HEADERS_BUILD_TESTING=OFF \
  -DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && cd OpenCL-ICD-Loader
mkdir build && cd build
cmake .. -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" \
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install
```

### II. Build llama.cpp

```bash
mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
mkdir build && cd build

cmake .. -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_OPENCL=ON
ninja
```

## Known Issues

- Adreno E17 compiler workarounds are disabled by default. If you encounter Flash Attention compilation failures or incorrect MoE results, set `GGML_OPENCL_ADRENO_E17_QUIRKS=1` before starting llama.cpp.
- Flash attention does not always improve performance.
- Currently OpenCL backend works on A6xx GPUs with recent drivers and compilers (usually found in IoT platforms).
  However, it does not work on A6xx GPUs found in phones with old drivers and compilers.

## TODO

- Improve flash attention
- Improve OpenCL C kernels performance
