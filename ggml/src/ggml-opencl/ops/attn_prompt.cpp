#include "../cl-common.h"
#include "../ops.h"

//------------------------------------------------------------------------------
// Prompt attention with fewer kernel launches: QK-norm + RoPE + K/V cache writes, attention matmuls on operands in place
//------------------------------------------------------------------------------

static int ggml_cl_attn_sgs(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->gpu_family == ADRENO ? 64 : backend_ctx->gpu_family == INTEL ? 32 : 16;
}

// GGML_OPENCL_ATTN_DEBUG: the uses of these paths, on stderr
static void ggml_cl_attn_debug(const ggml_backend_opencl_context * backend_ctx, int kind, const char * what, const ggml_tensor * t) {
    static int count[8] = {};
    if (backend_ctx->attn_debug > 1 || (backend_ctx->attn_debug == 1 && count[kind]++ < 3)) {
        fprintf(stderr, "ggml_opencl: attn: %s at %s [%d %d %d %d]\n", what, t->name,
                (int)t->ne[0], (int)t->ne[1], (int)t->ne[2], (int)t->ne[3]);
    }
}

void load_cl_kernels_attn_prompt(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->disable_fusion) {
        return;
    }
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string src_norm_rows {
        #include "rms_norm_rows.cl.h"
    };
    const std::string src_qk_norm_rope {
        #include "qk_norm_rope.cl.h"
    };
    const std::string src_set_rows_vt {
        #include "set_rows_vt.cl.h"
    };
    const std::string src_soft_max {
        #include "softmax_4_wg.cl.h"
    };
    const std::string src_mma {
        #include "mul_mm_f16_f32_mma.cl.h"
    };
#else
    const std::string src_norm_rows    = read_file("rms_norm_rows.cl");
    const std::string src_qk_norm_rope = read_file("qk_norm_rope.cl");
    const std::string src_set_rows_vt  = read_file("set_rows_vt.cl");
    const std::string src_soft_max     = read_file("softmax_4_wg.cl");
    const std::string src_mma          = read_file("mul_mm_f16_f32_mma.cl");
#endif
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // as for rope: the fast-math sin/cos of the Mali compiler miss the f16 rope tolerance
    std::string rope_opts = compile_opts;
    if (ggml_cl_sg16_family(backend_ctx->gpu_family)) {
        for (const char * opt : { " -cl-unsafe-math-optimizations", " -cl-fast-relaxed-math" }) {
            const size_t pos = rope_opts.find(opt);
            if (pos != std::string::npos) {
                rope_opts.erase(pos, strlen(opt));
            }
        }
    }

    // a kernel that does not build only disables its path
    const auto load = [&](cl_program prog, const char * name, size_t min_wg) -> cl_kernel {
        cl_int    err    = CL_SUCCESS;
        cl_kernel kernel = prog ? clCreateKernel(prog, name, &err) : nullptr;
        if (kernel != nullptr && err == CL_SUCCESS && backend_ctx->get_kernel_workgroup_size(kernel) < min_wg) {
            CL_CHECK(clReleaseKernel(kernel));
            kernel = nullptr;
        }
        if (kernel == nullptr || err != CL_SUCCESS) {
            GGML_LOG_WARN("ggml_opencl: %s is not available on this device, the previous kernels run in its place\n", name);
            return nullptr;
        }
        return kernel;
    };
    const size_t sgs = ggml_cl_attn_sgs(backend_ctx);

    if (!backend_ctx->disable_norm_rows) {
        cl_program prog = build_program_from_source(backend_ctx, src_norm_rows.c_str(), compile_opts, false);
        backend_ctx->kernel_rms_norm_mul_rows = load(prog, "kernel_rms_norm_mul_rows", 2*sgs);
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
    }
    if (!backend_ctx->disable_qkv_post_fusion && !backend_ctx->disable_qk_norm_rope) {
        cl_program prog = build_program_from_source(backend_ctx, src_qk_norm_rope.c_str(), rope_opts, false);
        backend_ctx->kernel_qk_norm_rope_f32 = load(prog, "kernel_qk_norm_rope_f32", sgs);
        if (!backend_ctx->disable_kv_write_fusion && !backend_ctx->disable_qkv_norm_rope) {
            backend_ctx->kernel_qkv_norm_rope_f32 = load(prog, "kernel_qkv_norm_rope_f32", sgs);
        }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
    }
    if (!backend_ctx->disable_qkv_post_fusion && !backend_ctx->disable_kv_write_fusion) {
        cl_program prog = build_program_from_source(backend_ctx, src_set_rows_vt.c_str(), compile_opts, false);
        backend_ctx->kernel_set_rows_vt_check = load(prog, "kernel_set_rows_vt_check", 64);
        backend_ctx->kernel_set_rows_f16_vt   = load(prog, "kernel_set_rows_f16_vt", 64);
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
    }
    if (!backend_ctx->disable_soft_max_f16 && backend_ctx->kernel_soft_max_4_wg != nullptr && backend_ctx->kernel_mul_mm_f16_f32_mma != nullptr) {
        cl_program prog = build_program_from_source(backend_ctx, src_soft_max.c_str(), compile_opts + " -DSOFT_MAX_OUT_F16", false);
        backend_ctx->kernel_soft_max_4_wg_f16 = load(prog, "kernel_soft_max_4_wg_f16", 16);
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        prog = build_program_from_source(backend_ctx, src_mma.c_str(), compile_opts + " -DMMA_SRC1_F16", false);
        backend_ctx->kernel_mul_mm_f16_f16_mma = load(prog, "kernel_mul_mm_f16_f16_mma", 64);
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
    }
    GGML_LOG_CONT(".");
}

// The launch of ggml_opencl_op_rms_norm_fused with several short rows in one work-group (kernel_rms_norm_mul_rows).
// Taken only where every lane holds the same float4 in the same subgroup as in that launch, so the sums are the same.
bool ggml_cl_rms_norm_mul_rows(ggml_backend_t backend, const ggml_tensor * rms_norm_tensor, const ggml_tensor * mul_tensor) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_kernel kernel = backend_ctx->kernel_rms_norm_mul_rows;
    if (kernel == nullptr || backend_ctx->disable_norm_rows || backend_ctx->disable_fusion) {
        return false;
    }

    const ggml_tensor * src0 = rms_norm_tensor->src[0];
    const ggml_tensor * src1 = mul_tensor->src[0] == rms_norm_tensor ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * dst  = mul_tensor;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];
    const int sgs  = ggml_cl_attn_sgs(backend_ctx);
    const int n4   = ne00/4;

    // nth of ggml_opencl_op_rms_norm_fused
    const int max_wg_old = (int)backend_ctx->get_kernel_workgroup_size(backend_ctx->rms_norm.kernel_rms_norm_mul);
    int nth_old = sgs;
    while (nth_old < ne00 && nth_old < max_wg_old) {
        nth_old *= 2;
    }
    nth_old = MIN(MIN(nth_old, max_wg_old), MIN(ne00, sgs*sgs));

    // one float4 per lane and whole subgroups in both launches
    const int nth = CEIL_DIV(n4, sgs)*sgs;
    if (ne00 % 4 != 0 || n4 == 0 || nth_old % sgs != 0 || n4 > nth_old) {
        return false;
    }
    // [ne00, heads, tokens] with several tokens: the launches of a single token stay as they were measured
    if (ne02*ne03 == 1 && !backend_ctx->attn_single_token) {
        return false;
    }

    const int max_wg = MIN((int)backend_ctx->get_kernel_workgroup_size(kernel), sgs*sgs);
    int rows = MIN(max_wg/nth, ne01);
    while (rows > 1 && ne01 % rows != 0) {
        rows--;
    }
    if (rows < 2 || (size_t)rows*sgs*sizeof(float) > backend_ctx->local_mem_size) {
        return false;
    }

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    const int      ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const cl_ulong nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    const cl_ulong nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    float eps;
    memcpy(&eps, rms_norm_tensor->op_params, sizeof(float));

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(float),    &eps));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &nth));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &sgs));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(float)*sgs*rows, NULL));

    size_t global_work_size[] = { (size_t)(ne01/rows)*rows*nth, (size_t)ne02, (size_t)ne03 };
    size_t local_work_size[]  = { (size_t)rows*nth, 1, 1 };

    ggml_cl_attn_debug(backend_ctx, 0, "rms_norm_mul rows", dst);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

// The chain RMS_NORM, MUL by a [ne00] weight and ROPE at nodes i, i+1, i+2, as kernel_qk_norm_rope_f32 takes it.
// When the rotated values go only to a SET_ROWS into an f16 tensor (the K cache), the kernel writes those rows and the
// SET_ROWS node (i+4) is done too.
struct ggml_cl_norm_rope {
    const ggml_tensor * x, * w, * pos, * rope, * set_rows;
    int ne00, ne01, ne02, ne03;
    int n_ctx_orig, neox;
    float eps, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    cl_ulong offset_x, offset_w, offset_p, offset_d;
};

// Fills c for node i. Returns false when the nodes do not fit the kernel.
static bool ggml_cl_norm_rope_at(const ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int i, ggml_cl_norm_rope & c) {
    if (!ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE })) {
        return false;
    }

    const ggml_tensor * rms  = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i+1];
    const ggml_tensor * rope = cgraph->nodes[i+2];
    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * w    = mul->src[1];
    const ggml_tensor * pos  = rope->src[1];

    if (mul->src[0] != rms || rope->src[0] != mul || rope->src[2] != nullptr || w == nullptr || pos == nullptr ||
        x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
        pos->type != GGML_TYPE_I32 || !x->extra || !w->extra || !pos->extra || !rope->extra) {
        return false;
    }

    const int ne00 = x->ne[0];
    const int ne01 = x->ne[1];
    const int ne02 = x->ne[2];
    const int ne03 = x->ne[3];

    // the launches of a single token stay as they were measured
    if (ne02 == 1 && !backend_ctx->attn_single_token) {
        return false;
    }

    const int32_t * params = (const int32_t *)rope->op_params;
    const int n_dims     = params[1];
    const int mode       = params[2];
    const int n_ctx_orig = params[4];
    const int n_offs     = params[15];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   params +  5, sizeof(float));
    memcpy(&freq_scale,  params +  6, sizeof(float));
    memcpy(&ext_factor,  params +  7, sizeof(float));
    memcpy(&attn_factor, params +  8, sizeof(float));
    memcpy(&beta_fast,   params +  9, sizeof(float));
    memcpy(&beta_slow,   params + 10, sizeof(float));

    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    ggml_tensor_extra_cl * extra_x = (ggml_tensor_extra_cl *)x->extra;
    ggml_tensor_extra_cl * extra_w = (ggml_tensor_extra_cl *)w->extra;
    ggml_tensor_extra_cl * extra_p = (ggml_tensor_extra_cl *)pos->extra;
    ggml_tensor_extra_cl * extra_d = (ggml_tensor_extra_cl *)rope->extra;

    cl_ulong offset_x = extra_x->offset + x->view_offs;
    cl_ulong offset_w = extra_w->offset + w->view_offs;
    cl_ulong offset_p = extra_p->offset + pos->view_offs;
    cl_ulong offset_d = extra_d->offset + rope->view_offs;

    // the whole row is rotated, in neox pairs or in adjacent pairs, and the rows are read and written as float4
    if ((mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_NORMAL) || !ggml_rope_get_truncate(rope) ||
        n_dims != ne00 || n_offs != 0 || ne00 % 8 != 0 ||
        w->ne[0] != ne00 || ggml_nelements(w) != ne00 || w->nb[0] != sizeof(float) ||
        pos->ne[0] != ne02 || pos->nb[0] != sizeof(int32_t) ||
        x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 ||
        rope->nb[0] != sizeof(float) || rope->nb[1] % 16 != 0 || rope->nb[2] % 16 != 0 || rope->nb[3] % 16 != 0 ||
        offset_x % 16 != 0 || offset_w % 16 != 0 || offset_d % 16 != 0 || offset_p % 4 != 0) {
        return false;
    }

    // the kernel reads a row before it writes it, so dst may be src0 itself, but not a shifted copy of it
    const bool in_place = extra_x->data_device == extra_d->data_device && offset_x == offset_d &&
                          x->nb[1] == rope->nb[1] && x->nb[2] == rope->nb[2] && x->nb[3] == rope->nb[3];
    if (ggml_cl_tensors_overlap(rope, w) || ggml_cl_tensors_overlap(rope, pos)) {
        return false;
    }

    // the K chain: ROPE, VIEW as [ne00*ne01, ne02], SET_ROWS into f16 rows with one i64 index per token
    const ggml_tensor * set_rows = nullptr;
    if (!backend_ctx->disable_kv_write_fusion && backend_ctx->qk_norm_rope_rows && i + 4 < cgraph->n_nodes && ne03 == 1) {
        const ggml_tensor * view = cgraph->nodes[i+3];
        const ggml_tensor * sr   = cgraph->nodes[i+4];
        const ggml_tensor * idx  = sr->src[1];
        if ((view->op == GGML_OP_VIEW || view->op == GGML_OP_RESHAPE) && view->src[0] == rope && view->view_src == rope &&
            view->view_offs == 0 && sr->op == GGML_OP_SET_ROWS && (sr->flags & GGML_TENSOR_FLAG_COMPUTE) && sr->src[0] == view &&
            ggml_node_has_n_uses(cgraph, i + 2, 1) && ggml_node_get_use_count(cgraph, i + 3) == 1 &&
            (view->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            view->ne[0] == (int64_t)ne00*ne01 && view->ne[1] == ne02 && view->ne[2] == 1 && view->ne[3] == 1 &&
            view->nb[1] == rope->nb[2] && rope->nb[1] == ne00*sizeof(float) &&
            sr->type == GGML_TYPE_F16 && sr->extra && sr->ne[0] == view->ne[0] && sr->nb[0] == sizeof(ggml_fp16_t) &&
            sr->nb[1] % 16 == 0 && sr->ne[2] == 1 && sr->ne[3] == 1 &&
            idx != nullptr && idx->type == GGML_TYPE_I64 && idx->extra && idx->ne[0] == ne02 && ggml_nelements(idx) == ne02 &&
            idx->nb[0] == sizeof(int64_t) &&
            !ggml_cl_tensors_overlap(sr, x) && !ggml_cl_tensors_overlap(sr, w) && !ggml_cl_tensors_overlap(sr, pos) &&
            !ggml_cl_tensors_overlap(sr, idx)) {
            const ggml_tensor_extra_cl * extra_s = (const ggml_tensor_extra_cl *)sr->extra;
            const ggml_tensor_extra_cl * extra_i = (const ggml_tensor_extra_cl *)idx->extra;
            if ((extra_s->offset + sr->view_offs) % 16 == 0 && (extra_i->offset + idx->view_offs) % 8 == 0) {
                set_rows = sr;
            }
        }
    }
    if (set_rows == nullptr && !in_place && ggml_cl_tensors_overlap(rope, x)) {
        return false;
    }

    c = { x, w, pos, rope, set_rows, ne00, ne01, ne02, ne03, n_ctx_orig, mode == GGML_ROPE_TYPE_NEOX,
          eps, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, offset_x, offset_w, offset_p, offset_d };
    return true;
}

// Lanes per row and rows per work-group as in ggml_cl_rms_norm_mul_rows; rows also divides ne01_b (the K rows of the
// launch of Q and K). Returns false when a row does not fit a work-group.
static bool ggml_cl_norm_rope_wg(const ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, int ne00, int ne01, int ne01_b,
                                 int & nth, int & rows) {
    const int sgs = ggml_cl_attn_sgs(backend_ctx);
    nth = CEIL_DIV(ne00/4, sgs)*sgs;
    const int max_wg = MIN((int)backend_ctx->get_kernel_workgroup_size(kernel), sgs*sgs);
    if (nth > max_wg) {
        return false;
    }
    rows = MIN(max_wg/nth, ne01);
    while (rows > 1 && (ne01 % rows != 0 || ne01_b % rows != 0)) {
        rows--;
    }
    return ((size_t)rows*sgs + ne00)*sizeof(float) <= backend_ctx->local_mem_size;
}

// The chain of ggml_cl_norm_rope_at at node i as one kernel (kernel_qk_norm_rope_f32). Returns false when something
// does not fit; the nodes then run one by one.
static bool ggml_cl_qk_norm_rope(ggml_backend_t backend, const ggml_cgraph * cgraph, int i, std::vector<bool> & skip) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_kernel kernel = backend_ctx->kernel_qk_norm_rope_f32;
    ggml_cl_norm_rope c;
    if (kernel == nullptr || backend_ctx->disable_qkv_post_fusion || backend_ctx->disable_qk_norm_rope ||
        !ggml_cl_norm_rope_at(backend_ctx, cgraph, i, c)) {
        return false;
    }

    int nth, rows;
    if (!ggml_cl_norm_rope_wg(backend_ctx, kernel, c.ne00, c.ne01, c.ne01, nth, rows)) {
        return false;
    }
    const int sgs     = ggml_cl_attn_sgs(backend_ctx);
    const int dst_f16 = c.set_rows != nullptr;

    const ggml_tensor_extra_cl * extra_x = (const ggml_tensor_extra_cl *)c.x->extra;
    const ggml_tensor_extra_cl * extra_w = (const ggml_tensor_extra_cl *)c.w->extra;
    const ggml_tensor_extra_cl * extra_p = (const ggml_tensor_extra_cl *)c.pos->extra;
    const ggml_tensor_extra_cl * extra_d = (const ggml_tensor_extra_cl *)c.rope->extra;

    cl_mem   mem_d    = extra_d->data_device;
    cl_ulong offset_d = c.offset_d;
    cl_mem   mem_i    = extra_x->data_device;
    cl_ulong off_i    = 0;
    cl_ulong nb01     = c.x->nb[1],    nb02 = c.x->nb[2],    nb03 = c.x->nb[3];
    cl_ulong nb1      = c.rope->nb[1], nb2  = c.rope->nb[2], nb3  = c.rope->nb[3];
    if (c.set_rows != nullptr) {
        const ggml_tensor * idx = c.set_rows->src[1];
        const ggml_tensor_extra_cl * extra_s = (const ggml_tensor_extra_cl *)c.set_rows->extra;
        const ggml_tensor_extra_cl * extra_i = (const ggml_tensor_extra_cl *)idx->extra;
        mem_d    = extra_s->data_device;
        offset_d = extra_s->offset + c.set_rows->view_offs;
        mem_i    = extra_i->data_device;
        off_i    = extra_i->offset + idx->view_offs;
        nb1      = c.ne00*sizeof(ggml_fp16_t);
        nb2      = c.set_rows->nb[1];
        nb3      = 0;
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra_x->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &c.offset_x));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra_w->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &c.offset_w));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra_p->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &c.offset_p));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &mem_i));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &off_i));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &mem_d));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &offset_d));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &c.ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(float),    &c.eps));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &nth));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &sgs));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &c.n_ctx_orig));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(float),    &c.freq_base));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(float),    &c.freq_scale));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(float),    &c.ext_factor));
    CL_CHECK(clSetKernelArg(kernel, 24, sizeof(float),    &c.attn_factor));
    CL_CHECK(clSetKernelArg(kernel, 25, sizeof(float),    &c.beta_fast));
    CL_CHECK(clSetKernelArg(kernel, 26, sizeof(float),    &c.beta_slow));
    CL_CHECK(clSetKernelArg(kernel, 27, sizeof(int),      &c.neox));
    CL_CHECK(clSetKernelArg(kernel, 28, sizeof(int),      &dst_f16));
    CL_CHECK(clSetKernelArg(kernel, 29, sizeof(float)*sgs*rows, NULL));
    CL_CHECK(clSetKernelArg(kernel, 30, sizeof(float)*c.ne00,   NULL));

    size_t global_work_size[] = { (size_t)(c.ne01/rows)*rows*nth, (size_t)c.ne02, (size_t)c.ne03 };
    size_t local_work_size[]  = { (size_t)rows*nth, 1, 1 };

    ggml_cl_attn_debug(backend_ctx, c.set_rows ? 2 : 1, c.set_rows ? "norm + rope + f16 cache rows" : "norm + rope", c.rope);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, c.rope);

    skip[i+1] = true;
    skip[i+2] = true;
    if (c.set_rows != nullptr) {
        skip[i+4] = true;
    }
    return true;
}

// the next node after node i that is not a view, within 8 nodes; -1 if there is none
static int ggml_cl_next_compute_node(const ggml_cgraph * cgraph, int i) {
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 8; j++) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE &&
            t->op != GGML_OP_NONE) {
            return j;
        }
    }
    return -1;
}

// One token: the Q chain at node i (norm + rope), the K chain right after it (norm + rope + f16 cache row) and the SET_ROWS
// of V into its f16 cache right after that, with only views between them, as one kernel (kernel_qkv_norm_rope_f32). Q and
// K are computed as by ggml_cl_qk_norm_rope and V converted as by kernel_set_rows_f16_i64, so the values do not change.
// Every input of the three is computed before node i, as only views lie between them.
static bool ggml_cl_qkv_norm_rope(ggml_backend_t backend, const ggml_cgraph * cgraph, int i, std::vector<bool> & skip) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    cl_kernel kernel = backend_ctx->kernel_qkv_norm_rope_f32;
    ggml_cl_norm_rope q, k;
    if (kernel == nullptr || backend_ctx->disable_qkv_post_fusion || backend_ctx->disable_qk_norm_rope ||
        backend_ctx->disable_kv_write_fusion || backend_ctx->disable_qkv_norm_rope ||
        !ggml_cl_norm_rope_at(backend_ctx, cgraph, i, q) || q.set_rows != nullptr || q.ne02 != 1 || q.ne03 != 1) {
        return false;
    }
    const int j = ggml_cl_next_compute_node(cgraph, i + 2);
    if (j < 0 || !ggml_cl_norm_rope_at(backend_ctx, cgraph, j, k) || k.set_rows == nullptr || k.ne02 != 1 ||
        k.ne00 != q.ne00 || k.pos != q.pos || k.neox != q.neox || k.n_ctx_orig != q.n_ctx_orig || k.eps != q.eps ||
        k.freq_base != q.freq_base || k.freq_scale != q.freq_scale || k.ext_factor != q.ext_factor ||
        k.attn_factor != q.attn_factor || k.beta_fast != q.beta_fast || k.beta_slow != q.beta_slow) {
        return false;
    }
    // the V row: f32 [n, 1] into row idx[0] of an f16 tensor
    const int m = ggml_cl_next_compute_node(cgraph, j + 4);
    if (m < 0) {
        return false;
    }
    const ggml_tensor * vs   = cgraph->nodes[m];
    const ggml_tensor * v    = vs->src[0];
    const ggml_tensor * vidx = vs->src[1];
    if (vs->op != GGML_OP_SET_ROWS || (vs->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || vs->type != GGML_TYPE_F16 || !vs->extra ||
        v == nullptr || vidx == nullptr || v->type != GGML_TYPE_F32 || !v->extra || vidx->type != GGML_TYPE_I64 || !vidx->extra ||
        v->ne[1] != 1 || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(float) || v->ne[0] % 4 != 0 ||
        ggml_nelements(vidx) != 1 || vs->ne[0] != v->ne[0] || vs->nb[0] != sizeof(ggml_fp16_t) || vs->ne[2] != 1 || vs->ne[3] != 1) {
        return false;
    }
    const ggml_tensor_extra_cl * extra_v  = (const ggml_tensor_extra_cl *)v->extra;
    const ggml_tensor_extra_cl * extra_vs = (const ggml_tensor_extra_cl *)vs->extra;
    const ggml_tensor_extra_cl * extra_vi = (const ggml_tensor_extra_cl *)vidx->extra;
    cl_ulong off_v  = extra_v->offset + v->view_offs;
    cl_ulong off_dv = extra_vs->offset + vs->view_offs;
    cl_ulong off_iv = extra_vi->offset + vidx->view_offs;
    cl_ulong nb1_v  = vs->nb[1];
    if (off_v % 4 != 0 || off_dv % 8 != 0 || nb1_v % 8 != 0 || off_iv % 8 != 0) {
        return false;
    }

    // nothing one part writes is read by another (each part's own overlaps are tested by ggml_cl_norm_rope_at)
    const ggml_tensor * ks = k.set_rows;
    const ggml_tensor * reads_q[] = { q.x, q.w, q.pos };
    const ggml_tensor * reads_k[] = { k.x, k.w, ks->src[1] };
    const ggml_tensor * reads_v[] = { v, vidx };
    for (const ggml_tensor * t : reads_k) {
        if (ggml_cl_tensors_overlap(q.rope, t) || ggml_cl_tensors_overlap(vs, t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : reads_v) {
        if (ggml_cl_tensors_overlap(q.rope, t) || ggml_cl_tensors_overlap(ks, t)) {
            return false;
        }
    }
    for (const ggml_tensor * t : reads_q) {
        if (ggml_cl_tensors_overlap(ks, t) || ggml_cl_tensors_overlap(vs, t)) {
            return false;
        }
    }
    if (ggml_cl_tensors_overlap(q.rope, ks) || ggml_cl_tensors_overlap(q.rope, vs) || ggml_cl_tensors_overlap(ks, vs)) {
        return false;
    }

    int nth, rows;
    if (!ggml_cl_norm_rope_wg(backend_ctx, kernel, q.ne00, q.ne01, k.ne01, nth, rows)) {
        return false;
    }
    const int sgs  = ggml_cl_attn_sgs(backend_ctx);
    const int gq   = q.ne01/rows;
    const int gk   = k.ne01/rows;
    const int n4_v = v->ne[0]/4;
    const int gv   = CEIL_DIV(n4_v, rows*nth);

    const ggml_tensor_extra_cl * extra_xq = (const ggml_tensor_extra_cl *)q.x->extra;
    const ggml_tensor_extra_cl * extra_wq = (const ggml_tensor_extra_cl *)q.w->extra;
    const ggml_tensor_extra_cl * extra_dq = (const ggml_tensor_extra_cl *)q.rope->extra;
    const ggml_tensor_extra_cl * extra_xk = (const ggml_tensor_extra_cl *)k.x->extra;
    const ggml_tensor_extra_cl * extra_wk = (const ggml_tensor_extra_cl *)k.w->extra;
    const ggml_tensor_extra_cl * extra_ik = (const ggml_tensor_extra_cl *)ks->src[1]->extra;
    const ggml_tensor_extra_cl * extra_dk = (const ggml_tensor_extra_cl *)ks->extra;
    const ggml_tensor_extra_cl * extra_p  = (const ggml_tensor_extra_cl *)q.pos->extra;
    cl_ulong nb01_q = q.x->nb[1];
    cl_ulong nb1_q  = q.rope->nb[1];
    cl_ulong nb01_k = k.x->nb[1];
    cl_ulong nb2_k  = ks->nb[1];
    cl_ulong off_ik = extra_ik->offset + ks->src[1]->view_offs;
    cl_ulong off_dk = extra_dk->offset + ks->view_offs;

    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_xq->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &q.offset_x));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_wq->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &q.offset_w));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_dq->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &q.offset_d));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01_q));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb1_q));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_xk->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &k.offset_x));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_wk->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &k.offset_w));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_ik->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_ik));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_dk->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_dk));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb01_k));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb2_k));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_v->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_v));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_vi->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_iv));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_vs->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off_dv));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &n4_v));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &nb1_v));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &extra_p->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &q.offset_p));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &gq));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &gk));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &q.ne00));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.eps));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &nth));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &sgs));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &q.n_ctx_orig));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.freq_base));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.freq_scale));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.ext_factor));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.attn_factor));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.beta_fast));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float),    &q.beta_slow));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(int),      &q.neox));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float)*sgs*rows, NULL));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(float)*q.ne00,   NULL));

    size_t global_work_size[] = { (size_t)(gq + gk + gv)*rows*nth, 1, 1 };
    size_t local_work_size[]  = { (size_t)rows*nth, 1, 1 };

    ggml_cl_attn_debug(backend_ctx, 7, "norm + rope of Q and K, K and V cache rows", q.rope);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, q.rope);

    skip[i+1] = true;
    skip[i+2] = true;
    skip[j]   = true;
    skip[j+1] = true;
    skip[j+2] = true;
    skip[j+4] = true;
    skip[m]   = true;
    return true;
}

// SET_ROWS of single-element f32 rows into an f16 tensor, as the transposed V cache is written (kernel_set_rows_f16_vt).
// The values per token come from the tensor the source was reshaped from; the kernels test on the device that the
// indices have the layout of that cache and read every index when they do not.
static bool ggml_cl_set_rows_vt(ggml_backend_t backend, const ggml_tensor * node) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * idx  = node->src[1];
    if (backend_ctx->kernel_set_rows_f16_vt == nullptr || backend_ctx->kernel_set_rows_vt_check == nullptr ||
        backend_ctx->disable_qkv_post_fusion || backend_ctx->disable_kv_write_fusion ||
        (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || src0 == nullptr || idx == nullptr ||
        node->type != GGML_TYPE_F16 || src0->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I64 ||
        !node->extra || !src0->extra || !idx->extra ||
        src0->ne[0] != 1 || src0->ne[2] != 1 || src0->ne[3] != 1 || src0->nb[1] != sizeof(float) ||
        idx->ne[0] != src0->ne[1] || ggml_nelements(idx) != src0->ne[1] || idx->nb[0] != sizeof(int64_t) ||
        node->ne[0] != 1 || node->ne[2] != 1 || node->ne[3] != 1 || node->nb[1] != sizeof(ggml_fp16_t)) {
        return false;
    }

    const ggml_tensor * p = src0;
    while ((p->op == GGML_OP_RESHAPE || p->op == GGML_OP_VIEW) && p->src[0] != nullptr) {
        p = p->src[0];
    }
    const int64_t n  = p->ne[0];
    const int64_t nt = p->ne[1];
    if (p->ne[2] != 1 || p->ne[3] != 1 || n*nt != src0->ne[1] || n < 32 || n % 16 != 0 || nt < 16 ||
        n > INT32_MAX/64 || nt > INT32_MAX/64 ||
        (16*16*sizeof(float) + 16*sizeof(int64_t)) > backend_ctx->local_mem_size) {
        return false;
    }

    const ggml_tensor_extra_cl * extra0 = (const ggml_tensor_extra_cl *)src0->extra;
    const ggml_tensor_extra_cl * extra1 = (const ggml_tensor_extra_cl *)idx->extra;
    const ggml_tensor_extra_cl * extrad = (const ggml_tensor_extra_cl *)node->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + idx->view_offs;
    cl_ulong offsetd = extrad->offset + node->view_offs;
    if (offset0 % 16 != 0 || offset1 % 8 != 0 || offsetd % 8 != 0 ||
        ggml_cl_tensors_overlap(node, src0) || ggml_cl_tensors_overlap(node, idx)) {
        return false;
    }

    const int n_i  = (int)n;
    const int nt_i = (int)nt;

    backend_ctx->vt_ok.allocate(backend_ctx->context, 16);

    // one test per graph for an index tensor that no node writes
    if (backend_ctx->vt_ok_idx != idx || backend_ctx->vt_ok_n != n_i) {
        const cl_int one = 1;
        CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->vt_ok.buffer, &one, sizeof(one), 0, sizeof(one), 0, NULL, NULL));

        cl_kernel check = backend_ctx->kernel_set_rows_vt_check;
        CL_CHECK(clSetKernelArg(check, 0, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(check, 1, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(check, 2, sizeof(cl_mem),   &backend_ctx->vt_ok.buffer));
        CL_CHECK(clSetKernelArg(check, 3, sizeof(int),      &n_i));
        CL_CHECK(clSetKernelArg(check, 4, sizeof(int),      &nt_i));

        size_t global_work_size[] = { (size_t)CEIL_DIV(n_i/16, 16)*16, (size_t)CEIL_DIV(nt_i, 4)*4 };
        size_t local_work_size[]  = { 16, 4 };
        backend_ctx->enqueue_ndrange_kernel(check, 2, global_work_size, local_work_size, node);

        backend_ctx->vt_ok_idx = idx->op == GGML_OP_NONE ? idx : nullptr;
        backend_ctx->vt_ok_n   = n_i;
    }

    cl_kernel kernel = backend_ctx->kernel_set_rows_f16_vt;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &backend_ctx->vt_ok.buffer));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &n_i));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &nt_i));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(float)*16*16,   NULL));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int64_t)*16,    NULL));

    size_t global_work_size[] = { (size_t)(n_i/16)*64, (size_t)CEIL_DIV(nt_i, 16) };
    size_t local_work_size[]  = { 64, 1 };

    ggml_cl_attn_debug(backend_ctx, 3, "f16 cache values, 16x16 tiles", node);
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, node);
    return true;
}

// The conditions under which ggml_cl_mul_mat gives a MUL_MAT to kernel_mul_mm_f16_f32_mma.
static bool ggml_cl_attn_mma_ok(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * node) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // these builds try the kernels for the Adreno layouts first
    GGML_UNUSED(backend_ctx);
    GGML_UNUSED(node);
    return false;
#else
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    if (backend_ctx->kernel_mul_mm_f16_f32_mma == nullptr || node->op != GGML_OP_MUL_MAT ||
        (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->src[2] != nullptr || node->src[3] != nullptr ||
        src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        !src0->extra || !src1->extra || !node->extra || ggml_cl_mul_mat_can_use_fwht(backend_ctx, node)) {
        return false;
    }
    static const char * mm_narrow_n_env = getenv("GGML_OPENCL_MM_NARROW_N");
    const int64_t ne11 = src1->ne[1];
    const bool use_narrow_n = (mm_narrow_n_env == nullptr || mm_narrow_n_env[0] != '0') && ne11 >= 2 && ne11 <= 8;
    return src0->ne[0] == src1->ne[0] && src0->ne[0] % 16 == 0 && ne11 > 1 && !use_narrow_n &&
           ggml_nelements(node) > 0 && ggml_is_contiguous(node);
#endif
}

// Row and batch strides, in elements of esize bytes, to read t in place with kernel_mul_mm_f16_f32_mma: contiguous
// rows, strides and offset that are multiples of 16 bytes, and element offsets that fit an int.
static bool ggml_cl_attn_mma_strides(const ggml_tensor * t, size_t esize, int * stride, int * batch_stride) {
    const ggml_tensor_extra_cl * extra = (const ggml_tensor_extra_cl *)t->extra;
    if (t->nb[0] != esize || t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || (extra->offset + t->view_offs) % 16 != 0 ||
        (t->ne[3] != 1 && t->nb[3] != t->ne[2]*t->nb[2])) {
        return false;
    }
    const uint64_t last = ((uint64_t)(t->ne[1] - 1)*t->nb[1] + (uint64_t)(t->ne[2]*t->ne[3] - 1)*t->nb[2])/esize + t->ne[0];
    if (last > INT32_MAX) {
        return false;
    }
    *stride       = (int)(t->nb[1]/esize);
    *batch_stride = (int)(t->nb[2]/esize);
    return true;
}

// The CONT of PERMUTE(0, 2, 1, 3) of the MUL_MAT at node i (the attention output, heads next to each other per token)
// whose layout kernel_mul_mm_f16_f32_mma can write in place of the layout of its own result, or nullptr. Nothing else
// may read the MUL_MAT result.
static const ggml_tensor * ggml_cl_attn_mma_cont(const ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int i) {
    if (backend_ctx->disable_attn_strided || i + 2 >= cgraph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * perm = cgraph->nodes[i+1];
    const ggml_tensor * cont = cgraph->nodes[i+2];
    if (perm->op != GGML_OP_PERMUTE || perm->src[0] != node || perm->view_src != node || perm->view_offs != 0 ||
        cont->op != GGML_OP_CONT || cont->src[0] != perm || (cont->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        cont->type != GGML_TYPE_F32 || cont->view_src != nullptr || !cont->extra || !ggml_is_contiguous(cont) ||
        !ggml_node_has_n_uses(cgraph, i, 1) || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        (perm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || node->ne[3] != 1 ||
        perm->ne[0] != node->ne[0] || perm->ne[1] != node->ne[2] || perm->ne[2] != node->ne[1] || perm->ne[3] != 1 ||
        perm->nb[0] != node->nb[0] || perm->nb[1] != node->nb[2] || perm->nb[2] != node->nb[1] ||
        ggml_nelements(cont) != ggml_nelements(node) || (uint64_t)node->ne[0]*node->ne[2] > INT32_MAX) {
        return nullptr;
    }
    const ggml_tensor_extra_cl * extra = (const ggml_tensor_extra_cl *)cont->extra;
    if ((extra->offset + cont->view_offs) % sizeof(float) != 0 || ggml_cl_tensors_overlap(cont, node)) {
        return nullptr;
    }
    return cont;
}

// kernel_mul_mm_f16_f32_mma as ggml_cl_mul_mat launches it, for a node that passed ggml_cl_attn_mma_ok, with
// - src0 and src1 read in place through their row and batch strides where ggml_cl_attn_mma_strides allows it,
//   instead of a copy to a contiguous buffer,
// - src1_f16: src1 holds f16 values at the start of its f32 rows (kernel_soft_max_4_wg_f16),
// - cont: the result in the layout of this CONT (ggml_cl_attn_mma_cont). It is written to the CONT itself, or, when
//   the allocator placed the CONT over an operand (the soft_max result is dead by then), to node, from where a linear
//   copy fills the CONT.
static void ggml_cl_attn_mma(ggml_backend_t backend, const ggml_tensor * node, const ggml_tensor * cont, bool src1_f16) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const bool direct = cont != nullptr && !backend_ctx->attn_cont_copy &&
                        !ggml_cl_tensors_overlap(cont, src0) && !ggml_cl_tensors_overlap(cont, src1);
    const ggml_tensor * out  = direct ? cont : node;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)out->extra;

    cl_mem   mem_src0 = extra0->data_device;
    cl_mem   mem_src1 = extra1->data_device;
    cl_ulong offset0  = extra0->offset + src0->view_offs;
    cl_ulong offset1  = extra1->offset + src1->view_offs;
    cl_ulong offsetd  = extrad->offset + out->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];
    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const int r2 = ne12/ne02;
    const int r3 = ne13/ne03;

    int stride_a       = ne10;
    int stride_b       = ne10;
    int stride_d       = ne01;
    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne01*ne11;

    cl_ulong nb0_cont, nb1_cont, nb2_cont, nb3_cont;

    if (!ggml_is_contiguous(src0) &&
        (backend_ctx->disable_attn_strided || !ggml_cl_attn_mma_strides(src0, sizeof(ggml_fp16_t), &stride_a, &batch_stride_a))) {
        backend_ctx->prealloc_src0.allocate(backend_ctx->context, ggml_nbytes(src0));
        ggml_cl_copy_to_contiguous(backend, src0, backend_ctx->prealloc_src0.buffer, nb0_cont, nb1_cont, nb2_cont, nb3_cont);
        mem_src0 = backend_ctx->prealloc_src0.buffer;
        offset0  = 0;
    }

    if (src1_f16) {
        // ggml_cl_attn_soft_max_f16 checked the layout
        stride_b       = (int)(src1->nb[1]/sizeof(ggml_fp16_t));
        batch_stride_b = (int)(src1->nb[2]/sizeof(ggml_fp16_t));
    } else if (!ggml_is_contiguous(src1) &&
        (backend_ctx->disable_attn_strided || !ggml_cl_attn_mma_strides(src1, sizeof(float), &stride_b, &batch_stride_b))) {
        backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer, nb0_cont, nb1_cont, nb2_cont, nb3_cont);
        mem_src1 = backend_ctx->prealloc_src1.buffer;
        offset1  = 0;
    }

    if (cont != nullptr) {
        // value r of column c in batch b goes to r + ne01*(b + ne12*c)
        stride_d       = ne01*ne12;
        batch_stride_d = ne01;
    }

    cl_kernel kernel = src1_f16 ? backend_ctx->kernel_mul_mm_f16_f16_mma : backend_ctx->kernel_mul_mm_f16_f32_mma;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &mem_src0));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &mem_src1));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &stride_a));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &stride_b));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &stride_d));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

    // one 16-wide subgroup computes 32 x 16 outputs
    size_t global_work_size[] = { (size_t)CEIL_DIV(ne01, 32)*16, (size_t)CEIL_DIV(ne11, 16*4)*4, (size_t)ne12*ne13 };
    size_t local_work_size[]  = { 16, 4, 1 };

    ggml_cl_attn_debug(backend_ctx, direct ? 5 : cont ? 6 : 4,
                       direct ? (src1_f16 ? "matmul in place, f16 src1, into the CONT" : "matmul in place, into the CONT") :
                       cont   ? (src1_f16 ? "matmul in place, f16 src1, CONT layout + linear copy" : "matmul in place, CONT layout + linear copy") :
                                (src1_f16 ? "matmul in place, f16 src1" : "matmul in place"), node);
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, node);

    if (cont != nullptr && !direct) {
        // node holds the values in the order of the CONT
        ggml_tensor staged = *cont;
        staged.extra     = node->extra;
        staged.view_src  = nullptr;
        staged.view_offs = node->view_offs;
        ggml_cl_cpy(backend, &staged, cont, nullptr);
    }
}

// MUL_MAT at node i for kernel_mul_mm_f16_f32_mma, with its operands in place and the following CONT written directly.
static bool ggml_cl_attn_mul_mat(ggml_backend_t backend, const ggml_cgraph * cgraph, int i, std::vector<bool> & skip) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    const ggml_tensor * node = cgraph->nodes[i];
    if (backend_ctx->disable_attn_strided || !ggml_cl_attn_mma_ok(backend_ctx, node)) {
        return false;
    }
    const ggml_tensor * cont = ggml_cl_attn_mma_cont(backend_ctx, cgraph, i);
    ggml_cl_attn_mma(backend, node, cont, false);
    if (cont != nullptr) {
        skip[i+2] = true;
    }
    return true;
}

// SOFT_MAX at node i whose only reader is the MUL_MAT at node i+1, for kernel_mul_mm_f16_f32_mma: that kernel rounds the
// probabilities to f16, so the soft_max stores them as f16 (kernel_soft_max_4_wg_f16, half the bytes written and read).
static bool ggml_cl_attn_soft_max_f16(ggml_backend_t backend, const ggml_cgraph * cgraph, int i, std::vector<bool> & skip) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    if (backend_ctx->disable_soft_max_f16 || backend_ctx->kernel_soft_max_4_wg_f16 == nullptr ||
        backend_ctx->kernel_mul_mm_f16_f16_mma == nullptr || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * sm = cgraph->nodes[i];
    const ggml_tensor * kqv = cgraph->nodes[i+1];
    if ((sm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || kqv->op != GGML_OP_MUL_MAT || kqv->src[1] != sm || kqv->src[0] == sm ||
        !ggml_node_has_n_uses(cgraph, i, 1) || sm->type != GGML_TYPE_F32 || !sm->extra || !ggml_is_contiguous(sm) ||
        sm->nb[1] % 16 != 0 || !ggml_cl_attn_mma_ok(backend_ctx, kqv)) {
        return false;
    }
    const ggml_tensor_extra_cl * extra = (const ggml_tensor_extra_cl *)sm->extra;
    if ((extra->offset + sm->view_offs) % 16 != 0 || (uint64_t)ggml_nbytes(sm)/sizeof(ggml_fp16_t) > INT32_MAX) {
        return false;
    }

    // ggml_cl_soft_max clears the request when it runs the f16 kernel; otherwise the row is f32 as always
    backend_ctx->soft_max_f16_dst = sm;
    ggml_cl_soft_max(backend, sm->src[0], sm->src[1], sm);
    const bool f16 = backend_ctx->soft_max_f16_dst == nullptr;
    backend_ctx->soft_max_f16_dst = nullptr;

    if (!f16 && backend_ctx->disable_attn_strided) {
        return true;
    }
    const ggml_tensor * cont = ggml_cl_attn_mma_cont(backend_ctx, cgraph, i + 1);
    ggml_cl_attn_mma(backend, kqv, cont, f16);
    skip[i+1] = true;
    if (cont != nullptr) {
        skip[i+3] = true;
    }
    return true;
}

// The prompt attention paths above for node i. Returns true when the node needs nothing more: it ran here or as a part
// of an earlier node.
bool ggml_cl_attn_prompt_node(ggml_backend_t backend, ggml_cgraph * cgraph, int i, std::vector<bool> & skip) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    if (skip[i]) {
        return true;
    }
    if (backend_ctx->disable_fusion) {
        return false;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM: return ggml_cl_qkv_norm_rope(backend, cgraph, i, skip) || ggml_cl_qk_norm_rope(backend, cgraph, i, skip);
        case GGML_OP_SET_ROWS: return ggml_cl_set_rows_vt(backend, cgraph->nodes[i]);
        case GGML_OP_SOFT_MAX: return ggml_cl_attn_soft_max_f16(backend, cgraph, i, skip);
        case GGML_OP_MUL_MAT:  return ggml_cl_attn_mul_mat(backend, cgraph, i, skip);
        default:               return false;
    }
}

// Self-check of the paths above: each runs on a small problem with the path off and on, and the two results must be
// equal bit for bit (norm + rope in one kernel: equal to rounding). A path that fails is disabled.
static bool ggml_cl_check_run(ggml_backend_t backend, ggml_cgraph * gf, const std::vector<ggml_tensor *> & zero,
                              const std::vector<ggml_tensor *> & outs, std::vector<std::vector<uint8_t>> & res) {
    for (ggml_tensor * t : zero) {
        const std::vector<uint8_t> z(ggml_nbytes(t), 0);
        ggml_backend_tensor_set(t, z.data(), 0, z.size());
    }
    res.clear();
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    for (const ggml_tensor * t : outs) {
        res.emplace_back(ggml_nbytes(t));
        ggml_backend_tensor_get(t, res.back().data(), 0, res.back().size());
    }
    return true;
}

static double ggml_cl_check_nmse_f32(const std::vector<uint8_t> & x, const std::vector<uint8_t> & ref) {
    std::vector<float>  xf(x.size()/sizeof(float));
    std::vector<float>  rf(ref.size()/sizeof(float));
    memcpy(xf.data(), x.data(), xf.size()*sizeof(float));
    memcpy(rf.data(), ref.data(), rf.size()*sizeof(float));
    return ggml_cl_check_nmse(xf, std::vector<double>(rf.begin(), rf.end()));
}

// GGML_OPENCL_ATTN_DEBUG: how far two f32 results are apart, in units in the last place
static void ggml_cl_check_ulp_f32(const char * what, const std::vector<uint8_t> & x, const std::vector<uint8_t> & ref, size_t row) {
    size_t n_diff = 0, n_rows = 0, n_rows_same = 0;
    int64_t max_ulp = 0;
    for (size_t i = 0; i + row*sizeof(float) <= x.size(); i += row*sizeof(float)) {
        bool same = true;
        for (size_t j = 0; j < row; j++) {
            int32_t u, v;
            memcpy(&u, x.data()   + i + j*sizeof(float), sizeof(u));
            memcpy(&v, ref.data() + i + j*sizeof(float), sizeof(v));
            if (u != v) {
                same = false;
                n_diff++;
                max_ulp = std::max<int64_t>(max_ulp, std::llabs((int64_t)u - (int64_t)v));
            }
        }
        n_rows++;
        n_rows_same += same;
    }
    fprintf(stderr, "ggml_opencl: attn: %s: %zu of %zu values differ, at most %lld ulp, %zu of %zu rows equal\n", what, n_diff,
            x.size()/sizeof(float), (long long)max_ulp, n_rows_same, n_rows);
}

void ggml_cl_self_check_attn(ggml_backend_t backend) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    if (backend_ctx->disable_fusion) {
        return;
    }
    const char * dev = backend_ctx->device_name.c_str();
    std::vector<std::vector<uint8_t>> a, b, c;

    // rms_norm + mul with several rows per work-group
    if (backend_ctx->kernel_rms_norm_mul_rows != nullptr) {
        ggml_init_params params = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 16, 5);
        ggml_tensor * w1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * x2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 6, 3);
        ggml_tensor * w2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * y1 = ggml_mul(ctx, ggml_rms_norm(ctx, x1, 1e-6f), w1);
        ggml_tensor * y2 = ggml_mul(ctx, ggml_rms_norm(ctx, x2, 1e-6f), w2);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, y2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ok = false;
        if (buf) {
            ggml_cl_check_fill(x1, 21, 3.0f);
            ggml_cl_check_fill(w1, 22, 1.0f);
            ggml_cl_check_fill(x2, 23, 0.02f);
            ggml_cl_check_fill(w2, 24, 1.0f);
            backend_ctx->disable_norm_rows = true;
            ok = ggml_cl_check_run(backend, gf, {}, { y1, y2 }, a);
            backend_ctx->disable_norm_rows = false;
            ok = ok && ggml_cl_check_run(backend, gf, {}, { y1, y2 }, b) && a == b;
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!ok) {
            GGML_CL_FAIL("ggml_opencl: rms_norm with several rows per work-group failed its self-check on %s, disabled\n", dev);
            backend_ctx->kernel_rms_norm_mul_rows = nullptr;
        }
    }

    // a q4_0 GEMV, the residual add and the RMS_NORM + MUL of the sum in one launch: rows of 1024 (one float4 per work-item of
    // kernel_rms_norm_mul), 2048 (two) and 640 (work-items without a float4); three launches in a row reuse the counter.
    // The normed row is a graph output, so the reference is kernel_rms_norm_mul and not the norm + mul + add fusion,
    // which would not write it.
    if (backend_ctx->kernel_mul_mat_q4_0_f32_sg16_add_norm != nullptr && !backend_ctx->disable_gemv_norm) {
        ggml_init_params params = { 48*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        const int nrs[3] = { 1024, 2048, 640 };
        const int ks[3]  = { 256, 128, 64 };
        std::vector<ggml_tensor *> fill, outs;
        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (int c = 0; c < 3; c++) {
            ggml_tensor * x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ks[c]);
            ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, ks[c], nrs[c]);
            ggml_tensor * r  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nrs[c]);
            ggml_tensor * wn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nrs[c]);
            ggml_tensor * sum = ggml_add(ctx, ggml_mul_mat(ctx, wq, x), r);
            ggml_tensor * y   = ggml_mul(ctx, ggml_rms_norm(ctx, sum, 1e-6f), wn);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, ggml_add(ctx, sum, y));
            fill.insert(fill.end(), { x, wq, r, wn });
            outs.insert(outs.end(), { sum, y });
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ok = false;
        if (buf) {
            for (size_t j = 0; j < fill.size(); j++) {
                ggml_cl_check_fill(fill[j], 51 + (uint32_t)j, j % 4 == 2 ? 4.0f : 1.0f);
            }
            backend_ctx->disable_gemv_norm = true;
            ok = ggml_cl_check_run(backend, gf, outs, outs, a);
            backend_ctx->disable_gemv_norm = false;
            ok = ok && ggml_cl_check_run(backend, gf, outs, outs, b) && a == b;
            if (backend_ctx->attn_debug && a.size() == b.size()) {
                for (size_t j = 0; j < a.size(); j++) {
                    ggml_cl_check_ulp_f32(j % 2 ? "GEMV + add + norm: norm" : "GEMV + add + norm: sum", b[j], a[j], nrs[j/2]);
                }
            }
            ok = ok && ggml_cl_check_run(backend, gf, outs, outs, b) && a == b;
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!ok) {
            GGML_CL_FAIL("ggml_opencl: GEMV + add + rms_norm in one launch failed its self-check on %s, disabled\n", dev);
            backend_ctx->disable_gemv_norm = true;
        }
    }

    // norm + rope in one kernel, f16 cache rows from it, and the values of the transposed cache
    if (backend_ctx->kernel_qk_norm_rope_f32 != nullptr || backend_ctx->kernel_set_rows_f16_vt != nullptr) {
        const int D = 128, H = 4, T = 20, n = 32, kv = 32;
        ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * xq   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor * xk   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor * xn   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 6, T);
        ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * wn   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 96);
        ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_tensor * kc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D*H, kv);
        ggml_tensor * kidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
        ggml_tensor * v    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * vc1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, n*kv);
        ggml_tensor * vc2  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, n*kv);
        ggml_tensor * vi1  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n*T);
        ggml_tensor * vi2  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n*T);

        ggml_tensor * q  = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, xq, 1e-6f), w), pos, nullptr,
                                         D, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k  = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, xk, 1e-6f), w), pos, nullptr,
                                         D, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * qn = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, xn, 1e-6f), wn), pos, nullptr,
                                         96, GGML_ROPE_TYPE_NORMAL, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * ks = ggml_set_rows(ctx, kc, ggml_view_2d(ctx, k, D*H, T, k->nb[2], 0), kidx);
        ggml_tensor * v1 = ggml_set_rows(ctx, vc1, ggml_reshape_2d(ctx, v, 1, n*T), vi1);
        ggml_tensor * v2 = ggml_set_rows(ctx, vc2, ggml_reshape_2d(ctx, v, 1, n*T), vi2);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, ks);
        ggml_build_forward_expand(gf, qn);
        ggml_build_forward_expand(gf, v1);
        ggml_build_forward_expand(gf, v2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ok_qk = false, ok_rows = false, ok_vt = false;
        if (buf) {
            ggml_cl_check_fill(xq, 31, 2.0f);
            ggml_cl_check_fill(xk, 32, 0.5f);
            ggml_cl_check_fill(xn, 33, 1.0f);
            ggml_cl_check_fill(w,  34, 4.0f);
            ggml_cl_check_fill(wn, 35, 1.0f);
            ggml_cl_check_fill(v,  36, 8.0f);
            // values that round to inf, to the largest f16, to a subnormal f16 and to zero
            const float special[] = { 1.0e5f, -1.0e5f, 65519.0f, 6.0e-6f, -3.0e-7f, 1.0e-9f };
            ggml_backend_tensor_set(v, special, 5*sizeof(float), sizeof(special));
            ggml_backend_tensor_set(v, special, (13*n + 5)*sizeof(float), sizeof(special));

            std::vector<int32_t> p(T);
            std::vector<int64_t> ki(T), i1((size_t)n*T), i2((size_t)n*T);
            for (int t = 0; t < T; t++) {
                p[t]  = 3 + 7*t;
                ki[t] = (5*t + 3) % kv;
                for (int j = 0; j < n; j++) {
                    // rows of the transposed cache, with a gap after 10 tokens; and indices without that layout
                    i1[(size_t)t*n + j] = (int64_t)j*kv + (t < 10 ? t + 4 : t + 6);
                    i2[(size_t)t*n + j] = (int64_t)(((size_t)t*n + j)*7 + 1) % (n*kv);
                }
            }
            ggml_backend_tensor_set(pos,  p.data(),  0, ggml_nbytes(pos));
            ggml_backend_tensor_set(kidx, ki.data(), 0, ggml_nbytes(kidx));
            ggml_backend_tensor_set(vi1,  i1.data(), 0, ggml_nbytes(vi1));
            ggml_backend_tensor_set(vi2,  i2.data(), 0, ggml_nbytes(vi2));

            const std::vector<ggml_tensor *> caches = { kc, vc1, vc2 };
            const std::vector<ggml_tensor *> outs   = { q, qn, kc, vc1, vc2 };
            const bool post = backend_ctx->disable_qkv_post_fusion;
            const bool kvw  = backend_ctx->disable_kv_write_fusion;

            // a: one kernel per node, b: norm + rope in one kernel, c: also the cache writes
            backend_ctx->disable_qkv_post_fusion = true;
            const bool ran_a = ggml_cl_check_run(backend, gf, caches, outs, a);
            backend_ctx->disable_qkv_post_fusion = false;
            backend_ctx->disable_kv_write_fusion = true;
            const bool ran_b = ggml_cl_check_run(backend, gf, caches, outs, b);
            backend_ctx->disable_kv_write_fusion = false;
            const bool ran_c = ggml_cl_check_run(backend, gf, caches, outs, c);
            backend_ctx->disable_qkv_post_fusion = post;
            backend_ctx->disable_kv_write_fusion = kvw;

            if (ran_a && ran_b && ran_c) {
                ok_qk   = ggml_cl_check_nmse_f32(b[0], a[0]) < 1e-10 && ggml_cl_check_nmse_f32(b[1], a[1]) < 1e-10 &&
                          c[0] == b[0] && c[1] == b[1];
                ok_rows = c[2] == b[2];
                if (backend_ctx->attn_debug) {
                    ggml_cl_check_ulp_f32("norm + rope (neox) in one kernel against two kernels", b[0], a[0], D);
                    ggml_cl_check_ulp_f32("norm + rope (normal) in one kernel against two kernels", b[1], a[1], 96);
                }
                ok_vt   = b[3] == a[3] && b[4] == a[4] && c[3] == a[3] && c[4] == a[4];
            }
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (backend_ctx->kernel_qk_norm_rope_f32 != nullptr && !ok_qk) {
            GGML_CL_FAIL("ggml_opencl: norm + rope in one kernel failed its self-check on %s, disabled\n", dev);
            backend_ctx->kernel_qk_norm_rope_f32 = nullptr;
        }
        if (backend_ctx->kernel_qk_norm_rope_f32 != nullptr && !ok_rows) {
            GGML_CL_FAIL("ggml_opencl: f16 cache rows from the norm + rope kernel failed their self-check on %s, disabled\n", dev);
            backend_ctx->qk_norm_rope_rows = false;
        }
        if (backend_ctx->kernel_set_rows_f16_vt != nullptr && !ok_vt) {
            GGML_CL_FAIL("ggml_opencl: set_rows in tiles failed its self-check on %s, disabled\n", dev);
            backend_ctx->kernel_set_rows_f16_vt = nullptr;
        }
    }

    // the Q, K and V of one token in one launch, against the launches one by one: equal bit for bit
    if (backend_ctx->kernel_qkv_norm_rope_f32 != nullptr) {
        const int D = 128, HQ = 4, HK = 2, kv = 8;
        ggml_init_params params = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * xq   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HQ, 1);
        ggml_tensor * xk   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, 1);
        ggml_tensor * xv   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, 1);
        ggml_tensor * wq   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * wk   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor * kc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D*HK, kv);
        ggml_tensor * vc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D*HK, kv);
        ggml_tensor * kidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        ggml_tensor * vidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);

        ggml_tensor * q  = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, xq, 1e-6f), wq), pos, nullptr,
                                         D, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k  = ggml_rope_ext(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, xk, 1e-6f), wk), pos, nullptr,
                                         D, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * ks = ggml_set_rows(ctx, kc, ggml_view_2d(ctx, k, D*HK, 1, k->nb[2], 0), kidx);
        ggml_tensor * vs = ggml_set_rows(ctx, vc, ggml_reshape_2d(ctx, xv, D*HK, 1), vidx);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, ks);
        ggml_build_forward_expand(gf, vs);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ok = false;
        if (buf) {
            ggml_cl_check_fill(xq, 41, 2.0f);
            ggml_cl_check_fill(xk, 42, 0.5f);
            ggml_cl_check_fill(xv, 43, 8.0f);
            ggml_cl_check_fill(wq, 44, 4.0f);
            ggml_cl_check_fill(wk, 45, 1.0f);
            // values that round to inf, to the largest f16, to a subnormal f16 and to zero
            const float special[] = { 1.0e5f, -1.0e5f, 65519.0f, 6.0e-6f, -3.0e-7f, 1.0e-9f };
            ggml_backend_tensor_set(xv, special, 7*sizeof(float), sizeof(special));
            const int32_t p  = 1234;
            const int64_t ki = 5, vi = 3;
            ggml_backend_tensor_set(pos,  &p,  0, sizeof(p));
            ggml_backend_tensor_set(kidx, &ki, 0, sizeof(ki));
            ggml_backend_tensor_set(vidx, &vi, 0, sizeof(vi));

            const std::vector<ggml_tensor *> caches = { kc, vc };
            const std::vector<ggml_tensor *> outs   = { q, kc, vc };
            const bool off = backend_ctx->disable_qkv_norm_rope;
            backend_ctx->disable_qkv_norm_rope = true;
            const bool ran_a = ggml_cl_check_run(backend, gf, caches, outs, a);
            backend_ctx->disable_qkv_norm_rope = false;
            const bool ran_b = ggml_cl_check_run(backend, gf, caches, outs, b);
            backend_ctx->disable_qkv_norm_rope = off;
            ok = ran_a && ran_b && a == b;
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!ok) {
            GGML_CL_FAIL("ggml_opencl: norm + rope of Q and K with the V cache row in one launch failed its self-check on %s, disabled\n", dev);
            backend_ctx->kernel_qkv_norm_rope_f32 = nullptr;
        }
    }

    // kq, soft_max, kqv and the CONT of its permutation, on a K and a transposed V cache
    if (backend_ctx->kernel_mul_mm_f16_f32_mma != nullptr && (!backend_ctx->disable_attn_strided || backend_ctx->kernel_soft_max_4_wg_f16 != nullptr)) {
        const int D = 64, H = 4, Hk = 2, T = 40, n_kv = 64, kv = 80;
        const float scale = 0.125f;
        ggml_init_params params = { 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor * kc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D*Hk, kv);
        ggml_tensor * vc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D*Hk, kv);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, T);

        const size_t hs = sizeof(ggml_fp16_t);
        ggml_tensor * qp = ggml_permute(ctx, ggml_view_4d(ctx, q, D, H, T, 1, q->nb[1], q->nb[2], q->nb[2]*T, 0), 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, ggml_view_4d(ctx, kc, D, Hk, n_kv, 1, D*hs, D*Hk*hs, D*Hk*kv*hs, 0), 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, ggml_view_4d(ctx, vc, n_kv, Hk, D, 1, kv*D*hs, kv*hs, kv*D*Hk*hs, 0), 0, 2, 1, 3);
        ggml_tensor * kq  = ggml_mul_mat(ctx, kp, qp);
        ggml_tensor * sm  = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(ctx, vp, sm);
        ggml_tensor * out = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), D*H, T);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ok_strided = false, ok_f16 = false;
        if (buf) {
            ggml_cl_check_fill(q,  41, 1.0f);
            ggml_cl_check_fill(kc, 42, 1.0f);
            ggml_cl_check_fill(vc, 43, 1.0f);
            std::vector<float> m((size_t)n_kv*T);
            for (int t = 0; t < T; t++) {
                for (int j = 0; j < n_kv; j++) {
                    m[(size_t)t*n_kv + j] = j > t + 20 ? -INFINITY : 0.0f;
                }
            }
            ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));

            const bool strided = backend_ctx->disable_attn_strided;
            const bool sm_f16  = backend_ctx->disable_soft_max_f16;

            // a: copies, b: operands in place, c: also f16 probabilities
            backend_ctx->disable_attn_strided = true;
            backend_ctx->disable_soft_max_f16 = true;
            const bool ran_a = ggml_cl_check_run(backend, gf, {}, { out }, a);
            backend_ctx->disable_attn_strided = false;
            bool ran_b = ggml_cl_check_run(backend, gf, {}, { out }, b);
            backend_ctx->attn_cont_copy = true;
            ran_b = ran_b && a == b && ggml_cl_check_run(backend, gf, {}, { out }, b);
            backend_ctx->attn_cont_copy = false;
            backend_ctx->disable_attn_strided = strided;
            backend_ctx->disable_soft_max_f16 = false;
            const bool ran_c = ggml_cl_check_run(backend, gf, {}, { out }, c);
            backend_ctx->disable_soft_max_f16 = sm_f16;

            ok_strided = ran_a && ran_b && a == b;
            ok_f16     = ran_a && ran_c && a == c;
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!backend_ctx->disable_attn_strided && !ok_strided) {
            GGML_CL_FAIL("ggml_opencl: attention matmuls on operands in place failed their self-check on %s, disabled\n", dev);
            backend_ctx->disable_attn_strided = true;
        }
        if (backend_ctx->kernel_soft_max_4_wg_f16 != nullptr && !ok_f16) {
            GGML_CL_FAIL("ggml_opencl: f16 soft_max output for the attention matmul failed its self-check on %s, disabled\n", dev);
            backend_ctx->kernel_soft_max_4_wg_f16 = nullptr;
        }
    }
}
