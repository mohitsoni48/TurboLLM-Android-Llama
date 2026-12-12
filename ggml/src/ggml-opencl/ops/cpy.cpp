#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_cpy(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // cpy
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "cpy.cl.h"
        };
#else
        const std::string kernel_src = read_file("cpy.cl");
#endif
        const bool no_cpy_pack = backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X;

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
            no_cpy_pack ? compile_opts + " -DGGML_CL_NO_CPY_PACK" : compile_opts);

        CL_CHECK((backend_ctx->cpy.kernel_cpy_f16_f16 = clCreateKernel(prog, "kernel_cpy_f16_f16", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f16_f32 = clCreateKernel(prog, "kernel_cpy_f16_f32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f16 = clCreateKernel(prog, "kernel_cpy_f32_f16", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f32 = clCreateKernel(prog, "kernel_cpy_f32_f32", &err), err));
        if (!no_cpy_pack) {
            CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f32_pack = clCreateKernel(prog, "kernel_cpy_f32_f32_pack", &err), err));
        }
        {   // optional: without it ggml_cl_cpy keeps the row-mapped kernel
            cl_int err_flat = CL_SUCCESS;
            cl_kernel k = clCreateKernel(prog, "kernel_cpy_f32_f32_flat", &err_flat);
            if (err_flat == CL_SUCCESS) {
                backend_ctx->cpy.kernel_cpy_f32_f32_flat = k;
            }
            k = clCreateKernel(prog, "kernel_cpy_u32_flat", &err_flat);
            if (err_flat == CL_SUCCESS) {
                backend_ctx->kernel_cpy_u32_flat = k;
            }
        }
        CL_CHECK((backend_ctx->cpy.kernel_cpy_i32_i32 = clCreateKernel(prog, "kernel_cpy_i32_i32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_i32_f32 = clCreateKernel(prog, "kernel_cpy_i32_f32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_i32 = clCreateKernel(prog, "kernel_cpy_f32_i32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

}

// CPY between f32 and q8_0 / q4_0, see ggml_cl_cpy_q_supported: four work-items per block. The quantized tensor is in plain
// blocks, or in the SoA layout set_tensor converts it to (a cache restored from a saved state), which SET_ROWS also writes.
static void ggml_cl_cpy_q(ggml_backend_t backend, const ggml_tensor * src, const ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const bool to_q = src->type == GGML_TYPE_F32;
    const ggml_tensor * qt = to_q ? dst : src;
    const ggml_tensor * ft = to_q ? src : dst;
    const bool q8  = qt->type == GGML_TYPE_Q8_0;
    const bool soa = q8 ? ggml_cl_is_q8_0_soa(qt) : ggml_cl_is_q4_0_soa(qt);
    cl_kernel kernel = (q8 ? backend_ctx->kernel_cpy_q8_0 : backend_ctx->kernel_cpy_q4_0)[to_q ? 0 : 1];
    GGML_ASSERT(kernel != nullptr);

    ggml_tensor_extra_cl * extraf = (ggml_tensor_extra_cl *) ft->extra;
    const cl_ulong offf = extraf->offset + ft->view_offs;
    cl_mem   p = nullptr, q = nullptr, d = nullptr;
    cl_ulong offp = 0, blk0 = 0;
    if (soa) {
        const ggml_tensor * root = qt->view_src != nullptr ? qt->view_src : qt;
        if (q8) {
            ggml_tensor_extra_cl_q8_0 * e = (ggml_tensor_extra_cl_q8_0 *) root->extra;
            q = e->q;
            d = e->d;
        } else {
            ggml_tensor_extra_cl_q4_0 * e = (ggml_tensor_extra_cl_q4_0 *) root->extra;
            q = e->q;
            d = e->d;
        }
        p    = q;
        blk0 = qt->view_offs / ggml_type_size(qt->type);
    } else {
        ggml_tensor_extra_cl * extraq = (ggml_tensor_extra_cl *) qt->extra;
        p    = extraq->data_device;
        offp = extraq->offset + qt->view_offs;
        q    = p;
        d    = p;
    }
    const cl_ulong nblk  = (cl_ulong) (ggml_nelements(qt) / ggml_blck_size(qt->type));
    const cl_int   soa_i = soa ? 1 : 0;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extraf->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offf));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &p));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offp));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &q));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &d));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &blk0));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &soa_i));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &nblk));

    // four work-items per block, in work-groups of at most CPYQ_WG (64) of them
    const size_t lsz   = MIN((size_t) 64, backend_ctx->max_workgroup_size & ~(size_t) 3);
    const size_t items = (size_t) nblk*4;
    size_t global_work_size[] = { (items + lsz - 1)/lsz*lsz, 1, 1 };
    size_t local_work_size[]  = { lsz, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, global_work_size, local_work_size, dst);
}

// CPY between a contiguous f32 tensor and a contiguous q8_0 or q4_0 tensor of as many elements, as the K-shift of a quantized
// cache does: the cache is cast to f32, rotated and copied back, and the cache cannot leave this device's buffer for a CPU copy
bool ggml_cl_cpy_q_supported(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    if (op->op != GGML_OP_CPY) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * dst = op->src[1];
    const bool to_q   = src->type == GGML_TYPE_F32 && (dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0);
    const bool from_q = dst->type == GGML_TYPE_F32 && (src->type == GGML_TYPE_Q8_0 || src->type == GGML_TYPE_Q4_0);
    if (!to_q && !from_q) {
        return false;
    }
    const ggml_tensor * qt = to_q ? dst : src;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // the Adreno kernels keep some converted tensors transposed or unshuffled: the plain blocks only (a cache is never converted)
    if (backend_ctx->gpu_family == ADRENO && (ggml_cl_is_q8_0_soa(qt) || ggml_cl_is_q4_0_soa(qt))) {
        return false;
    }
#else
    GGML_UNUSED(backend_ctx);
#endif
    return ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nelements(src) == ggml_nelements(dst) &&
           qt->ne[0] % ggml_blck_size(qt->type) == 0 && qt->view_offs % ggml_type_size(qt->type) == 0;
}

void ggml_cl_cpy(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);

    // GGML_OP_CPY happens between src0 and src1.
    // GGML_OP_DUP and GGML_OP_CONT happen between src0 and dst.
    UNUSED(dst);

    if ((src0->type == GGML_TYPE_F32 && (src1->type == GGML_TYPE_Q8_0 || src1->type == GGML_TYPE_Q4_0)) ||
        (src1->type == GGML_TYPE_F32 && (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0))) {
        ggml_cl_cpy_q(backend, src0, src1);
        return;
    }

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);

    const enum ggml_type src0t = src0->type;
    const enum ggml_type src1t = src1->type;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;

    // A contiguous f32 -> f32 copy is a linear move. The kernel below maps one workgroup to
    // each row, so a tensor with few long rows runs on a single compute unit; dispatch those
    // over the whole device instead. GGML_OPENCL_CPY_FLAT=0 restores the row-mapped path.
    static const bool cpy_flat_on = []{
        const char * e = getenv("GGML_OPENCL_CPY_FLAT");
        return !(e && e[0] == '0');
    }();
    if (cpy_flat_on && backend_ctx->cpy.kernel_cpy_f32_f32_flat != nullptr &&
        src0t == GGML_TYPE_F32 && src1t == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        ggml_nelements(src0) == ggml_nelements(src1)) {
        cl_kernel k = backend_ctx->cpy.kernel_cpy_f32_f32_flat;
        const cl_ulong nelem = (cl_ulong) ggml_nelements(src0);
        const cl_ulong n4    = nelem / 4;

        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_ulong), &nelem));
        CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &n4));

        // one work item per float4, plus one for the trailing scalars
        const size_t items = (size_t) n4 + ((nelem % 4) ? 1 : 0);
        const size_t lsz   = MIN((size_t) 64, backend_ctx->max_workgroup_size);
        size_t global_work_size[] = { ((items + lsz - 1) / lsz) * lsz, 1, 1 };
        size_t local_work_size[]  = { lsz, 1, 1 };

        backend_ctx->enqueue_ndrange_kernel(k, 1, global_work_size, local_work_size, src1);
        return;
    }

    cl_kernel kernel;

    switch (src0t) {
        case GGML_TYPE_F32:
            switch (src1t) {
                case GGML_TYPE_I32:
                    kernel = backend_ctx->cpy.kernel_cpy_f32_i32;
                    break;
                case GGML_TYPE_F16:
                    kernel = backend_ctx->cpy.kernel_cpy_f32_f16;
                    break;
                case GGML_TYPE_F32:
                    kernel = (ne00 < 32 && backend_ctx->cpy.kernel_cpy_f32_f32_pack)
                                       ? backend_ctx->cpy.kernel_cpy_f32_f32_pack
                                       : backend_ctx->cpy.kernel_cpy_f32_f32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        case GGML_TYPE_F16:
            switch (src1t) {
                case GGML_TYPE_F16:
                    kernel = backend_ctx->cpy.kernel_cpy_f16_f16;
                    break;
                case GGML_TYPE_F32:
                    kernel = backend_ctx->cpy.kernel_cpy_f16_f32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        case GGML_TYPE_I32:
            switch (src1t) {
                case GGML_TYPE_F32:
                    kernel = backend_ctx->cpy.kernel_cpy_i32_f32;
                    break;
                case GGML_TYPE_I32:
                    kernel = backend_ctx->cpy.kernel_cpy_i32_i32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        default:
            GGML_ASSERT(false && "not implemented");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));

    if (kernel == backend_ctx->cpy.kernel_cpy_f32_f32_pack) {
        const int maxwg = (int)backend_ctx->get_kernel_workgroup_size(kernel);
        const int base  = MIN(64, maxwg);
        const int tpr   = MIN(ne00, base);                 // threads per row
        const int rpw   = MAX(1, base / tpr);              // rows per workgroup
        const int lsz   = tpr * rpw;                       // <= base <= maxwg
        const int nrows = ne01*ne02*ne03;
        const int nwg   = (nrows + rpw - 1) / rpw;

        size_t global_work_size[] = {(size_t)nwg*lsz, 1, 1};
        size_t local_work_size[]  = {(size_t)lsz, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 1, global_work_size, local_work_size, src1);
    } else {
        const int nth = MIN(64, ne00);

        size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
        size_t local_work_size[] = {(size_t)nth, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, src1);
    }
}

void ggml_cl_dup(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cl_cpy(backend, src0, dst, nullptr);
    GGML_UNUSED(src1);
}
