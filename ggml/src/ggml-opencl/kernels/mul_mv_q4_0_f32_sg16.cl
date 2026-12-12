// Single-token q4_0 GEMVs for the 16-wide family (Mali and other GPUs on the generic kernels), up to three on the same src1 in
// one launch (as kernel_mul_mat_q4_0_f32_8x_flat_multi). A work-group of 64 work-items computes GEMV_ROWS rows; each work-item
// takes half blocks (16 weights) along the row, so that a 1024-wide row also keeps every work-item busy, and the partial sums
// are added in the subgroup and then across the four subgroups. Weights in the flat layout: quants q (16 bytes per block,
// byte j holds weights j and j+16) and scales d.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#ifndef GEMV_ROWS
#define GEMV_ROWS 2
#endif
#define GEMV_WG 64
#define GEMV_SG 16

inline void gemv_q4_0_rows(
        global const uchar * q, global const half * d, global const float * y, global float * dst,
        const int ne00, const int ne01, const int r0, local float * part, global const float * res) {
    const int nb   = ne00 / 32;
    const int lid  = get_local_id(0);
    const int row0 = r0 * GEMV_ROWS;

    float acc[GEMV_ROWS];
    for (int r = 0; r < GEMV_ROWS; r++) {
        acc[r] = 0.0f;
    }

    for (int hb = lid; hb < 2*nb; hb += GEMV_WG) {
        const int ib = hb >> 1;
        const int h  = hb & 1;
        // weights 8h..8h+7 and 16+8h..16+8h+7 of block ib
        global const float * yb = y + ib*32 + 8*h;
        const float4 ylo0 = vload4(0, yb);
        const float4 ylo1 = vload4(1, yb);
        const float4 yhi0 = vload4(4, yb);
        const float4 yhi1 = vload4(5, yb);
        const float sumy = dot(ylo0 + ylo1 + yhi0 + yhi1, (float4)(1.0f));
        for (int r = 0; r < GEMV_ROWS; r++) {
            const int row = row0 + r;
            if (row < ne01) {
                const uint2 w = vload2(0, (global const uint *)(q + ((size_t)row*nb + ib)*16 + 8*h));
                const float4 lo0 = convert_float4(as_uchar4(w.x & 0x0F0F0F0Fu));
                const float4 lo1 = convert_float4(as_uchar4(w.y & 0x0F0F0F0Fu));
                const float4 hi0 = convert_float4(as_uchar4((w.x >> 4) & 0x0F0F0F0Fu));
                const float4 hi1 = convert_float4(as_uchar4((w.y >> 4) & 0x0F0F0F0Fu));
                const float s = dot(lo0, ylo0) + dot(lo1, ylo1) + dot(hi0, yhi0) + dot(hi1, yhi1);
                acc[r] += vload_half((size_t)row*nb + ib, d) * (s - 8.0f*sumy);
            }
        }
    }

    const int sg = lid / GEMV_SG;
    for (int r = 0; r < GEMV_ROWS; r++) {
        const float t = sub_group_reduce_add(acc[r]);
        if (get_sub_group_local_id() == 0) {
            part[sg*GEMV_ROWS + r] = t;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < GEMV_ROWS && row0 + lid < ne01) {
        float t = 0.0f;
        for (int s = 0; s < GEMV_WG/GEMV_SG; s++) {
            t += part[s*GEMV_ROWS + lid];
        }
        dst[row0 + lid] = res ? t + res[row0 + lid] : t;
    }
}

// Work-groups [0, g1) compute matrix 0, [g1, g2) matrix 1 and [g2, ...) matrix 2. With has_res, matrix 0 writes its rows plus
// those of res (a following ADD of the residual, the same float add).
__attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
kernel void kernel_mul_mat_q4_0_f32_sg16_multi(
        global uchar * q0, global half * d0, global float * dst0, ulong offsetd0, int ne01_0,
        global uchar * q1, global half * d1, global float * dst1, ulong offsetd1, int ne01_1,
        global uchar * q2, global half * d2, global float * dst2, ulong offsetd2, int ne01_2,
        global float * src1,
        ulong offset1,
        int ne00,
        int g1,
        int g2,
        global float * res,
        ulong offres,
        int has_res
) {
    local float part[(GEMV_WG/GEMV_SG)*GEMV_ROWS];
    global const float * y = (global const float *)((global char *)src1 + offset1);
    const int g = get_group_id(0);
    if (g < g1) {
        gemv_q4_0_rows(q0, d0, y, (global float *)((global char *)dst0 + offsetd0), ne00, ne01_0, g, part,
                       has_res ? (global const float *)((global char *)res + offres) : 0);
    } else if (g < g2) {
        gemv_q4_0_rows(q1, d1, y, (global float *)((global char *)dst1 + offsetd1), ne00, ne01_1, g - g1, part, 0);
    } else {
        gemv_q4_0_rows(q2, d2, y, (global float *)((global char *)dst2 + offsetd2), ne00, ne01_2, g - g2, part, 0);
    }
}

// The FFN gate and up GEMVs and the SwiGLU after them: a work-group computes the same GEMV_ROWS rows of both (one pass over
// src1, each row summed as in gemv_q4_0_rows) and writes silu(gate)*up as kernel_swiglu.
__attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
kernel void kernel_mul_mat_q4_0_f32_sg16_swiglu(
        global uchar * qg, global half * dg,
        global uchar * qu, global half * du,
        global float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01
) {
    local float part[2*(GEMV_WG/GEMV_SG)*GEMV_ROWS];
    global const float * y = (global const float *)((global char *)src1 + offset1);
    dst = (global float *)((global char *)dst + offsetd);

    const int nb   = ne00 / 32;
    const int lid  = get_local_id(0);
    const int row0 = get_group_id(0) * GEMV_ROWS;

    float ag[GEMV_ROWS];
    float au[GEMV_ROWS];
    for (int r = 0; r < GEMV_ROWS; r++) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    for (int hb = lid; hb < 2*nb; hb += GEMV_WG) {
        const int ib = hb >> 1;
        const int h  = hb & 1;
        global const float * yb = y + ib*32 + 8*h;
        const float4 ylo0 = vload4(0, yb);
        const float4 ylo1 = vload4(1, yb);
        const float4 yhi0 = vload4(4, yb);
        const float4 yhi1 = vload4(5, yb);
        const float sumy = dot(ylo0 + ylo1 + yhi0 + yhi1, (float4)(1.0f));
        for (int r = 0; r < GEMV_ROWS; r++) {
            const int row = row0 + r;
            if (row < ne01) {
                const size_t ob = ((size_t)row*nb + ib)*16 + 8*h;
                {
                    const uint2 w = vload2(0, (global const uint *)(qg + ob));
                    const float4 lo0 = convert_float4(as_uchar4(w.x & 0x0F0F0F0Fu));
                    const float4 lo1 = convert_float4(as_uchar4(w.y & 0x0F0F0F0Fu));
                    const float4 hi0 = convert_float4(as_uchar4((w.x >> 4) & 0x0F0F0F0Fu));
                    const float4 hi1 = convert_float4(as_uchar4((w.y >> 4) & 0x0F0F0F0Fu));
                    const float s = dot(lo0, ylo0) + dot(lo1, ylo1) + dot(hi0, yhi0) + dot(hi1, yhi1);
                    ag[r] += vload_half((size_t)row*nb + ib, dg) * (s - 8.0f*sumy);
                }
                {
                    const uint2 w = vload2(0, (global const uint *)(qu + ob));
                    const float4 lo0 = convert_float4(as_uchar4(w.x & 0x0F0F0F0Fu));
                    const float4 lo1 = convert_float4(as_uchar4(w.y & 0x0F0F0F0Fu));
                    const float4 hi0 = convert_float4(as_uchar4((w.x >> 4) & 0x0F0F0F0Fu));
                    const float4 hi1 = convert_float4(as_uchar4((w.y >> 4) & 0x0F0F0F0Fu));
                    const float s = dot(lo0, ylo0) + dot(lo1, ylo1) + dot(hi0, yhi0) + dot(hi1, yhi1);
                    au[r] += vload_half((size_t)row*nb + ib, du) * (s - 8.0f*sumy);
                }
            }
        }
    }

    const int sg = lid / GEMV_SG;
    for (int r = 0; r < GEMV_ROWS; r++) {
        const float tg = sub_group_reduce_add(ag[r]);
        const float tu = sub_group_reduce_add(au[r]);
        if (get_sub_group_local_id() == 0) {
            part[sg*2*GEMV_ROWS + r]             = tg;
            part[sg*2*GEMV_ROWS + GEMV_ROWS + r] = tu;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < GEMV_ROWS && row0 + lid < ne01) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        for (int s = 0; s < GEMV_WG/GEMV_SG; s++) {
            x0 += part[s*2*GEMV_ROWS + lid];
            x1 += part[s*2*GEMV_ROWS + GEMV_ROWS + lid];
        }
        const float silu = x0 / (1.0f + exp(-x0));
        dst[row0 + lid] = silu*x1;
    }
}

#if defined(__opencl_c_atomic_order_acq_rel) && defined(__opencl_c_atomic_scope_device)
// One GEMV with the residual add (as kernel_mul_mat_q4_0_f32_sg16_multi with has_res) and the RMS_NORM and MUL that read
// its output x. Each work-group counts itself in cnt after its rows are written; the last one computes the norm of x as
// kernel_rms_norm_mul does with norm_nth work-items (each lane stands for the work-items lid + 64k: the same float4 sums,
// the same 16-wide subgroups, the same order) and writes y = (x * scale) * w. It sets cnt back to 0.
__attribute__((reqd_work_group_size(GEMV_WG, 1, 1)))
kernel void kernel_mul_mat_q4_0_f32_sg16_add_norm(
        global uchar * q,
        global half  * d,
        global float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        global float * res,
        ulong offres,
        global float * w,
        ulong offw,
        global float * y,
        ulong offy,
        global int * cnt,
        int ne00,
        int ne01,
        int norm_nth,
        float eps
) {
    local float part[(GEMV_WG/GEMV_SG)*GEMV_ROWS];
    local float sum[GEMV_SG];
    local int last;

    global float * x = (global float *)((global char *)dst + offsetd);
    gemv_q4_0_rows(q, d, (global const float *)((global char *)src1 + offset1), x, ne00, ne01, get_group_id(0), part,
                   (global const float *)((global char *)res + offres));

    const int lid = get_local_id(0);
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        last = atomic_fetch_add_explicit((volatile global atomic_int *)cnt, 1, memory_order_acq_rel, memory_scope_device) ==
               (int)get_num_groups(0) - 1;
    }
    work_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (!last) {
        return;
    }

    global const float4 * x4 = (global const float4 *)x;
    global const float4 * f4 = (global const float4 *)((global char *)w + offw);
    global float4 * y4 = (global float4 *)((global char *)y + offy);
    const int n4 = ne01/4;
    const int sl = get_sub_group_local_id();
    const int sg = lid / GEMV_SG;

    if (lid < GEMV_SG) {
        sum[lid] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < norm_nth/GEMV_WG; k++) {
        float s = 0.0f;
        for (int i = lid + k*GEMV_WG; i < n4; i += norm_nth) {
            s += dot(x4[i], x4[i]);
        }
        s = sub_group_reduce_add(s);
        if (sl == 0) {
            sum[k*(GEMV_WG/GEMV_SG) + sg] = s;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float sumf = sub_group_reduce_add(sum[sl]);

    const float mean  = sumf / ne01;
    const float scale = 1.0f/sqrt(mean + eps);
    for (int i = lid; i < n4; i += GEMV_WG) {
        y4[i] = (x4[i] * scale) * f4[i];
    }
    if (lid == 0) {
        atomic_store_explicit((volatile global atomic_int *)cnt, 0, memory_order_relaxed, memory_scope_device);
    }
}
#endif
