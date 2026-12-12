#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#define QK_K 256

typedef struct {
    half d;
    ushort scales_h;
    uchar scales_l[QK_K/64];
    uchar qs[QK_K/2];
} block_iq4_xs;

#ifdef SG16_GPU
// 16-wide subgroups (Mali and other GPUs without a required subgroup size), one row per subgroup (one subgroup per
// work-group). Lane L takes the weights 64*m + 4*L + c (m, c = 0..3) of each super block: the activations are read as
// coalesced float4 (16 lanes = 256 contiguous bytes per load) instead of one 32-float stretch per lane. Those weights are
// sub block 2*m + L/8, positions 4*(L%8) + c, i.e. the low (L%8 < 4) or high (L%8 >= 4) nibbles of the bytes
// 4*(L%4) .. 4*(L%4) + 3 of that sub block. Sums in another order than the generic kernel below (fp32).

// The values of four 4-bit indices (the low nibbles of the bytes of q): floor(P(n)) == iq4_xs_values[n] for n = 0..15 with
// this quartic in fp32 Horner form with fma (every P(n) is at least 0.067 away from an integer, the rounding errors are
// below 1e-5), 6 ALU ops per value instead of a lookup (Mali serves lanes that read different entries of a table one
// after the other)
inline float4 iq4_xs_values4(uint q) {
    const float4 x = convert_float4(as_uchar4(q & 0x0F0F0F0Fu));
    return floor(fma(fma(fma(fma((float4)0.0015860428102314472f, x, (float4)0.03108643926680088f), x,
                 (float4)-1.37192702293396f), x, (float4)24.173830032348633f), x, (float4)-126.06700897216797f));
}

kernel void kernel_mul_mv_iq4_xs_f32_flat(
        global uchar * src0_qs,
        global uchar * src0_sl,
        global ushort * src0_sh,
        global half * src0_d,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne12,
        ulong nb11,
        ulong nb12,
        ulong nb13,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    const int L   = get_sub_group_local_id();
    const int nb  = ne00/QK_K;
    const int row = get_group_id(0);
    const int r1  = get_group_id(1);
    const int im  = get_group_id(2);
    if (row >= ne01) {
        return;
    }
    const int i12 = im%ne12;
    const int i13 = im/ne12;

    const ulong b0 = (offset0 + row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03)/sizeof(block_iq4_xs);
    global float * y = (global float *)(src1 + r1*nb11 + i12*nb12 + i13*nb13);

    const int  sbl = L/8;
    const uint nsh = (L%8) >= 4 ? 4 : 0;
    const int  qo  = 4*(L%4);

    // four partial sums in turn (shorter fp32 chains: at K 8192 the error against an fp64 sum is no larger than the
    // generic kernel's, one running sum had 1.5x its rms error)
    float4 sumr = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        float4 yv[4];
        for (int m = 0; m < 4; ++m) {
            yv[m] = vload4(16*m + L, y + ib*QK_K);
        }
        const ulong b  = b0 + ib;
        const uint  sl = *(global uint *)(src0_sl + 4*b);
        const uint  sh = src0_sh[b];
        const float d  = (float)src0_d[b];
        global uchar * qs = src0_qs + 128*b;
        float acc = 0.f;
        for (int m = 0; m < 4; ++m) {
            const int  s  = 2*m + sbl;
            const int  ls = ((sl >> (4*s)) & 15) | (((sh >> (2*s)) & 3) << 4);
            const uint q  = *(global uint *)(qs + 16*s + qo) >> nsh;
            acc += d*(float)(ls - 32) * dot(yv[m], iq4_xs_values4(q));
        }
        sumr = (float4)(sumr.s1, sumr.s2, sumr.s3, sumr.s0 + acc);
    }

    const float t = sub_group_reduce_add((sumr.s0 + sumr.s1) + (sumr.s2 + sumr.s3));
    if (L == 0) {
        ((global float *) dst)[im*ne0*ne1 + r1*ne0 + row] = t;
    }
}

#else

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 64
#endif

#undef  BLOCK_STRIDE
// 8 threads cover one super block, one 32 element sub block each
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_iq4_xs_f32_flat(
        global uchar * src0_qs,
        global uchar * src0_sl,
        global ushort * src0_sh,
        global half * src0_d,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne12,
        ulong nb11,
        ulong nb12,
        ulong nb13,
        int ne0,
        int ne1,
        int r2,
        int r3
) {
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;  // super block index
    int it = get_sub_group_local_id()%8;  // sub block inside the super block

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;

    int i12 = im%ne12;
    int i13 = im/ne12;

    ulong offset_src0 = (offset0 + first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03)/sizeof(block_iq4_xs);
    ulong row_stride = nb01/sizeof(block_iq4_xs);
    ulong offset_src1 =        r1*nb11 + (i12   )*nb12 + (i13   )*nb13;

    global float         * y = (global float         *) (src1 + offset_src1);

    float yl[32];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 32 * it;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        for (int i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        // only ne01 output rows exist; reading past them can pull in an inf scale
        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            const ulong b = offset_src0 + ib + row*row_stride;

            int ls = ((src0_sl[4*b + it/2] >> (4*(it%2))) & 15) | (((src0_sh[b] >> (2*it)) & 3) << 4);
            float db = (float)src0_d[b] * (float)(ls - 32);
            global uchar * qs = src0_qs + 128*b + 16*it;

            float acc = 0.f;
            for (int j = 0; j < 16; ++j) {
                acc += yl[j]    * (float)iq4_xs_values[qs[j] & 15];
                acc += yl[j+16] * (float)iq4_xs_values[qs[j] >>  4];
            }

            sumf[row] += db * acc;
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst + im*ne0*ne1 + r1*ne0;

    for (int row = 0; row < N_DST; ++row) {
        all_sum = sub_group_reduce_add(sumf[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                dst_f32[first_row + row] = all_sum;
            }
        }
    }
}

#endif // SG16_GPU
