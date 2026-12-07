#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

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

#define QK4_1 32

// MUL_MAT_ID on flat q4_1 weights (quants, scales and mins in separate arrays, blocks in the order of the original tensor:
// expert, row, block): kernel_mul_mv_q4_1_f32_flat for the rows of the expert each (token, slot) selects. The same sums in the
// same order as the dense kernel.
inline float block_q4_1_dot_y_flat(
    global const uchar * x,
    global const half  * dh,
    global const half  * mh,
    float sumy,
    float16 yl,
    int il
) {
    float                 d   = *dh;
    float                 m   = *mh;
    global const ushort * qs = ((global const ushort *) x + il/2);

    float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);

    acc.s0 += yl.s0 * (qs[0] & 0x000F);
    acc.s0 += yl.s1 * (qs[0] & 0x0F00);
    acc.s0 += yl.s8 * (qs[0] & 0x00F0);
    acc.s3 += yl.s9 * (qs[0] & 0xF000);

    acc.s0 += yl.s2 * (qs[1] & 0x000F);
    acc.s1 += yl.s3 * (qs[1] & 0x0F00);
    acc.s2 += yl.sa * (qs[1] & 0x00F0);
    acc.s3 += yl.sb * (qs[1] & 0xF000);

    acc.s0 += yl.s4 * (qs[2] & 0x000F);
    acc.s1 += yl.s5 * (qs[2] & 0x0F00);
    acc.s2 += yl.sc * (qs[2] & 0x00F0);
    acc.s3 += yl.sd * (qs[2] & 0xF000);

    acc.s0 += yl.s6 * (qs[3] & 0x000F);
    acc.s1 += yl.s7 * (qs[3] & 0x0F00);
    acc.s2 += yl.se * (qs[3] & 0x00F0);
    acc.s3 += yl.sf * (qs[3] & 0xF000);

    return d * (acc.s0 + acc.s1 + acc.s2 + acc.s3) + sumy * m;
}

#ifdef INTEL_GPU
#define N_DST 4 // each subgroup works on 4 rows
#define N_SIMDGROUP 1 // number of subgroups in a thread group
#define N_SIMDWIDTH 16 // assuming subgroup size is 16
#elif defined (ADRENO_GPU)
#define N_DST 4
#define N_SIMDGROUP 1
#define N_SIMDWIDTH 64
#endif

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_id_q4_1_f32_flat(
        global uchar * src0_q,
        global half  * src0_d,
        global half  * src0_m,
        global char  * src1,
        ulong          offset1,
        global char  * src2,
        ulong          offset2,
        global char  * dst,
        ulong          offsetd,
        int            ne00,
        int            ne01,
        int            ne11,
        ulong          nb11,
        ulong          nb12,
        int            ne20,
        ulong          nb21,
        int            ne0,
        int            ne1
) {
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    const int iid1 = (int)get_group_id(2)/ne20; // token
    const int idx  = (int)get_group_id(2)%ne20; // slot

    const int i02 = ((global const int *) (src2 + iid1*nb21))[idx];
    if (i02 == -1) { // skipped slot, the dst row is zeroed by kernel_moe_zero_dst
        return;
    }

    const ulong nb = ne00/QK4_1;

    const int first_row = ((int)get_group_id(0)*N_SIMDGROUP + (int)get_sub_group_id())*N_DST;

    // rows past the end of the expert read its last row (their sums are not stored)
    const ulong row0 = (ulong)i02*ne01;
    ulong b0 = (row0 + min(first_row + 0, ne01 - 1))*nb;
    ulong b1 = (row0 + min(first_row + 1, ne01 - 1))*nb;
    ulong b2 = (row0 + min(first_row + 2, ne01 - 1))*nb;
    ulong b3 = (row0 + min(first_row + 3, ne01 - 1))*nb;

    global float * y = (global float *) (src1 + (idx % ne11)*nb11 + iid1*nb12);

    float16 yl;
    float4 sumf = (float4)(0.f, 0.f, 0.f, 0.f);

    int ix = get_sub_group_local_id()/2;
    int il = 8*(get_sub_group_local_id()%2);

    global float * yb = y + ix * QK4_1 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/2) {
        float sumy = 0;

        sumy += yb[0];
        sumy += yb[1];
        sumy += yb[2];
        sumy += yb[3];
        sumy += yb[4];
        sumy += yb[5];
        sumy += yb[6];
        sumy += yb[7];

        sumy += yb[16];
        sumy += yb[17];
        sumy += yb[18];
        sumy += yb[19];
        sumy += yb[20];
        sumy += yb[21];
        sumy += yb[22];
        sumy += yb[23];

        yl.s0 = yb[0];
        yl.s1 = yb[1]/256.f;

        yl.s2 = yb[2];
        yl.s3 = yb[3]/256.f;

        yl.s4 = yb[4];
        yl.s5 = yb[5]/256.f;

        yl.s6 = yb[6];
        yl.s7 = yb[7]/256.f;

        yl.s8 = yb[16]/16.f;
        yl.s9 = yb[17]/4096.f;

        yl.sa = yb[18]/16.f;
        yl.sb = yb[19]/4096.f;

        yl.sc = yb[20]/16.f;
        yl.sd = yb[21]/4096.f;

        yl.se = yb[22]/16.f;
        yl.sf = yb[23]/4096.f;

        sumf.s0 += block_q4_1_dot_y_flat(src0_q + (b0 + ib)*(QK4_1/2), src0_d + b0 + ib, src0_m + b0 + ib, sumy, yl, il);
        sumf.s1 += block_q4_1_dot_y_flat(src0_q + (b1 + ib)*(QK4_1/2), src0_d + b1 + ib, src0_m + b1 + ib, sumy, yl, il);
        sumf.s2 += block_q4_1_dot_y_flat(src0_q + (b2 + ib)*(QK4_1/2), src0_d + b2 + ib, src0_m + b2 + ib, sumy, yl, il);
        sumf.s3 += block_q4_1_dot_y_flat(src0_q + (b3 + ib)*(QK4_1/2), src0_d + b3 + ib, src0_m + b3 + ib, sumy, yl, il);

        yb += QK4_1 * (N_SIMDWIDTH/2);
    }

    float4 tot = (float4)(
        sub_group_reduce_add(sumf.s0), sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2), sub_group_reduce_add(sumf.s3)
    );

    global float * dst_f32 = (global float *) dst + (ulong)idx*ne0 + (ulong)iid1*ne1*ne0;

    if (get_sub_group_local_id() == 0) {
        if (first_row + 0 < ne01) {
            dst_f32[first_row + 0] = tot.s0;
        }
        if (first_row + 1 < ne01) {
            dst_f32[first_row + 1] = tot.s1;
        }
        if (first_row + 2 < ne01) {
            dst_f32[first_row + 2] = tot.s2;
        }
        if (first_row + 3 < ne01) {
            dst_f32[first_row + 3] = tot.s3;
        }
    }
}
