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

//------------------------------------------------------------------------------
// block_q4_K
//------------------------------------------------------------------------------
#define QK_K            256
#define BLOCK_Q4K_SIZE  144
#define K_SCALE_SIZE    12

// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
typedef struct {
    half d;    // super-block scale for quantized scales
    half dmin; // super-block scale for quantized mins

    uchar scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uchar qs[QK_K/2];           // 4-bit quants
} block_q4_K;

#undef N_DST
#undef N_SIMDGROUP
#undef N_SIMDWIDTH

#ifdef INTEL_GPU
#ifdef SG16_GPU
#define N_DST 2 // Mali-G715: with 16 rows a matrix of 1024 rows has 64 single-subgroup work-groups, too few in flight
#else
#define N_DST 16 // number of rows each SIMD group works on (Intel: 8->16, 2x further activation reuse; 32 spills registers)
#endif
#define N_SIMDGROUP 1 // number of SIMD groups in a thread group
#define N_SIMDWIDTH 16 // SIMD group size
#elif defined (ADRENO_GPU)
#define N_DST 16
#define N_SIMDGROUP 2
#define N_SIMDWIDTH 64
#endif

#undef  BLOCK_STRIDE
// number of (super) blocks each subgroup processes
// each thread in a subgroup processes a block (32 weights)
#define BLOCK_STRIDE (N_SIMDWIDTH/8)

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q4_K_f32_flat(
    global uchar * src0_q,
    global uchar * src0_s,
    global half  * src0_d,
    global half  * src0_dm,
    global char  * src1,
    int offset1,
    global char  * dst,
    int offsetd,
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

    ushort kmask1 = 0x3f3f;
    ushort kmask2 = 0x0f0f;
    ushort kmask3 = 0xc0c0;

    int ix = get_sub_group_local_id()/8;
    int it = get_sub_group_local_id()%8;
    int iq = it/4;
    int ir = it%4;

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;
#ifdef SG16_GPU
    if (first_row >= ne01) {
        return; // the whole subgroup: first_row is the same for its work-items
    }
#endif

    int i12 = im%ne12;
    int i13 = im/ne12;

    int offset_src0 = (first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03)/BLOCK_Q4K_SIZE;
    uint blk = nb01 / BLOCK_Q4K_SIZE;
    global uchar * blk_q     = (global uchar *)src0_q  + offset_src0*(QK_K/2);
    global uchar * blk_s     = (global uchar *)src0_s  + offset_src0*K_SCALE_SIZE;
    global half  * blk_d     = (global half  *)src0_d  + offset_src0;
    global half  * blk_dm    = (global half  *)src0_dm + offset_src0;

    int offset_src1 = r1*nb11 + (i12)*nb12 + (i13)*nb13;
    global float * y = (global float *)(src1 + offset_src1);

    float yl[16];
    float yh[16];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    ushort  sc16[4];
    uchar * sc8 = (uchar *)sc16;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+0];
            sumy.s0 += yl[i+0];

            yl[i+8] = y4[i+32];
            sumy.s1 += yl[i+8];

            yh[i+0] = y4[i+128];
            sumy.s2 += yh[i+0];

            yh[i+8] = y4[i+160];
            sumy.s3 += yh[i+8];
        }

#ifdef SG16_GPU
        // the rows unrolled with a clamped row index (rows past ne01 compute a copy of the last row and are not written):
        // sumf stays in registers. The 8 scale bytes (sc8[0..7] below) from one 12-byte load, in 32-bit registers.
        global uint * q1 = (global uint *)(blk_q + ib * (QK_K/2)) + (8 * iq + 2 * ir);
        global uint * sc = (global uint *)(blk_s + ib * K_SCALE_SIZE);
        global half * d  = blk_d + ib;
        global half * dm = blk_dm + ib;
        const uint sh = 16 * iq;

        #pragma unroll
        for (int row = 0; row < N_DST; row++) {
            const int rr = min(row, ne01 - 1 - first_row);
            uint a0 = q1[rr*blk*32 + 0], a1 = q1[rr*blk*32 + 1];
            uint b0 = q1[rr*blk*32 + 16], b1 = q1[rr*blk*32 + 17];
            uint3 su = vload3(0, sc + rr*blk*3);
            uint sc0 = (su.s0 >> sh) & 0xFFFF, sc2 = (su.s1 >> sh) & 0xFFFF, sc4 = (su.s2 >> sh) & 0xFFFF;
            float dall = d[rr*blk];
            float dmin = dm[rr*blk];

            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;
            uint s80 = sc0 & 0x3f, s81 = (sc0 >> 8) & 0x3f;
            uint s82 = sc2 & 0x3f, s83 = (sc2 >> 8) & 0x3f;
            uint s84 = (sc4 & 0x0f) | ((sc0 & 0xc0) >> 2), s85 = ((sc4 >> 8) & 0x0f) | (((sc0 >> 8) & 0xc0) >> 2);
            uint s86 = ((sc4 >> 4) & 0x0f) | ((sc2 & 0xc0) >> 2), s87 = ((sc4 >> 12) & 0x0f) | (((sc2 >> 8) & 0xc0) >> 2);

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            sumf[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * (float)s80 +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * (float)s81 * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * (float)s84 +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * (float)s85 * 1.f/16.f) -
                         dmin * (sumy.s0 * (float)s82 + sumy.s1 * (float)s83 + sumy.s2 * (float)s86 + sumy.s3 * (float)s87);
        }
#else
        global ushort * q1 = (global ushort *)(blk_q + ib * (QK_K/2)) + (16 * iq + 4 * ir);
        global ushort * sc = (global ushort *)(blk_s + ib * K_SCALE_SIZE) + iq;
        global half   * d  = blk_d + ib;
        global half   * dm = blk_dm + ib;

        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            global ushort * q2 = q1 + 32;

            // Load the 4 q1 / 4 q2 quant ushorts as 2 uints each. 16-bit integer ops are
            // disproportionately slow on the A7X (E031.41) compiler; keeping the dequant
            // operands in 32-bit registers avoids the ushort path. q1/q2 are 4-byte aligned
            // (ib*128 + (32*iq+8*ir) bytes; q1 += blk*128 bytes/row). Math is unchanged:
            // w & 0x0F00 on the low/high halves equals the original ushort mask value.
            global uint * q1u = (global uint *)q1;
            global uint * q2u = (global uint *)q2;
            uint a0 = q1u[0], a1 = q1u[1];
            uint b0 = q2u[0], b1 = q2u[1];
            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            float dall = *d;
            float dmin = *dm;
            sumf[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * sc8[0] +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * sc8[1] * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * sc8[4] +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * sc8[5] * 1.f/16.f) -
                         dmin * (sumy.s0 * sc8[2] + sumy.s1 * sc8[3] + sumy.s2 * sc8[6] + sumy.s3 * sc8[7]);

            q1 += blk*64;
            sc += blk*6;
            d  += blk;
            dm += blk;
        }

#endif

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

#ifdef SG16_GPU
// Several single-token GEMVs on the same src1 in one launch (Q/K/V on the 16-wide family): work-groups [0, g1) compute
// matrix 0, [g1, g2) matrix 1 and the rest matrix 2, each row as kernel_mul_mv_q4_K_f32_flat computes it (the code below
// is its text). With has_res, matrix 0 writes its rows plus those of res (a following ADD of the residual, the same float
// add).
// the rows of one matrix of kernel_mul_mv_q4_K_f32_flat_multi (r0: the work-group within that matrix)
static inline void q4K_multi_rows(
    global uchar * src0_q, global uchar * src0_s, global half * src0_d, global half * src0_dm, global char * dst, ulong offsetd,
    int ne01, int r0, global const float * res_f32, global char * src1, ulong offset1, int ne00
) {
    // the arguments of kernel_mul_mv_q4_K_f32_flat for one contiguous matrix and one input vector
    const ulong nb01 = (ulong)(ne00/QK_K)*BLOCK_Q4K_SIZE, nb02 = 0, nb03 = 0, nb11 = 0, nb12 = 0, nb13 = 0;
    const int ne12 = 1, ne0 = ne01, ne1 = 1, r2 = 1, r3 = 1;

    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    ushort kmask1 = 0x3f3f;
    ushort kmask2 = 0x0f0f;
    ushort kmask3 = 0xc0c0;

    int ix = get_sub_group_local_id()/8;
    int it = get_sub_group_local_id()%8;
    int iq = it/4;
    int ir = it%4;

    int nb = ne00/QK_K;

    int r1 = get_group_id(1);
    int im = get_group_id(2);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST;
#ifdef SG16_GPU
    if (first_row >= ne01) {
        return; // the whole subgroup: first_row is the same for its work-items
    }
#endif

    int i12 = im%ne12;
    int i13 = im/ne12;

    int offset_src0 = (first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03)/BLOCK_Q4K_SIZE;
    uint blk = nb01 / BLOCK_Q4K_SIZE;
    global uchar * blk_q     = (global uchar *)src0_q  + offset_src0*(QK_K/2);
    global uchar * blk_s     = (global uchar *)src0_s  + offset_src0*K_SCALE_SIZE;
    global half  * blk_d     = (global half  *)src0_d  + offset_src0;
    global half  * blk_dm    = (global half  *)src0_dm + offset_src0;

    int offset_src1 = r1*nb11 + (i12)*nb12 + (i13)*nb13;
    global float * y = (global float *)(src1 + offset_src1);

    float yl[16];
    float yh[16];
    float sumf[N_DST] = {0.f};
    float all_sum;

    global float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    ushort  sc16[4];
    uchar * sc8 = (uchar *)sc16;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+0];
            sumy.s0 += yl[i+0];

            yl[i+8] = y4[i+32];
            sumy.s1 += yl[i+8];

            yh[i+0] = y4[i+128];
            sumy.s2 += yh[i+0];

            yh[i+8] = y4[i+160];
            sumy.s3 += yh[i+8];
        }

#ifdef SG16_GPU
        // the rows unrolled with a clamped row index (rows past ne01 compute a copy of the last row and are not written):
        // sumf stays in registers. The 8 scale bytes (sc8[0..7] below) from one 12-byte load, in 32-bit registers.
        global uint * q1 = (global uint *)(blk_q + ib * (QK_K/2)) + (8 * iq + 2 * ir);
        global uint * sc = (global uint *)(blk_s + ib * K_SCALE_SIZE);
        global half * d  = blk_d + ib;
        global half * dm = blk_dm + ib;
        const uint sh = 16 * iq;

        #pragma unroll
        for (int row = 0; row < N_DST; row++) {
            const int rr = min(row, ne01 - 1 - first_row);
            uint a0 = q1[rr*blk*32 + 0], a1 = q1[rr*blk*32 + 1];
            uint b0 = q1[rr*blk*32 + 16], b1 = q1[rr*blk*32 + 17];
            uint3 su = vload3(0, sc + rr*blk*3);
            uint sc0 = (su.s0 >> sh) & 0xFFFF, sc2 = (su.s1 >> sh) & 0xFFFF, sc4 = (su.s2 >> sh) & 0xFFFF;
            float dall = d[rr*blk];
            float dmin = dm[rr*blk];

            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;
            uint s80 = sc0 & 0x3f, s81 = (sc0 >> 8) & 0x3f;
            uint s82 = sc2 & 0x3f, s83 = (sc2 >> 8) & 0x3f;
            uint s84 = (sc4 & 0x0f) | ((sc0 & 0xc0) >> 2), s85 = ((sc4 >> 8) & 0x0f) | (((sc0 >> 8) & 0xc0) >> 2);
            uint s86 = ((sc4 >> 4) & 0x0f) | ((sc2 & 0xc0) >> 2), s87 = ((sc4 >> 12) & 0x0f) | (((sc2 >> 8) & 0xc0) >> 2);

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            sumf[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * (float)s80 +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * (float)s81 * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * (float)s84 +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * (float)s85 * 1.f/16.f) -
                         dmin * (sumy.s0 * (float)s82 + sumy.s1 * (float)s83 + sumy.s2 * (float)s86 + sumy.s3 * (float)s87);
        }
#else
        global ushort * q1 = (global ushort *)(blk_q + ib * (QK_K/2)) + (16 * iq + 4 * ir);
        global ushort * sc = (global ushort *)(blk_s + ib * K_SCALE_SIZE) + iq;
        global half   * d  = blk_d + ib;
        global half   * dm = blk_dm + ib;

        for (int row = 0; row < N_DST && first_row + row < ne01; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            global ushort * q2 = q1 + 32;

            // Load the 4 q1 / 4 q2 quant ushorts as 2 uints each. 16-bit integer ops are
            // disproportionately slow on the A7X (E031.41) compiler; keeping the dequant
            // operands in 32-bit registers avoids the ushort path. q1/q2 are 4-byte aligned
            // (ib*128 + (32*iq+8*ir) bytes; q1 += blk*128 bytes/row). Math is unchanged:
            // w & 0x0F00 on the low/high halves equals the original ushort mask value.
            global uint * q1u = (global uint *)q1;
            global uint * q2u = (global uint *)q2;
            uint a0 = q1u[0], a1 = q1u[1];
            uint b0 = q2u[0], b1 = q2u[1];
            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            float dall = *d;
            float dmin = *dm;
            sumf[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * sc8[0] +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * sc8[1] * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * sc8[4] +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * sc8[5] * 1.f/16.f) -
                         dmin * (sumy.s0 * sc8[2] + sumy.s1 * sc8[3] + sumy.s2 * sc8[6] + sumy.s3 * sc8[7]);

            q1 += blk*64;
            sc += blk*6;
            d  += blk;
            dm += blk;
        }

#endif

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst + im*ne0*ne1 + r1*ne0;

    for (int row = 0; row < N_DST; ++row) {
        all_sum = sub_group_reduce_add(sumf[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                dst_f32[first_row + row] = res_f32 ? all_sum + res_f32[first_row + row] : all_sum;
            }
        }
    }
}

REQD_SUBGROUP_SIZE_16
kernel void kernel_mul_mv_q4_K_f32_flat_multi(
    global uchar * q_0, global uchar * s_0, global half * d_0, global half * dm_0, global char * dst_0, ulong offsetd_0, int ne01_0,
    global uchar * q_1, global uchar * s_1, global half * d_1, global half * dm_1, global char * dst_1, ulong offsetd_1, int ne01_1,
    global uchar * q_2, global uchar * s_2, global half * d_2, global half * dm_2, global char * dst_2, ulong offsetd_2, int ne01_2,
    global char * src1,
    ulong offset1,
    int ne00,
    int g1,
    int g2,
    global char * res,
    ulong offres,
    int has_res
) {
    // one call per matrix with its own kernel arguments, so that the compiler keeps the pointers uniform
    const int g = get_group_id(0);
    if (g < g1) {
        q4K_multi_rows(q_0, s_0, d_0, dm_0, dst_0, offsetd_0, ne01_0, g, has_res ? (global const float *)(res + offres) : 0,
                       src1, offset1, ne00);
    } else if (g < g2) {
        q4K_multi_rows(q_1, s_1, d_1, dm_1, dst_1, offsetd_1, ne01_1, g - g1, 0, src1, offset1, ne00);
    } else {
        q4K_multi_rows(q_2, s_2, d_2, dm_2, dst_2, offsetd_2, ne01_2, g - g2, 0, src1, offset1, ne00);
    }
}


// The FFN gate and up GEMVs and the SwiGLU after them (16-wide family): a subgroup computes the same rows of both (one pass
// over src1; each row as kernel_mul_mv_q4_K_f32_flat computes it, the code below is its text) and writes silu(gate)*up as
// kernel_swiglu.
REQD_SUBGROUP_SIZE_16
// one row per subgroup: with two rows of the two matrices the kernel spills (Mali-G715), and the rows are independent
#define N_DST_SW 1

kernel void kernel_mul_mv_q4_K_f32_flat_swiglu(
    global uchar * q_g, global uchar * s_g, global half * d_g, global half * dm_g,
    global uchar * q_u, global uchar * s_u, global half * d_u, global half * dm_u,
    global char  * src1,
    ulong offset1,
    global char  * dst,
    ulong offsetd,
    int ne00,
    int ne01
) {
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ix = get_sub_group_local_id()/8;
    int it = get_sub_group_local_id()%8;
    int iq = it/4;
    int ir = it%4;

    int nb = ne00/QK_K;

    int r0 = get_group_id(0);
    int first_row = (r0 * N_SIMDGROUP + get_sub_group_id()) * N_DST_SW;
    if (first_row >= ne01) {
        return; // the whole subgroup: first_row is the same for its work-items
    }

    uint blk = ne00/QK_K;
    int offset_src0 = first_row*blk;
    global uchar * blk_q_g  = (global uchar *)q_g  + offset_src0*(QK_K/2);
    global uchar * blk_s_g  = (global uchar *)s_g  + offset_src0*K_SCALE_SIZE;
    global half  * blk_d_g  = (global half  *)d_g  + offset_src0;
    global half  * blk_dm_g = (global half  *)dm_g + offset_src0;
    global uchar * blk_q_u  = (global uchar *)q_u  + offset_src0*(QK_K/2);
    global uchar * blk_s_u  = (global uchar *)s_u  + offset_src0*K_SCALE_SIZE;
    global half  * blk_d_u  = (global half  *)d_u  + offset_src0;
    global half  * blk_dm_u = (global half  *)dm_u + offset_src0;

    global float * y = (global float *)src1;

    float yl[16];
    float yh[16];
    float sum_g[N_DST_SW] = {0.f};
    float sum_u[N_DST_SW] = {0.f};

    global float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += BLOCK_STRIDE) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+0];
            sumy.s0 += yl[i+0];

            yl[i+8] = y4[i+32];
            sumy.s1 += yl[i+8];

            yh[i+0] = y4[i+128];
            sumy.s2 += yh[i+0];

            yh[i+8] = y4[i+160];
            sumy.s3 += yh[i+8];
        }

        const uint sh = 16 * iq;
        global uint * q1_g = (global uint *)(blk_q_g + ib * (QK_K/2)) + (8 * iq + 2 * ir);
        global uint * sc_g = (global uint *)(blk_s_g + ib * K_SCALE_SIZE);
        global half * d_g  = blk_d_g + ib;
        global half * dm_g = blk_dm_g + ib;
        #pragma unroll
        for (int row = 0; row < N_DST_SW; row++) {
            const int rr = min(row, ne01 - 1 - first_row);
            uint a0 = q1_g[rr*blk*32 + 0], a1 = q1_g[rr*blk*32 + 1];
            uint b0 = q1_g[rr*blk*32 + 16], b1 = q1_g[rr*blk*32 + 17];
            uint3 su = vload3(0, sc_g + rr*blk*3);
            uint sc0 = (su.s0 >> sh) & 0xFFFF, sc2 = (su.s1 >> sh) & 0xFFFF, sc4 = (su.s2 >> sh) & 0xFFFF;
            float dall = d_g[rr*blk];
            float dmin = dm_g[rr*blk];

            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;
            uint s80 = sc0 & 0x3f, s81 = (sc0 >> 8) & 0x3f;
            uint s82 = sc2 & 0x3f, s83 = (sc2 >> 8) & 0x3f;
            uint s84 = (sc4 & 0x0f) | ((sc0 & 0xc0) >> 2), s85 = ((sc4 >> 8) & 0x0f) | (((sc0 >> 8) & 0xc0) >> 2);
            uint s86 = ((sc4 >> 4) & 0x0f) | ((sc2 & 0xc0) >> 2), s87 = ((sc4 >> 12) & 0x0f) | (((sc2 >> 8) & 0xc0) >> 2);

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            sum_g[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * (float)s80 +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * (float)s81 * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * (float)s84 +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * (float)s85 * 1.f/16.f) -
                         dmin * (sumy.s0 * (float)s82 + sumy.s1 * (float)s83 + sumy.s2 * (float)s86 + sumy.s3 * (float)s87);
        }
        global uint * q1_u = (global uint *)(blk_q_u + ib * (QK_K/2)) + (8 * iq + 2 * ir);
        global uint * sc_u = (global uint *)(blk_s_u + ib * K_SCALE_SIZE);
        global half * d_u  = blk_d_u + ib;
        global half * dm_u = blk_dm_u + ib;
        #pragma unroll
        for (int row = 0; row < N_DST_SW; row++) {
            const int rr = min(row, ne01 - 1 - first_row);
            uint a0 = q1_u[rr*blk*32 + 0], a1 = q1_u[rr*blk*32 + 1];
            uint b0 = q1_u[rr*blk*32 + 16], b1 = q1_u[rr*blk*32 + 17];
            uint3 su = vload3(0, sc_u + rr*blk*3);
            uint sc0 = (su.s0 >> sh) & 0xFFFF, sc2 = (su.s1 >> sh) & 0xFFFF, sc4 = (su.s2 >> sh) & 0xFFFF;
            float dall = d_u[rr*blk];
            float dmin = dm_u[rr*blk];

            uint w0 = a0 & 0xFFFF, w1 = a0 >> 16, w2 = a1 & 0xFFFF, w3 = a1 >> 16;
            uint v0 = b0 & 0xFFFF, v1 = b0 >> 16, v2 = b1 & 0xFFFF, v3 = b1 >> 16;
            uint s80 = sc0 & 0x3f, s81 = (sc0 >> 8) & 0x3f;
            uint s82 = sc2 & 0x3f, s83 = (sc2 >> 8) & 0x3f;
            uint s84 = (sc4 & 0x0f) | ((sc0 & 0xc0) >> 2), s85 = ((sc4 >> 8) & 0x0f) | (((sc0 >> 8) & 0xc0) >> 2);
            uint s86 = ((sc4 >> 4) & 0x0f) | ((sc2 & 0xc0) >> 2), s87 = ((sc4 >> 12) & 0x0f) | (((sc2 >> 8) & 0xc0) >> 2);

            float4 acc1, acc2;
            acc1.s0 = yl[0]*(w0&0x000F) + yl[ 2]*(w1&0x000F) + yl[ 4]*(w2&0x000F) + yl[ 6]*(w3&0x000F);
            acc1.s1 = yl[1]*(w0&0x0F00) + yl[ 3]*(w1&0x0F00) + yl[ 5]*(w2&0x0F00) + yl[ 7]*(w3&0x0F00);
            acc1.s2 = yl[8]*(w0&0x00F0) + yl[10]*(w1&0x00F0) + yl[12]*(w2&0x00F0) + yl[14]*(w3&0x00F0);
            acc1.s3 = yl[9]*(w0&0xF000) + yl[11]*(w1&0xF000) + yl[13]*(w2&0xF000) + yl[15]*(w3&0xF000);
            acc2.s0 = yh[0]*(v0&0x000F) + yh[ 2]*(v1&0x000F) + yh[ 4]*(v2&0x000F) + yh[ 6]*(v3&0x000F);
            acc2.s1 = yh[1]*(v0&0x0F00) + yh[ 3]*(v1&0x0F00) + yh[ 5]*(v2&0x0F00) + yh[ 7]*(v3&0x0F00);
            acc2.s2 = yh[8]*(v0&0x00F0) + yh[10]*(v1&0x00F0) + yh[12]*(v2&0x00F0) + yh[14]*(v3&0x00F0);
            acc2.s3 = yh[9]*(v0&0xF000) + yh[11]*(v1&0xF000) + yh[13]*(v2&0xF000) + yh[15]*(v3&0xF000);

            sum_u[row] += dall * ((acc1.s0 + 1.f/256.f * acc1.s1) * (float)s80 +
                                 (acc1.s2 + 1.f/256.f * acc1.s3) * (float)s81 * 1.f/16.f +
                                 (acc2.s0 + 1.f/256.f * acc2.s1) * (float)s84 +
                                 (acc2.s2 + 1.f/256.f * acc2.s3) * (float)s85 * 1.f/16.f) -
                         dmin * (sumy.s0 * (float)s82 + sumy.s1 * (float)s83 + sumy.s2 * (float)s86 + sumy.s3 * (float)s87);
        }

        y4 += BLOCK_STRIDE * QK_K;
    }

    global float * dst_f32 = (global float *) dst;

    for (int row = 0; row < N_DST_SW; ++row) {
        const float x0 = sub_group_reduce_add(sum_g[row]);
        const float x1 = sub_group_reduce_add(sum_u[row]);
        if (first_row + row < ne01) {
            if (get_sub_group_local_id() == 0) {
                const float silu = x0 / (1.0f + exp(-x0));
                dst_f32[first_row + row] = silu*x1;
            }
        }
    }
}
#endif // SG16_GPU
