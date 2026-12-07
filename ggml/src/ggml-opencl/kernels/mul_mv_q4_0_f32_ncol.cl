#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// q4_0 weights (flat layout: q, 16 bytes per block, byte j holding weights j and j+16; d, one half per block) times a batch
// of a few columns (tokens), for GPUs with 16-wide subgroups. The single-token kernels run once per column and convert every
// weight once per column; here a subgroup takes 2 rows and NCOL_CT columns and converts each weight once for all of them.
// Four work-items share a block, each taking the 4 bytes at 4*(lane%4): weights 4*(lane%4) + 0..3 (low nibbles) and
// 16 + 4*(lane%4) + 0..3 (high nibbles). Built with NCOL_CT = 2, 3 and 4; the activation values of a column take 8
// registers per work-item, so more columns spill registers on Mali-G715.
// ne01 must be even. src1: ne11 columns of ne00 floats, ldy floats apart; dst: ne11 columns of ne01 floats, ldd apart.
// Columns past ne11 in the last group read the last column and are not written.

#ifndef NCOL_CT
#define NCOL_CT 4
#endif

inline float4 q4_0_ncol_lo(uint u, float d, float m) {
    return fma(convert_float4(as_uchar4(u & 0x0F0F0F0Fu)), (float4)(d), (float4)(m));
}

inline float4 q4_0_ncol_hi(uint u, float d, float m) {
    return fma(convert_float4(as_uchar4((u >> 4) & 0x0F0F0F0Fu)), (float4)(d), (float4)(m));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q4_0_f32_ncol(
        global const uchar * src0_q,
        global const half  * src0_d,
        global const float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldy,
        int ldd
) {
    src1 = (global const float *)((global const char *)src1 + offset1);
    dst  = (global float *)((global char *)dst + offsetd);

    const int nb   = ne00/32;
    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*2;
    const int col  = get_group_id(1)*NCOL_CT;

    // one pointer per operand, the other rows and columns as offsets: fewer registers
    global const uint  * qp = (global const uint *)(src0_q + (size_t)row*nb*16) + lane;
    global const half  * dp = src0_d + (size_t)row*nb + lane/4;
    global const float * yp = src1 + (size_t)col*ldy + (lane/4)*32 + 4*(lane%4);
    const int qr = nb*4; // the second row, in uints
    const int y1 = min(col + 1, ne11 - 1)*ldy - col*ldy;
#if NCOL_CT > 2
    const int y2 = min(col + 2, ne11 - 1)*ldy - col*ldy;
#endif
#if NCOL_CT > 3
    const int y3 = min(col + 3, ne11 - 1)*ldy - col*ldy;
#endif

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, column
#if NCOL_CT > 2
    float s02 = 0.0f, s12 = 0.0f;
#endif
#if NCOL_CT > 3
    float s03 = 0.0f, s13 = 0.0f;
#endif

    for (int ib = lane/4; ib < nb; ib += 4) {
        const float4 l0 = vload4(0, yp),      h0 = vload4(0, yp + 16);
        const float4 l1 = vload4(0, yp + y1), h1 = vload4(0, yp + y1 + 16);
#if NCOL_CT > 2
        const float4 l2 = vload4(0, yp + y2), h2 = vload4(0, yp + y2 + 16);
#endif
#if NCOL_CT > 3
        const float4 l3 = vload4(0, yp + y3), h3 = vload4(0, yp + y3 + 16);
#endif
        {
            const uint   u  = qp[0];
            const float  d  = vload_half(0, dp);
            const float4 wl = q4_0_ncol_lo(u, d, -8.0f*d), wh = q4_0_ncol_hi(u, d, -8.0f*d);
            s00 += dot(wl, l0) + dot(wh, h0);
            s01 += dot(wl, l1) + dot(wh, h1);
#if NCOL_CT > 2
            s02 += dot(wl, l2) + dot(wh, h2);
#endif
#if NCOL_CT > 3
            s03 += dot(wl, l3) + dot(wh, h3);
#endif
        }
        {
            const uint   u  = qp[qr];
            const float  d  = vload_half(nb, dp);
            const float4 wl = q4_0_ncol_lo(u, d, -8.0f*d), wh = q4_0_ncol_hi(u, d, -8.0f*d);
            s10 += dot(wl, l0) + dot(wh, h0);
            s11 += dot(wl, l1) + dot(wh, h1);
#if NCOL_CT > 2
            s12 += dot(wl, l2) + dot(wh, h2);
#endif
#if NCOL_CT > 3
            s13 += dot(wl, l3) + dot(wh, h3);
#endif
        }
        qp += 16;
        dp += 4;
        yp += 128;
    }

    s00 = sub_group_reduce_add(s00); s10 = sub_group_reduce_add(s10);
    s01 = sub_group_reduce_add(s01); s11 = sub_group_reduce_add(s11);
#if NCOL_CT > 2
    s02 = sub_group_reduce_add(s02); s12 = sub_group_reduce_add(s12);
#endif
#if NCOL_CT > 3
    s03 = sub_group_reduce_add(s03); s13 = sub_group_reduce_add(s13);
#endif
    if (lane == 0) {
        global float * o = dst + (size_t)col*ldd + row;
        o[0] = s00; o[1] = s10;
        if (col + 1 < ne11) { o[ldd]   = s01; o[ldd + 1]   = s11; }
#if NCOL_CT > 2
        if (col + 2 < ne11) { o[2*ldd] = s02; o[2*ldd + 1] = s12; }
#endif
#if NCOL_CT > 3
        if (col + 3 < ne11) { o[3*ldd] = s03; o[3*ldd + 1] = s13; }
#endif
    }
}
