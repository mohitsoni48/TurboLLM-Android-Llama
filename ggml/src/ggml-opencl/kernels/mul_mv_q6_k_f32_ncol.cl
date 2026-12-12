#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// q6_K weights (flat layout: ql, 128 bytes of low 4 bits per super-block; qh, 64 bytes of high 2 bits; s, 16 signed 8-bit
// scales; d) times a batch of a few columns (tokens), for GPUs with 16-wide subgroups. The single-token kernels run once
// per column and unpack every weight once per column; here a subgroup takes 2 rows and NCOL_CT columns and dequantizes
// each weight once (d*scale*(q - 32), as dequantize_row_q6_K) for all of them. Work-item l takes the 4 places
// 4*(l%8) + 0..3 of the 32 in the 128-weight half l/8 of a super-block: in a first pass the weights at those places + 0
// and + 64 (low and high nibbles of the same ql bytes), in a second those at + 32 and + 96, so that the activation values
// of a column take 8 registers. Built with NCOL_CT = 2 and 3: more columns spill registers on Mali-G715.
// ne01 must be even. src1: ne11 columns of ne00 floats, ldy floats apart; dst: ne11 columns of ne01 floats, ldd apart.
// Columns past ne11 in the last group read the last column and are not written.

#ifndef NCOL_CT
#define NCOL_CT 3
#endif

// the 8 weights of one row in pass p: ql bytes u, qh bytes h, scales sa (places + 32p) and sb (+ 64 + 32p)
inline void q6_K_ncol_w(uint u, uint h, int p, float d, float sa, float sb, float4 * wa, float4 * wb) {
    const uint ha = p == 0 ? (h & 0x03030303u) << 4 : (h & 0x0C0C0C0Cu) << 2;
    const uint hb = p == 0 ? (h & 0x30303030u)      : (h & 0xC0C0C0C0u) >> 2;
    const float da = d*sa, db = d*sb;
    *wa = fma(convert_float4(as_uchar4((u & 0x0F0F0F0Fu) | ha)),        (float4)(da), (float4)(-32.0f*da));
    *wb = fma(convert_float4(as_uchar4(((u >> 4) & 0x0F0F0F0Fu) | hb)), (float4)(db), (float4)(-32.0f*db));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q6_K_f32_ncol(
        global const uchar * src0_ql,
        global const uchar * src0_qh,
        global const char  * src0_s,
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

    const int nb   = ne00/256;
    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*2;
    const int col  = get_group_id(1)*NCOL_CT;
    const int hf   = lane/8;       // half of the super-block
    const int l0   = 4*(lane%8);   // place in the half

    // one pointer per operand, the second row and the other columns as offsets: fewer registers
    global const uint  * qlp = (global const uint *)(src0_ql + (size_t)row*nb*128 + 64*hf + l0);
    global const uint  * qhp = (global const uint *)(src0_qh + (size_t)row*nb*64  + 32*hf + l0);
    global const char  * sp  = src0_s + (size_t)row*nb*16 + 8*hf + l0/16;
    global const half  * dp  = src0_d + (size_t)row*nb;
    global const float * yp  = src1 + (size_t)col*ldy + 128*hf + l0;
    const int y1 = min(col + 1, ne11 - 1)*ldy - col*ldy;
#if NCOL_CT > 2
    const int y2 = min(col + 2, ne11 - 1)*ldy - col*ldy;
#endif

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, column
#if NCOL_CT > 2
    float s02 = 0.0f, s12 = 0.0f;
#endif

    for (int ib = 0; ib < nb; ib++) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const float4 a0 = vload4(0, yp + 32*p),      b0 = vload4(0, yp + 32*p + 64);
            const float4 a1 = vload4(0, yp + y1 + 32*p), b1 = vload4(0, yp + y1 + 32*p + 64);
#if NCOL_CT > 2
            const float4 a2 = vload4(0, yp + y2 + 32*p), b2 = vload4(0, yp + y2 + 32*p + 64);
#endif
            float4 wa, wb;
            q6_K_ncol_w(qlp[8*p], qhp[0], p, vload_half(0, dp), (float)sp[2*p], (float)sp[2*p + 4], &wa, &wb);
            s00 += dot(wa, a0) + dot(wb, b0);
            s01 += dot(wa, a1) + dot(wb, b1);
#if NCOL_CT > 2
            s02 += dot(wa, a2) + dot(wb, b2);
#endif
            q6_K_ncol_w(qlp[nb*32 + 8*p], qhp[nb*16], p, vload_half(nb, dp), (float)sp[nb*16 + 2*p], (float)sp[nb*16 + 2*p + 4], &wa, &wb);
            s10 += dot(wa, a0) + dot(wb, b0);
            s11 += dot(wa, a1) + dot(wb, b1);
#if NCOL_CT > 2
            s12 += dot(wa, a2) + dot(wb, b2);
#endif
        }
        qlp += 32;
        qhp += 16;
        sp  += 16;
        dp  += 1;
        yp  += 256;
    }

    s00 = sub_group_reduce_add(s00); s10 = sub_group_reduce_add(s10);
    s01 = sub_group_reduce_add(s01); s11 = sub_group_reduce_add(s11);
#if NCOL_CT > 2
    s02 = sub_group_reduce_add(s02); s12 = sub_group_reduce_add(s12);
#endif
    if (lane == 0) {
        global float * o = dst + (size_t)col*ldd + row;
        o[0] = s00; o[1] = s10;
        if (col + 1 < ne11) { o[ldd]   = s01; o[ldd + 1]   = s11; }
#if NCOL_CT > 2
        if (col + 2 < ne11) { o[2*ldd] = s02; o[2*ldd + 1] = s12; }
#endif
    }
}
