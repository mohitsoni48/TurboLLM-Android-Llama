#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// q4_K weights (flat layout: q, 128 bytes per super-block; s, the 12 bytes of 6-bit scales and mins; d, dmin) times a batch
// of a few columns (tokens), for GPUs with 16-wide subgroups. The single-token kernels run once per column and unpack every
// weight once per column; here a subgroup takes 2 rows and NCOL_CT columns and dequantizes each weight once
// (d*scale*q - dmin*min, as dequantize_row_q4_K) for all of them. A step covers half a super-block (64 quant bytes):
// work-item l takes the 4 bytes at 4*(l%8) of the 32-byte group g = 2*h + l/8, i.e. 4 weights of sub-block 2g (low nibbles)
// and the 4 at the same places of sub-block 2g + 1 (high nibbles). Built with NCOL_CT = 2 and 3: more columns spill
// registers on Mali-G715.
// ne01 must be even. src1: ne11 columns of ne00 floats, ldy floats apart; dst: ne11 columns of ne01 floats, ldd apart.
// Columns past ne11 in the last group read the last column and are not written.

#ifndef NCOL_CT
#define NCOL_CT 3
#endif

// the weights of one row in a half super-block: scales from the 12 bytes s (sh selects the work-item's sub-block pair)
inline void q4_K_ncol_w(uint u, uint3 s, uint sh, int h, float d, float dmin, float4 * wl, float4 * wh) {
    const uint x = s.s0 >> sh, y = s.s1 >> sh;
    uint sc0, sc1, m0, m1;
    if (h == 0) {
        // sub-blocks 0-3: 6-bit scale in byte j, min in byte j + 4
        sc0 = x & 63; sc1 = (x >> 8) & 63;
        m0  = y & 63; m1  = (y >> 8) & 63;
    } else {
        // sub-blocks 4-7: low 4 bits in byte j + 4, high 2 bits in the top of byte j - 4 (scale) or byte j (min)
        const uint z = s.s2 >> sh;
        sc0 = (z & 0xF)        | ((x >> 2) & 0x30); sc1 = ((z >> 8) & 0xF)  | ((x >> 10) & 0x30);
        m0  = ((z >> 4) & 0xF) | ((y >> 2) & 0x30); m1  = ((z >> 12) & 0xF) | ((y >> 10) & 0x30);
    }
    *wl = fma(convert_float4(as_uchar4(u & 0x0F0F0F0Fu)),        (float4)(d*(float)sc0), (float4)(-dmin*(float)m0));
    *wh = fma(convert_float4(as_uchar4((u >> 4) & 0x0F0F0F0Fu)), (float4)(d*(float)sc1), (float4)(-dmin*(float)m1));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q4_K_f32_ncol(
        global const uchar * src0_q,
        global const uchar * src0_s,
        global const half  * src0_d,
        global const half  * src0_dm,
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

    const int  nb   = ne00/256;
    const int  lane = get_sub_group_local_id();
    const int  row  = get_group_id(0)*2;
    const int  col  = get_group_id(1)*NCOL_CT;
    const uint sh   = 16*(lane/8);

    // one pointer per operand, the second row and the other columns as offsets: fewer registers
    global const uint  * qp = (global const uint *)(src0_q + (size_t)row*nb*128) + lane;
    global const uint  * sp = (global const uint *)(src0_s + (size_t)row*nb*12);
    global const half  * dp = src0_d  + (size_t)row*nb;
    global const half  * mp = src0_dm + (size_t)row*nb;
    global const float * yp = src1 + (size_t)col*ldy + 64*(lane/8) + 4*(lane%8);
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
        for (int h = 0; h < 2; h++) {
            const float4 l0 = vload4(0, yp + 128*h),      h0 = vload4(0, yp + 128*h + 32);
            const float4 l1 = vload4(0, yp + y1 + 128*h), h1 = vload4(0, yp + y1 + 128*h + 32);
#if NCOL_CT > 2
            const float4 l2 = vload4(0, yp + y2 + 128*h), h2 = vload4(0, yp + y2 + 128*h + 32);
#endif
            float4 wl, wh;
            q4_K_ncol_w(qp[16*h], vload3(0, sp), sh, h, vload_half(0, dp), vload_half(0, mp), &wl, &wh);
            s00 += dot(wl, l0) + dot(wh, h0);
            s01 += dot(wl, l1) + dot(wh, h1);
#if NCOL_CT > 2
            s02 += dot(wl, l2) + dot(wh, h2);
#endif
            q4_K_ncol_w(qp[nb*32 + 16*h], vload3(0, sp + nb*3), sh, h, vload_half(nb, dp), vload_half(nb, mp), &wl, &wh);
            s10 += dot(wl, l0) + dot(wh, h0);
            s11 += dot(wl, l1) + dot(wh, h1);
#if NCOL_CT > 2
            s12 += dot(wl, l2) + dot(wh, h2);
#endif
        }
        qp += 32;
        sp += 3;
        dp += 1;
        mp += 1;
        yp += 256;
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
