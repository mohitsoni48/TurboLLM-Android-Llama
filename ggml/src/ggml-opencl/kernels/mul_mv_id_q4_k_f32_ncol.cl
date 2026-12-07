#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// MUL_MAT_ID of a batch of a few tokens with q4_K experts (flat layout, as in mul_mv_q4_k_f32_ncol.cl), for GPUs with
// 16-wide subgroups: the pairs sorted by expert into tiles of 32 as in mul_mv_id_q4_0_f32_ncol.cl, and the weights of 2 rows
// of a tile's expert dequantized once for NCOL_CT of its pairs at a time, as mul_mv_q4_k_f32_ncol.cl does for a dense
// matmul. Built with NCOL_CT = 2 and 3: more pairs spill registers on Mali-G715.
// ne01 must be even, ne00 a multiple of 256. Strides in floats, as in mul_mv_id_q4_0_f32_ncol.cl.

#ifndef NCOL_CT
#define NCOL_CT 3
#endif

// the weights of one row in a half super-block, as q4_K_ncol_w in mul_mv_q4_k_f32_ncol.cl
inline void q4_K_idn_w(uint u, uint3 s, uint sh, int h, float d, float dmin, float4 * wl, float4 * wh) {
    const uint x = s.s0 >> sh, y = s.s1 >> sh;
    uint sc0, sc1, m0, m1;
    if (h == 0) {
        sc0 = x & 63; sc1 = (x >> 8) & 63;
        m0  = y & 63; m1  = (y >> 8) & 63;
    } else {
        const uint z = s.s2 >> sh;
        sc0 = (z & 0xF)        | ((x >> 2) & 0x30); sc1 = ((z >> 8) & 0xF)  | ((x >> 10) & 0x30);
        m0  = ((z >> 4) & 0xF) | ((y >> 2) & 0x30); m1  = ((z >> 12) & 0xF) | ((y >> 10) & 0x30);
    }
    *wl = fma(convert_float4(as_uchar4(u & 0x0F0F0F0Fu)),        (float4)(d*(float)sc0), (float4)(-dmin*(float)m0));
    *wh = fma(convert_float4(as_uchar4((u >> 4) & 0x0F0F0F0Fu)), (float4)(d*(float)sc1), (float4)(-dmin*(float)m1));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_id_q4_K_f32_ncol(
        global const uchar  * src0_q,
        global const uchar  * src0_s,
        global const half   * src0_d,
        global const half   * src0_dm,
        global const float  * src1,
        ulong offset1,
        global const int    * post_router,
        global const ushort * emap,
        global const int    * total_tiles,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int topk,
        int ne11,
        int nb11,
        int nb12,
        int nb1,
        int nb2
) {
    const int tile = get_group_id(1);
    if (tile >= total_tiles[0]) {
        return;
    }
    src1 = (global const float *)((global const char *)src1 + offset1);
    dst  = (global float *)((global char *)dst + offsetd);

    const int    nb   = ne00/256;
    const int    lane = get_sub_group_local_id();
    const int    row  = get_group_id(0)*2;
    const uint   sh   = 16*(lane/8);
    const size_t r0   = (size_t)emap[tile]*ne01 + row;
    global const int  * pr  = post_router + tile*32;
    global const uint * qp0 = (global const uint *)(src0_q + r0*nb*128) + lane;
    global const uint * sp0 = (global const uint *)(src0_s + r0*nb*12);
    global const half * dp0 = src0_d  + r0*nb;
    global const half * mp0 = src0_dm + r0*nb;

    for (int c0 = 0; c0 < 32; c0 += NCOL_CT) {
        const int j0 = pr[c0];
        if (j0 < 0) {
            break;
        }
        // the pairs of this group, the missing ones replaced by the first
        const int j1 = c0 + 1 < 32 && pr[c0 + 1] >= 0 ? pr[c0 + 1] : -1;
        const int n0 = j0/topk, k0 = j0 - n0*topk;
        const int ya = n0*nb12 + (k0 % ne11)*nb11;
        const int n1 = (j1 >= 0 ? j1 : j0)/topk, k1 = (j1 >= 0 ? j1 : j0) - n1*topk;
        const int y1 = n1*nb12 + (k1 % ne11)*nb11 - ya;
#if NCOL_CT > 2
        const int j2 = c0 + 2 < 32 && j1 >= 0 && pr[c0 + 2] >= 0 ? pr[c0 + 2] : -1;
        const int n2 = (j2 >= 0 ? j2 : j0)/topk, k2 = (j2 >= 0 ? j2 : j0) - n2*topk;
        const int y2 = n2*nb12 + (k2 % ne11)*nb11 - ya;
#endif

        global const uint  * qp = qp0;
        global const uint  * sp = sp0;
        global const half  * dp = dp0;
        global const half  * mp = mp0;
        global const float * yp = src1 + ya + 64*(lane/8) + 4*(lane%8);

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, pair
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
                q4_K_idn_w(qp[16*h], vload3(0, sp), sh, h, vload_half(0, dp), vload_half(0, mp), &wl, &wh);
                s00 += dot(wl, l0) + dot(wh, h0);
                s01 += dot(wl, l1) + dot(wh, h1);
#if NCOL_CT > 2
                s02 += dot(wl, l2) + dot(wh, h2);
#endif
                q4_K_idn_w(qp[nb*32 + 16*h], vload3(0, sp + nb*3), sh, h, vload_half(nb, dp), vload_half(nb, mp), &wl, &wh);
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
            global float * o = dst + n0*nb2 + k0*nb1 + row;
            o[0] = s00; o[1] = s10;
            if (j1 >= 0) { o = dst + n1*nb2 + k1*nb1 + row; o[0] = s01; o[1] = s11; }
#if NCOL_CT > 2
            if (j2 >= 0) { o = dst + n2*nb2 + k2*nb1 + row; o[0] = s02; o[1] = s12; }
#endif
        }
        if (j1 < 0
#if NCOL_CT > 2
            || j2 < 0
#endif
            ) {
            break;
        }
    }
}
