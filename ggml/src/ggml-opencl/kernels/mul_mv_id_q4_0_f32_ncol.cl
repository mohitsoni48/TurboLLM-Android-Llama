#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// MUL_MAT_ID of a batch of a few tokens with q4_0 experts (flat layout: q, 16 bytes per block; d, one half per block), for
// GPUs with 16-wide subgroups. The per-pair kernel (mul_mv_id_q4_0_f32_8x_flat.cl) runs one work-group per (token, slot)
// pair and converts the expert's weights once per pair; here the pairs are sorted by expert into tiles of 32
// (moe_router_reoerder: post_router holds the pair n*topk + k, or -1 past the end of an expert's last tile; emap the expert
// of each tile), and a subgroup takes 2 rows of a tile's expert and converts each weight once for NCOL_CT of its pairs at a
// time, as mul_mv_q4_0_f32_ncol.cl does for a dense matmul. The sum of each pair is formed as there, whatever pairs share its
// work-group. Built with NCOL_CT = 2, 3 and 4.
// ne01 must be even. src1 and dst strides in floats: the activations of pair (n, k) are at n*nb12 + (k % ne11)*nb11, its
// outputs at n*nb2 + k*nb1. Pairs past the end of a tile in the last group of a tile repeat its last pair and are not written.

#ifndef NCOL_CT
#define NCOL_CT 4
#endif

inline float4 q4_0_idn_lo(uint u, float d, float m) {
    return fma(convert_float4(as_uchar4(u & 0x0F0F0F0Fu)), (float4)(d), (float4)(m));
}

inline float4 q4_0_idn_hi(uint u, float d, float m) {
    return fma(convert_float4(as_uchar4((u >> 4) & 0x0F0F0F0Fu)), (float4)(d), (float4)(m));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_id_q4_0_f32_ncol(
        global const uchar  * src0_q,
        global const half   * src0_d,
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

    const int nb   = ne00/32;
    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*2;
    const int e    = emap[tile];
    const int qr   = nb*4; // the second row, in uints
    global const int  * pr  = post_router + tile*32;
    global const uint * qp0 = (global const uint *)(src0_q + ((size_t)e*ne01 + row)*nb*16) + lane;
    global const half * dp0 = src0_d + ((size_t)e*ne01 + row)*nb + lane/4;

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
#if NCOL_CT > 3
        const int j3 = c0 + 3 < 32 && j2 >= 0 && pr[c0 + 3] >= 0 ? pr[c0 + 3] : -1;
        const int n3 = (j3 >= 0 ? j3 : j0)/topk, k3 = (j3 >= 0 ? j3 : j0) - n3*topk;
        const int y3 = n3*nb12 + (k3 % ne11)*nb11 - ya;
#endif

        global const uint  * qp = qp0;
        global const half  * dp = dp0;
        global const float * yp = src1 + ya + (lane/4)*32 + 4*(lane%4);

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, pair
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
                const float4 wl = q4_0_idn_lo(u, d, -8.0f*d), wh = q4_0_idn_hi(u, d, -8.0f*d);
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
                const float4 wl = q4_0_idn_lo(u, d, -8.0f*d), wh = q4_0_idn_hi(u, d, -8.0f*d);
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
            global float * o = dst + n0*nb2 + k0*nb1 + row;
            o[0] = s00; o[1] = s10;
            if (j1 >= 0) { o = dst + n1*nb2 + k1*nb1 + row; o[0] = s01; o[1] = s11; }
#if NCOL_CT > 2
            if (j2 >= 0) { o = dst + n2*nb2 + k2*nb1 + row; o[0] = s02; o[1] = s12; }
#endif
#if NCOL_CT > 3
            if (j3 >= 0) { o = dst + n3*nb2 + k3*nb1 + row; o[0] = s03; o[1] = s13; }
#endif
        }
        if (j1 < 0
#if NCOL_CT > 2
            || j2 < 0
#endif
#if NCOL_CT > 3
            || j3 < 0
#endif
            ) {
            break;
        }
    }
}
