#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// MUL_MAT_ID of a batch of a few tokens with q6_K experts (flat layout, as in mul_mv_q6_k_f32_ncol.cl), for GPUs with
// 16-wide subgroups: the pairs sorted by expert into tiles of 32 as in mul_mv_id_q4_0_f32_ncol.cl, and the weights of 2 rows
// of a tile's expert dequantized once for NCOL_CT of its pairs at a time, as mul_mv_q6_k_f32_ncol.cl does for a dense
// matmul. Built with NCOL_CT = 2 and 3: more pairs spill registers on Mali-G715.
// ne01 must be even, ne00 a multiple of 256. Strides in floats, as in mul_mv_id_q4_0_f32_ncol.cl.

#ifndef NCOL_CT
#define NCOL_CT 3
#endif

// the 8 weights of one row in pass p, as q6_K_ncol_w in mul_mv_q6_k_f32_ncol.cl
inline void q6_K_idn_w(uint u, uint h, int p, float d, float sa, float sb, float4 * wa, float4 * wb) {
    const uint ha = p == 0 ? (h & 0x03030303u) << 4 : (h & 0x0C0C0C0Cu) << 2;
    const uint hb = p == 0 ? (h & 0x30303030u)      : (h & 0xC0C0C0C0u) >> 2;
    const float da = d*sa, db = d*sb;
    *wa = fma(convert_float4(as_uchar4((u & 0x0F0F0F0Fu) | ha)),        (float4)(da), (float4)(-32.0f*da));
    *wb = fma(convert_float4(as_uchar4(((u >> 4) & 0x0F0F0F0Fu) | hb)), (float4)(db), (float4)(-32.0f*db));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_id_q6_K_f32_ncol(
        global const uchar  * src0_ql,
        global const uchar  * src0_qh,
        global const char   * src0_s,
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

    const int    nb   = ne00/256;
    const int    lane = get_sub_group_local_id();
    const int    row  = get_group_id(0)*2;
    const int    hf   = lane/8;       // half of the super-block
    const int    pl   = 4*(lane%8);   // place in the half
    const size_t r0   = (size_t)emap[tile]*ne01 + row;
    global const int  * pr   = post_router + tile*32;
    global const uint * qlp0 = (global const uint *)(src0_ql + r0*nb*128 + 64*hf + pl);
    global const uint * qhp0 = (global const uint *)(src0_qh + r0*nb*64  + 32*hf + pl);
    global const char * sp0  = src0_s + r0*nb*16 + 8*hf + pl/16;
    global const half * dp0  = src0_d + r0*nb;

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

        global const uint  * qlp = qlp0;
        global const uint  * qhp = qhp0;
        global const char  * sp  = sp0;
        global const half  * dp  = dp0;
        global const float * yp  = src1 + ya + 128*hf + pl;

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, pair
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
                q6_K_idn_w(qlp[8*p], qhp[0], p, vload_half(0, dp), (float)sp[2*p], (float)sp[2*p + 4], &wa, &wb);
                s00 += dot(wa, a0) + dot(wb, b0);
                s01 += dot(wa, a1) + dot(wb, b1);
#if NCOL_CT > 2
                s02 += dot(wa, a2) + dot(wb, b2);
#endif
                q6_K_idn_w(qlp[nb*32 + 8*p], qhp[nb*16], p, vload_half(nb, dp), (float)sp[nb*16 + 2*p], (float)sp[nb*16 + 2*p + 4], &wa, &wb);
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
