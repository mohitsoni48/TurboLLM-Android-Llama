#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Prefill weight GEMM in fp16 FMA for Mali: dst[t][o] = sum_k w[o][k] * a[t][k].
// - the activations are rounded to fp16 into an image (x = token, y = group of 4 inputs), and each token row
//   whose largest magnitude would not fit is scaled by a power of two that is undone on the fp32 result;
// - the weights are expanded to fp16 just before the GEMM, in groups of 4*F16_OB rows:
//   [row / (4*F16_OB)][k / 4][F16_OB][4 inputs][4 outputs];
// - a work-item computes 4 (kernel_mul_mm_f16_img) or 2 tokens (kernel_mul_mm_f16_img_tb2) x 4*F16_OB outputs in half4
//   sums over a range of inputs, each output summed in the same order by both; longer inputs are split into ranges whose
//   results are added up in fp32 in dst.
// Built with -DDQ_Q4_0, -DDQ_Q4_1, -DDQ_Q5_0, -DDQ_Q5_1, -DDQ_Q8_0, -DDQ_Q2_K, -DDQ_Q3_K, -DDQ_Q4_K, -DDQ_Q5_K, -DDQ_Q6_K,
// -DDQ_IQ2_XXS, -DDQ_IQ2_XS, -DDQ_IQ2_S, -DDQ_IQ3_XXS, -DDQ_IQ3_S, -DDQ_IQ4_NL or -DDQ_IQ4_XS for the matching dequantize
// kernel (the iq2 and iq3 ones after their grid file, e.g. iq2_s_grid.cl).

#define F16_TB_MAX 4
#define F16_OB 4
// blocks of 32 weights per work-item of the dequantize kernels (set by the host, which launches them)
#ifndef F16_DQ_NB
#define F16_DQ_NB 1
#endif

// largest magnitude kept in fp16 without scaling the row
#define F16_ACT_MAX 4096.0f

__constant sampler_t smp_f16 = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

// the largest magnitude of a row over the work-group: by subgroups where the device has them (work_group_reduce_max is
// much slower on Mali), exact in any order; part holds one value per subgroup
#if defined(cl_khr_subgroups) || defined(cl_intel_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define F16_ACT_SG
#endif
inline float f16_act_amax(float x, local float * part) {
#ifdef F16_ACT_SG
    x = sub_group_reduce_max(x);
    if (get_sub_group_local_id() == 0) {
        part[get_sub_group_id()] = x;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = part[0];
    for (uint i = 1; i < get_num_sub_groups(); i++) {
        m = fmax(m, part[i]);
    }
    return m;
#else
    return work_group_reduce_max(x);
#endif
}

kernel void kernel_f16_act_to_image(
        global const char * src,
        ulong offset,
        ulong nb1,
        int K,
        write_only image2d_t img,
        global float * tscale
) {
    local float part[64];
    const int t   = get_group_id(0);
    const int tid = get_local_id(0);
    const int nth = get_local_size(0);
    global const float4 * x = (global const float4 *)(src + offset + t*nb1);

    float amax = 0.0f;
    for (int s = tid; s < K/4; s += nth) {
        const float4 v = fabs(x[s]);
        amax = fmax(amax, fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3)));
    }
    amax = f16_act_amax(amax, part);

    int e = 0;
    if (amax > F16_ACT_MAX) {
        e = (int)ceil(log2(amax / F16_ACT_MAX));
    }
    const float scale = ldexp(1.0f, -e);
    for (int s = tid; s < K/4; s += nth) {
        write_imageh(img, (int2)(t, s), convert_half4(x[s] * scale));
    }
    if (tid == 0) {
        tscale[t] = ldexp(1.0f, e);
    }
}

// The weight rows can belong to up to three matrices that share the activations (Q/K/V, gate/up): groups of 4 rows
// from m4_1 on go to dst1 and from m4_2 on to dst2.
// Only the groups of 4 inputs [s0, s1) are summed in half; with acc set, the fp32 result is added to dst.
// tb tokens per work-item: more reuse every weight load (the loads limit this kernel), fewer leave work-groups idle.
inline void f16_img_gemm(
        const int tb,
        read_only image2d_t img,
        global const half4 * w,
        global const float * tscale,
        global char * dst0,
        ulong offsetd0,
        int ldd0,
        global char * dst1,
        ulong offsetd1,
        int ldd1,
        global char * dst2,
        ulong offsetd2,
        int ldd2,
        int m4_1,
        int m4_2,
        int K4,
        int M4,
        int N,
        int s0,
        int s1,
        int acc_dst
) {
    const int t0 = get_global_id(0)*tb;
    const int o0 = get_global_id(2)*F16_OB;
    if (o0 >= M4 || t0 >= N) {
        return;
    }

    global char * dst = dst0;
    ulong offsetd = offsetd0;
    int ldd = ldd0;
    int oo = o0;
    if (o0 >= m4_2) {
        dst = dst2;
        offsetd = offsetd2;
        ldd = ldd2;
        oo = o0 - m4_2;
    } else if (o0 >= m4_1) {
        dst = dst1;
        offsetd = offsetd1;
        ldd = ldd1;
        oo = o0 - m4_1;
    }

    half4 acc[F16_TB_MAX][F16_OB];
    for (int i = 0; i < tb; i++) {
        for (int j = 0; j < F16_OB; j++) {
            acc[i][j] = 0;
        }
    }

    global const half4 * wp = w + ((size_t)o0*K4 + s0*F16_OB)*4;
    for (int s = s0; s < s1; s++) {
        half4 a[F16_TB_MAX];
        for (int i = 0; i < tb; i++) {
            a[i] = read_imageh(img, smp_f16, (int2)(t0 + i, s));
        }
        for (int j = 0; j < F16_OB; j++) {
            const half4 w0 = wp[4*j + 0];
            const half4 w1 = wp[4*j + 1];
            const half4 w2 = wp[4*j + 2];
            const half4 w3 = wp[4*j + 3];
            for (int i = 0; i < tb; i++) {
                acc[i][j] += w0*a[i].s0;
                acc[i][j] += w1*a[i].s1;
                acc[i][j] += w2*a[i].s2;
                acc[i][j] += w3*a[i].s3;
            }
        }
        wp += 4*F16_OB;
    }

    for (int i = 0; i < tb; i++) {
        const int t = t0 + i;
        if (t < N) {
            const float sc = tscale[t];
            global float * d = (global float *)(dst + offsetd) + (size_t)t*ldd;
            for (int j = 0; j < F16_OB; j++) {
                float4 r = convert_float4(acc[i][j])*sc;
                if (acc_dst) {
                    r += vload4(oo + j, d);
                }
                vstore4(r, oo + j, d);
            }
        }
    }
}

#define F16_IMG_GEMM_ARGS \
        read_only image2d_t img, global const half4 * w, global const float * tscale, \
        global char * dst0, ulong offsetd0, int ldd0, global char * dst1, ulong offsetd1, int ldd1, \
        global char * dst2, ulong offsetd2, int ldd2, int m4_1, int m4_2, int K4, int M4, int N, int s0, int s1, int acc_dst
#define F16_IMG_GEMM_CALL(tb) \
    f16_img_gemm(tb, img, w, tscale, dst0, offsetd0, ldd0, dst1, offsetd1, ldd1, dst2, offsetd2, ldd2, m4_1, m4_2, K4, M4, N, \
                 s0, s1, acc_dst)

kernel void kernel_mul_mm_f16_img(F16_IMG_GEMM_ARGS) {
    F16_IMG_GEMM_CALL(4);
}

kernel void kernel_mul_mm_f16_img_tb2(F16_IMG_GEMM_ARGS) {
    F16_IMG_GEMM_CALL(2);
}

#if defined(DQ_IQ4_XS) || defined(DQ_IQ4_NL)
// the iq4_nl / iq4_xs code points (kvalues_iq4nl)
constant float iq4nl_values[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f, 1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f,
};
#define IQ4NL4(n) ((float4)(iq4nl_values[(n).x], iq4nl_values[(n).y], iq4nl_values[(n).z], iq4nl_values[(n).w]))
#endif

#if defined(DQ_Q3_K)
// scale s (0..15, one per 16 weights) of the 12 packed bytes p of a q3_K block, as dequantize_row_q3_K unpacks them
inline int q3k_scale(global const uchar * p, int s) {
    const int lo = (s < 8 ? p[s] : (p[s - 8] >> 4)) & 0xF;
    const int hi = (p[8 + s % 4] >> (2*(s / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}
// weights of sub-block sb (32 weights: bits 2*(sb%4) of 32 qs bytes, bit sb of the 32 hmask bytes; 4 subtracted where it is 0)
inline float4 q3k_vals(uchar4 q, uchar4 h, int sb) {
    return convert_float4(convert_int4((q >> (uchar4)(2*(sb % 4))) & (uchar4)3) - 4 + 4*convert_int4((h >> (uchar4)sb) & (uchar4)1));
}
#endif

#if defined(DQ_IQ3_XXS) || defined(DQ_IQ3_S) || defined(DQ_IQ2_XXS) || defined(DQ_IQ2_XS) || defined(DQ_IQ2_S)
// 4 weights of group g of a sub-block: the 4 grid bytes (iq2: half g%2 of an 8-byte grid entry), negated by bits
// 4*(g%2) .. 4*(g%2)+3 of the sign byte s of the 8 weights of groups g & ~1 and g | 1
inline float4 grid_vals(uint grid, uint s, int g) {
    const uint b = s >> (4*(g % 2));
    return convert_float4(as_uchar4(grid))*((float4)1.0f - 2.0f*convert_float4((uint4)(b, b >> 1, b >> 2, b >> 3) & (uint4)1));
}
#endif

// Eight work-items expand block ib (32 weights) of 4 consecutive rows, one group of 4 inputs each (get_global_id(0) % 8, the
// rows from 4*(get_global_id(0) / 8)): it decodes 4 weights per row and writes them as 4 half4 of 4 rows each, so the
// work-items of a block read and write adjacent words. A work-item does F16_DQ_NB blocks (the host passes it), ib0 =
// F16_DQ_NB*get_global_id(1) on.
// The block layouts are the flattened ones the backend keeps for the int8 GEMM (see mul_mm_q8_1_mma.cl).
#if defined(DQ_Q4_0) || defined(DQ_Q4_1) || defined(DQ_Q5_0) || defined(DQ_Q5_1) || defined(DQ_Q8_0) || defined(DQ_Q4_K) || \
    defined(DQ_Q5_K) || defined(DQ_Q6_K) || defined(DQ_IQ4_XS) || defined(DQ_Q2_K) || defined(DQ_Q3_K) || defined(DQ_IQ3_XXS) || \
    defined(DQ_IQ3_S) || defined(DQ_IQ4_NL) || defined(DQ_IQ2_XXS) || defined(DQ_IQ2_XS) || defined(DQ_IQ2_S)
kernel void kernel_f16_dequant(
        global const uint * q,
        global const uint * qh,
        global const half * d,
        global const half * m,
        global const half * s,
        global half4 * dst,
        ulong dst_off,
        int K,
        int row0,
        int n_rows
) {
    const int g   = get_global_id(0) % 8;
    const int r4  = get_global_id(0) / 8;
    const int ib0 = F16_DQ_NB*get_global_id(1);
    const int nb  = K / 32;
    if (4*r4 >= n_rows || ib0 >= nb) {
        return;
    }

    float4 v[F16_DQ_NB][4];
    for (int jb = 0; jb < F16_DQ_NB; jb++) {
        const int ib = min(ib0 + jb, nb - 1);
        int    blk[4];
        float2 sc[4];
#if defined(DQ_Q2_K)
        float2 mn[4];
#endif
        for (int i = 0; i < 4; i++) {
            blk[i] = (row0 + 4*r4 + i)*nb + ib;
#if defined(DQ_Q4_K) || defined(DQ_Q5_K) || defined(DQ_Q6_K)
            // pre-multiplied sub-block scales from kernel_mma_q4_K_scales (q4_K, q5_K) / kernel_mma_q6_K_scales
            sc[i] = vload_half2(blk[i], s);
#elif defined(DQ_IQ4_XS)
            // super-block blk / 8: d, the low 4 bits of the sub-block scales in sl (passed as qh), the high 2 in sh (passed as m)
            {
                const int  ibs = blk[i] / 8;
                const int  sb  = blk[i] % 8;
                const uint sh  = ((global const ushort *)m)[ibs];
                const uint sl  = ((global const uchar *)qh)[ibs*4 + sb/2];
                const int  ls  = (int)(((sl >> (4*(sb % 2))) & 0xF) | (((sh >> (2*sb)) & 3) << 4));
                sc[i] = (float2)(vload_half(ibs, d)*(float)(ls - 32), 0.0f);
            }
#elif defined(DQ_Q3_K)
            // super-block blk / 8: d, the 12 packed scale bytes (passed as m); the first and second 16 weights have a scale each
            {
                const int   ibs = blk[i] / 8;
                const int   sb  = blk[i] % 8;
                const float dd  = vload_half(ibs, d);
                global const uchar * p = (global const uchar *)m + ibs*12;
                sc[i] = (float2)(dd*(float)q3k_scale(p, 2*sb), dd*(float)q3k_scale(p, 2*sb + 1));
            }
#elif defined(DQ_Q2_K)
            // super-block blk / 8: d and dmin (half2, passed as d), a scale byte per 16 weights (passed as qh): scale and min nibbles
            {
                const float2 dm = vload_half2(blk[i] / 8, d);
                const uint   s0 = ((global const uchar *)qh)[2*blk[i]];
                const uint   s1 = ((global const uchar *)qh)[2*blk[i] + 1];
                sc[i] = (float2)(dm.x*(float)(s0 & 0xF), dm.x*(float)(s1 & 0xF));
                mn[i] = (float2)(dm.y*(float)(s0 >> 4),  dm.y*(float)(s1 >> 4));
            }
#elif defined(DQ_IQ3_XXS)
            // the scale in the top 4 bits of the sub-block's sign word (sas, passed as qh)
            sc[i] = (float2)(vload_half(blk[i] / 8, d)*(0.5f + (float)(qh[blk[i]] >> 28))*0.5f, 0.0f);
#elif defined(DQ_IQ3_S)
            // a scale nibble per sub-block (sc, passed as s)
            {
                const uint s4 = ((global const uchar *)s)[blk[i] / 2];
                sc[i] = (float2)(vload_half(blk[i] / 8, d)*(float)(1 + 2*((s4 >> (4*(blk[i] % 2))) & 0xF)), 0.0f);
            }
#elif defined(DQ_IQ2_XXS)
            // the scale in the top 4 bits of the sub-block's sign word (sas, passed as qh)
            sc[i] = (float2)(vload_half(blk[i] / 8, d)*(0.5f + (float)(qh[blk[i]] >> 28))*0.25f, 0.0f);
#elif defined(DQ_IQ2_XS) || defined(DQ_IQ2_S)
            // a scale byte per sub-block (sc, passed as s): the low nibble for its first 16 weights, the high one for the others
            {
                const float dd = vload_half(blk[i] / 8, d);
                const uint  s8 = ((global const uchar *)s)[blk[i]];
                sc[i] = (float2)(dd*(0.5f + (float)(s8 & 0xF))*0.25f, dd*(0.5f + (float)(s8 >> 4))*0.25f);
            }
#elif defined(DQ_Q4_1) || defined(DQ_Q5_1)
            sc[i] = (float2)(vload_half(blk[i], d), vload_half(blk[i], m));
#else
            sc[i] = (float2)(vload_half(blk[i], d), 0.0f);
#endif
        }

        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q5_0) || defined(DQ_Q5_1)
            // as q4_0 / q4_1, with the fifth bit of weight e in bit e of qh (q5_0: 16 subtracted)
            const uchar4 b  = as_uchar4(q[blk[i]*4 + g % 4]);
            const uint   h  = qh[blk[i]] >> (4*g);
            const uchar4 hb = convert_uchar4((uint4)(h, h >> 1, h >> 2, h >> 3) & (uint4)1) << (uchar4)4;
            const float4 n  = convert_float4((g < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4)) | hb);
#if defined(DQ_Q5_0)
            v[jb][i] = sc[i].x*(n - 16.0f);
#else
            v[jb][i] = sc[i].x*n + sc[i].y;
#endif
#elif defined(DQ_Q4_0) || defined(DQ_Q4_1)
            // weight e is the low nibble of byte e for e < 16, else the high nibble of byte e - 16
            const uchar4 b = as_uchar4(q[blk[i]*4 + g % 4]);
            const float4 n = convert_float4(g < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
#if defined(DQ_Q4_0)
            v[jb][i] = sc[i].x*(n - 8.0f);
#else
            v[jb][i] = sc[i].x*n + sc[i].y;
#endif
#elif defined(DQ_Q8_0)
            v[jb][i] = sc[i].x*convert_float4(as_char4(q[blk[i]*8 + g]));
#elif defined(DQ_Q4_K)
            // sub-blocks 2p and 2p+1 are the low and high nibbles of the same 32 bytes
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b = as_uchar4(q[ibs*32 + (sb/2)*8 + g]);
            v[jb][i] = sc[i].x*convert_float4((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) + sc[i].y;
#elif defined(DQ_Q5_K)
            // as q4_K, with the fifth bit of weight l of sub-block sb in bit sb of qh byte l
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b  = as_uchar4(q[ibs*32 + (sb/2)*8 + g]);
            const uchar4 hb = ((as_uchar4(qh[ibs*8 + g]) >> (uchar4)sb) & (uchar4)1) << (uchar4)4;
            v[jb][i] = sc[i].x*convert_float4(((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) | hb) + sc[i].y;
#elif defined(DQ_IQ4_XS) || defined(DQ_IQ4_NL)
            // the nibbles as in q4_0 (16 bytes per sub-block of 32), each the index of a code point
            const uchar4 b = as_uchar4(q[blk[i]*4 + g % 4]);
            v[jb][i] = sc[i].x*IQ4NL4(g < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
#elif defined(DQ_Q3_K) || defined(DQ_Q2_K)
            // see dequantize_row_q3_K / q2_K: sub-block sb is bits 2*(sb%4) of the 32 qs bytes of half sb/4
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b = as_uchar4(q[ibs*16 + (sb/4)*8 + g]);
#if defined(DQ_Q3_K)
            v[jb][i] = (g < 4 ? sc[i].x : sc[i].y)*q3k_vals(b, as_uchar4(qh[ibs*8 + g]), sb);
#else
            v[jb][i] = (g < 4 ? sc[i].x : sc[i].y)*convert_float4((b >> (uchar4)(2*(sb % 4))) & (uchar4)3) - (g < 4 ? mn[i].x : mn[i].y);
#endif
#elif defined(DQ_IQ3_XXS)
            // group g: grid index byte g of the sub-block's 8, sign code 7*(g/2) of its sign word
            const uint sa = qh[blk[i]];
            v[jb][i] = sc[i].x*grid_vals(iq3_xxs_grid[((global const uchar *)q)[blk[i]*8 + g]], iq3_xxs_signs((sa >> (7*(g/2))) & 127u), g);
#elif defined(DQ_IQ3_S)
            // group g: grid index byte g of the sub-block's 8 with bit g of its qh byte (qh) as bit 8, sign byte g/2 of its 4 (sg,
            // passed as m)
            const uint idx = ((global const uchar *)q)[blk[i]*8 + g] | (((((global const uchar *)qh)[blk[i]] >> g) & 1u) << 8);
            v[jb][i] = sc[i].x*grid_vals(iq3_s_grid[idx], ((global const uchar *)m)[blk[i]*4 + g/2], g);
#elif defined(DQ_IQ2_XXS)
            // group g: half g%2 of the grid entry of index byte g/2 of the sub-block's 4, sign code 7*(g/2) of its sign word
            const uint idx = ((global const uchar *)q)[blk[i]*4 + g/2];
            v[jb][i] = sc[i].x*grid_vals(iq2_xxs_grid[2*idx + g%2], iq2_xxs_signs((qh[blk[i]] >> (7*(g/2))) & 127u), g);
#elif defined(DQ_IQ2_XS)
            // group g: half g%2 of the grid entry of the low 9 bits of index word g/2 of the sub-block's 4, the sign code in
            // its top 7 bits
            const uint qw = ((global const ushort *)q)[blk[i]*4 + g/2];
            v[jb][i] = (g < 4 ? sc[i].x : sc[i].y)*grid_vals(iq2_xs_grid[2*(qw & 511u) + g%2], iq2_xs_signs(qw >> 9), g);
#elif defined(DQ_IQ2_S)
            // group g: half g%2 of the grid entry of index byte g/2 of the sub-block's 4 with bits 2*(g/2), 2*(g/2)+1 of its qh
            // byte (qh) as bits 8 and 9, sign byte g/2 of its 4 (sg, passed as m)
            const uint idx = ((global const uchar *)q)[blk[i]*4 + g/2] | (((((global const uchar *)qh)[blk[i]] >> (2*(g/2))) & 3u) << 8);
            v[jb][i] = (g < 4 ? sc[i].x : sc[i].y)*grid_vals(iq2_s_grid[2*idx + g%2], ((global const uchar *)m)[blk[i]*4 + g/2], g);
#elif defined(DQ_Q6_K)
            // see dequantize_row_q6_K: sub-block sb uses quarter sb%4 of half sb/4
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const int h   = sb / 4;
            const int qt  = sb % 4;
            const uchar4 lo = as_uchar4(q[ibs*32 + h*16 + (qt & 1)*8 + g]);
            const uchar4 hi = as_uchar4(qh[ibs*16 + h*8 + g]);
            const int4 n = convert_int4(((lo >> (uchar4)((qt/2)*4)) & (uchar4)0xF) | (((hi >> (uchar4)(qt*2)) & (uchar4)3) << (uchar4)4)) - 32;
            v[jb][i] = (g < 4 ? sc[i].x : sc[i].y)*convert_float4(n);
#endif
        }
    }

    const int K4 = K / 4;
    for (int jb = 0; jb < F16_DQ_NB && ib0 + jb < nb; jb++) {
        global half4 * out = dst + dst_off + (((size_t)(r4 / F16_OB)*K4 + (ib0 + jb)*8)*F16_OB + r4 % F16_OB)*4 + g*F16_OB*4;
        out[0] = convert_half4((float4)(v[jb][0].s0, v[jb][1].s0, v[jb][2].s0, v[jb][3].s0));
        out[1] = convert_half4((float4)(v[jb][0].s1, v[jb][1].s1, v[jb][2].s1, v[jb][3].s1));
        out[2] = convert_half4((float4)(v[jb][0].s2, v[jb][1].s2, v[jb][2].s2, v[jb][3].s2));
        out[3] = convert_half4((float4)(v[jb][0].s3, v[jb][1].s3, v[jb][2].s3, v[jb][3].s3));
    }
}
#endif

#if defined(DQ_Q4_0) || defined(DQ_Q4_1) || defined(DQ_Q5_0) || defined(DQ_Q5_1) || defined(DQ_Q8_0) || defined(DQ_Q4_K) || \
    defined(DQ_Q5_K) || defined(DQ_Q6_K) || defined(DQ_IQ4_XS) || defined(DQ_Q2_K) || defined(DQ_Q3_K) || defined(DQ_IQ3_XXS) || \
    defined(DQ_IQ3_S) || defined(DQ_IQ4_NL) || defined(DQ_IQ2_XXS) || defined(DQ_IQ2_XS) || defined(DQ_IQ2_S)
// The same expansion from the layouts the CPU backend keeps, read in place (src + src_off): its repacked weights, q4_0,
// iq4_nl and q8_0 in groups of 4 rows (block_q4_0x4, block_iq4_nlx4, block_q8_0x4: the 4 scales, then chunks of 1 << ils
// bytes of the 4 rows in turn, the nibbles of q4_0 xor 8), q4_K, q5_K and q6_K in groups of 8 rows (block_q4_Kx8,
// block_q5_Kx8, block_q6_Kx8), and the plain block_q4_1, block_q5_0, block_q5_1, block_q2_K, block_q3_K, block_iq2_xxs,
// block_iq2_xs, block_iq2_s, block_iq3_xxs, block_iq3_s and block_iq4_xs, which it does not repack (blocks of 22, 66, 74, 82,
// 98 and 110 bytes are only 2-byte aligned, so their 4-byte words are read with vload4). Chunks are 8 bytes on CPUs with
// int8 matrix multiply and 4 bytes on CPUs with only the dot
// product (ils 3 or 2). The k-quant scales are rounded to f16 as kernel_mma_q4_K_scales and kernel_mma_q6_K_scales round
// them, so the weights equal those of kernel_f16_dequant.
kernel void kernel_f16_dequant_cpu(
        global const uchar * src,
        ulong src_off,
        global half4 * dst,
        ulong dst_off,
        int K,
        int row0,
        int n_rows,
        int ils
) {
    const int gr  = get_global_id(0) % 8;
    const int r4  = get_global_id(0) / 8;
    const int ib0 = F16_DQ_NB*get_global_id(1);
    const int nb  = K / 32;
    if (4*r4 >= n_rows || ib0 >= nb) {
        return;
    }
    src += src_off;
    const int row = row0 + 4*r4;

    float4 v[F16_DQ_NB][4];
    for (int jb = 0; jb < F16_DQ_NB; jb++) {
        const int ib = min(ib0 + jb, nb - 1);
#if defined(DQ_Q4_0) || defined(DQ_Q8_0) || defined(DQ_IQ4_NL)
#if defined(DQ_Q4_0) || defined(DQ_IQ4_NL)
        global const uchar * blk = src + ((size_t)(row/4)*nb + ib)*72;
#else
        global const uchar * blk = src + ((size_t)(row/4)*nb + ib)*136;
#endif
        float sc[4];
        for (int i = 0; i < 4; i++) {
            sc[i] = vload_half(i, (global const half *)blk);
        }
#elif defined(DQ_Q5_0) || defined(DQ_Q5_1)
        global const uchar * blk[4];
        float2 sc[4];
        uint   qhv[4];
        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q5_0)
            blk[i] = src + ((size_t)(row + i)*nb + ib)*22;
            sc[i]  = (float2)(vload_half(0, (global const half *)blk[i]), 0.0f);
            const uchar4 h4 = vload4(0, blk[i] + 2);
#else
            blk[i] = src + ((size_t)(row + i)*nb + ib)*24;
            sc[i]  = (float2)(vload_half(0, (global const half *)blk[i]), vload_half(1, (global const half *)blk[i]));
            const uchar4 h4 = vload4(0, blk[i] + 4);
#endif
            qhv[i] = (uint)h4.x | ((uint)h4.y << 8) | ((uint)h4.z << 16) | ((uint)h4.w << 24);
        }
#elif defined(DQ_Q4_1)
        global const uchar * blk[4];
        float2 sc[4];
        for (int i = 0; i < 4; i++) {
            blk[i] = src + ((size_t)(row + i)*nb + ib)*20;
            sc[i] = (float2)(vload_half(0, (global const half *)blk[i]), vload_half(1, (global const half *)blk[i]));
        }
#elif defined(DQ_IQ4_XS)
        // block_iq4_xs: d, scales_h, scales_l[4], qs[128]
        const int sb = ib % 8;
        global const uchar * blk[4];
        float2 sc[4];
        for (int i = 0; i < 4; i++) {
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*136;
            const uint sh = *(global const ushort *)(blk[i] + 2);
            const uint sl = blk[i][4 + sb/2];
            const int  ls = (int)(((sl >> (4*(sb % 2))) & 0xF) | (((sh >> (2*sb)) & 3) << 4));
            sc[i] = (float2)(vload_half(0, (global const half *)blk[i])*(float)(ls - 32), 0.0f);
        }
#elif defined(DQ_IQ2_XXS) || defined(DQ_IQ2_XS) || defined(DQ_IQ2_S)
        const int sb = ib % 8;
        global const uchar * blk[4];
        float2 sc[4];
#if defined(DQ_IQ2_XXS)
        uint   sa[4];  // the sign word of the sub-block
#endif
        for (int i = 0; i < 4; i++) {
#if defined(DQ_IQ2_XXS)
            // block_iq2_xxs: d, then per sub-block its 4 grid index bytes and its sign word
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*66;
            sa[i]  = as_uint(vload4(0, blk[i] + 2 + 8*sb + 4));
            sc[i]  = (float2)(vload_half(0, (global const half *)blk[i])*(0.5f + (float)(sa[i] >> 28))*0.25f, 0.0f);
#else
#if defined(DQ_IQ2_XS)
            // block_iq2_xs: d, qs[32] (index words), scales[8]
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*74;
            const uint s8 = blk[i][66 + sb];
#else
            // block_iq2_s: d, qs[64] (32 grid index bytes, then 32 sign bytes), qh[8], scales[8]
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*82;
            const uint s8 = blk[i][74 + sb];
#endif
            const float dd = vload_half(0, (global const half *)blk[i]);
            sc[i] = (float2)(dd*(0.5f + (float)(s8 & 0xF))*0.25f, dd*(0.5f + (float)(s8 >> 4))*0.25f);
#endif
        }
#elif defined(DQ_Q3_K) || defined(DQ_Q2_K) || defined(DQ_IQ3_XXS) || defined(DQ_IQ3_S)
        const int sb = ib % 8;
        global const uchar * blk[4];
        float2 sc[4];
#if defined(DQ_Q2_K)
        float2 mn[4];
#elif defined(DQ_IQ3_XXS) || defined(DQ_IQ3_S)
        uint   sa[4];  // iq3_xxs: the sign word of the sub-block; iq3_s: its qh byte
#endif
        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q3_K)
            // block_q3_K: hmask[32], qs[64], scales[12], d
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*110;
            const float dd = vload_half(0, (global const half *)(blk[i] + 108));
            sc[i] = (float2)(dd*(float)q3k_scale(blk[i] + 96, 2*sb), dd*(float)q3k_scale(blk[i] + 96, 2*sb + 1));
#elif defined(DQ_Q2_K)
            // block_q2_K: scales[16], qs[64], d, dmin
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*84;
            const float2 dm = vload_half2(0, (global const half *)(blk[i] + 80));
            const uint   s0 = blk[i][2*sb];
            const uint   s1 = blk[i][2*sb + 1];
            sc[i] = (float2)(dm.x*(float)(s0 & 0xF), dm.x*(float)(s1 & 0xF));
            mn[i] = (float2)(dm.y*(float)(s0 >> 4),  dm.y*(float)(s1 >> 4));
#elif defined(DQ_IQ3_XXS)
            // block_iq3_xxs: d, qs[64], the sign words [8]
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*98;
            sa[i]  = as_uint(vload4(0, blk[i] + 66 + 4*sb));
            sc[i]  = (float2)(vload_half(0, (global const half *)blk[i])*(0.5f + (float)(sa[i] >> 28))*0.5f, 0.0f);
#else
            // block_iq3_s: d, qs[64], qh[8], signs[32], scales[4]
            blk[i] = src + ((size_t)(row + i)*(nb/8) + ib/8)*110;
            sa[i]  = blk[i][66 + sb];
            const uint s4 = blk[i][106 + sb/2];
            sc[i]  = (float2)(vload_half(0, (global const half *)blk[i])*(float)(1 + 2*((s4 >> (4*(sb % 2))) & 0xF)), 0.0f);
#endif
        }
#else
        const int sb = ib % 8;
        float2 sc[4];
#if defined(DQ_Q4_K) || defined(DQ_Q5_K)
#if defined(DQ_Q4_K)
        global const uchar * blk = src + ((size_t)(row/8)*(nb/8) + ib/8)*1152;
#else
        // block_q5_Kx8: d[8], dmin[8], scales[96] as in block_q4_Kx8, then qh (256 bytes) and qs (1024), both interleaved
        global const uchar * blk = src + ((size_t)(row/8)*(nb/8) + ib/8)*1408;
#endif
        // the 12 scale bytes of sub-block sb hold the 8 rows in the q4_K packing, row r in the place of sub-block r
        global const uchar * g = blk + 32 + sb*12;
        for (int i = 0; i < 4; i++) {
            const int r = row % 8 + i;
            uchar sc_d;
            uchar sc_m;
            if (r < 4) {
                sc_d = g[r] & 63;
                sc_m = g[r + 4] & 63;
            } else {
                sc_d = (g[r + 4] & 0xF) | ((g[r - 4] >> 6) << 4);
                sc_m = (g[r + 4] >> 4) | ((g[r] >> 6) << 4);
            }
            const float d    = vload_half(r, (global const half *)blk);
            const float dmin = vload_half(8 + r, (global const half *)blk);
            sc[i] = convert_float2(convert_half2_rte((float2)(d * sc_d, -dmin * sc_m)));
        }
#else
        global const uchar * blk = src + ((size_t)(row/8)*(nb/8) + ib/8)*1680;
        const int h  = sb / 4;
        const int qt = sb % 4;
        const int is = h*8 + qt*2;
        global const char * s = (global const char *)(blk + 16);
        for (int i = 0; i < 4; i++) {
            const int r = row % 8 + i;
            const float d = vload_half(r, (global const half *)blk);
            sc[i] = convert_float2(convert_half2_rte((float2)(d * s[is*8 + r], d * s[(is + 1)*8 + r])));
        }
#endif
#endif

        // byte j of a row's plain block is byte j % IL of the chunk (j / IL)*R + r of the repacked one, R rows per group, chunks
        // of IL = 1 << ils bytes; j is a multiple of 4, so the 4 bytes read are in one chunk
#define CPU_CHUNK(j, R, r) (((((j) >> ils)*(R) + (r)) << ils) + ((j) & ((1 << ils) - 1)))

        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q4_0)
            const int r = row % 4 + i;
            const int j = 4*(gr % 4);
            const uchar4 b = as_uchar4(*(global const uint *)(blk + 8 + CPU_CHUNK(j, 4, r)) ^ 0x88888888u);
            const float4 n = convert_float4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
            v[jb][i] = sc[i]*(n - 8.0f);
#elif defined(DQ_IQ4_NL)
            // block_iq4_nlx4: as block_q4_0x4, the nibbles not xored
            const int r = row % 4 + i;
            const int j = 4*(gr % 4);
            const uchar4 b = as_uchar4(*(global const uint *)(blk + 8 + CPU_CHUNK(j, 4, r)));
            v[jb][i] = sc[i]*IQ4NL4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
#elif defined(DQ_Q8_0)
            const int r = row % 4 + i;
            const int j = 4*gr;
            v[jb][i] = sc[i]*convert_float4(as_char4(*(global const uint *)(blk + 8 + CPU_CHUNK(j, 4, r))));
#elif defined(DQ_Q5_0) || defined(DQ_Q5_1)
#if defined(DQ_Q5_0)
            const uchar4 b  = vload4(0, blk[i] + 6 + 4*(gr % 4));
#else
            const uchar4 b  = vload4(0, blk[i] + 8 + 4*(gr % 4));
#endif
            const uint   h  = qhv[i] >> (4*gr);
            const uchar4 hb = convert_uchar4((uint4)(h, h >> 1, h >> 2, h >> 3) & (uint4)1) << (uchar4)4;
            const float4 n  = convert_float4((gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4)) | hb);
#if defined(DQ_Q5_0)
            v[jb][i] = sc[i].x*(n - 16.0f);
#else
            v[jb][i] = sc[i].x*n + sc[i].y;
#endif
#elif defined(DQ_Q4_1)
            const uchar4 b = as_uchar4(*(global const uint *)(blk[i] + 4 + 4*(gr % 4)));
            v[jb][i] = sc[i].x*convert_float4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4)) + sc[i].y;
#elif defined(DQ_Q3_K)
            const uchar4 b = vload4(0, blk[i] + 32 + 32*(sb/4) + 4*gr);
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*q3k_vals(b, vload4(0, blk[i] + 4*gr), sb);
#elif defined(DQ_Q2_K)
            const uchar4 b = as_uchar4(*(global const uint *)(blk[i] + 16 + 32*(sb/4) + 4*gr));
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*convert_float4((b >> (uchar4)(2*(sb % 4))) & (uchar4)3) - (gr < 4 ? mn[i].x : mn[i].y);
#elif defined(DQ_IQ2_XXS)
            v[jb][i] = sc[i].x*grid_vals(iq2_xxs_grid[2*blk[i][2 + 8*sb + gr/2] + gr%2], iq2_xxs_signs((sa[i] >> (7*(gr/2))) & 127u), gr);
#elif defined(DQ_IQ2_XS)
            const uint qw = *(global const ushort *)(blk[i] + 2 + 8*sb + 2*(gr/2));
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*grid_vals(iq2_xs_grid[2*(qw & 511u) + gr%2], iq2_xs_signs(qw >> 9), gr);
#elif defined(DQ_IQ2_S)
            const uint idx = blk[i][2 + 4*sb + gr/2] | (((blk[i][66 + sb] >> (2*(gr/2))) & 3u) << 8);
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*grid_vals(iq2_s_grid[2*idx + gr%2], blk[i][34 + 4*sb + gr/2], gr);
#elif defined(DQ_IQ3_XXS)
            v[jb][i] = sc[i].x*grid_vals(iq3_xxs_grid[blk[i][2 + 8*sb + gr]], iq3_xxs_signs((sa[i] >> (7*(gr/2))) & 127u), gr);
#elif defined(DQ_IQ3_S)
            const uint idx = blk[i][2 + 8*sb + gr] | (((sa[i] >> gr) & 1u) << 8);
            v[jb][i] = sc[i].x*grid_vals(iq3_s_grid[idx], blk[i][74 + 4*sb + gr/2], gr);
#elif defined(DQ_IQ4_XS)
            const uchar4 b = as_uchar4(*(global const uint *)(blk[i] + 8 + 16*sb + 4*(gr % 4)));
            v[jb][i] = sc[i].x*IQ4NL4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
#elif defined(DQ_Q5_K)
            const int r = row % 8 + i;
            const int j = 32*(sb/2) + 4*gr;
            const uchar4 b  = as_uchar4(*(global const uint *)(blk + 384 + CPU_CHUNK(j, 8, r)));
            const uchar4 hb = ((as_uchar4(*(global const uint *)(blk + 128 + CPU_CHUNK(4*gr, 8, r))) >> (uchar4)sb) & (uchar4)1) << (uchar4)4;
            v[jb][i] = sc[i].x*convert_float4(((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) | hb) + sc[i].y;
#elif defined(DQ_Q4_K)
            const int r = row % 8 + i;
            const int j = 32*(sb/2) + 4*gr;
            const uchar4 b = as_uchar4(*(global const uint *)(blk + 128 + CPU_CHUNK(j, 8, r)));
            v[jb][i] = sc[i].x*convert_float4((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) + sc[i].y;
#else
            const int r  = row % 8 + i;
            const int jl = 64*h + 32*(qt & 1) + 4*gr;
            const int jh = 32*h + 4*gr;
            const uchar4 lo = as_uchar4(*(global const uint *)(blk + 144  + CPU_CHUNK(jl, 8, r)));
            const uchar4 hi = as_uchar4(*(global const uint *)(blk + 1168 + CPU_CHUNK(jh, 8, r)));
            const int4 n = convert_int4(((lo >> (uchar4)((qt/2)*4)) & (uchar4)0xF) | (((hi >> (uchar4)(qt*2)) & (uchar4)3) << (uchar4)4)) - 32;
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*convert_float4(n);
#endif
        }
    }

    const int K4 = K / 4;
    for (int jb = 0; jb < F16_DQ_NB && ib0 + jb < nb; jb++) {
        global half4 * out = dst + dst_off + (((size_t)(r4 / F16_OB)*K4 + (ib0 + jb)*8)*F16_OB + r4 % F16_OB)*4 + gr*F16_OB*4;
        out[0] = convert_half4((float4)(v[jb][0].s0, v[jb][1].s0, v[jb][2].s0, v[jb][3].s0));
        out[1] = convert_half4((float4)(v[jb][0].s1, v[jb][1].s1, v[jb][2].s1, v[jb][3].s1));
        out[2] = convert_half4((float4)(v[jb][0].s2, v[jb][1].s2, v[jb][2].s2, v[jb][3].s2));
        out[3] = convert_half4((float4)(v[jb][0].s3, v[jb][1].s3, v[jb][2].s3, v[jb][3].s3));
    }
#undef CPU_CHUNK
}
#endif

#ifdef DQ_Q4_K
// For each q4_K sub-block, store (d * scale, -dmin * min) as f16 so the GEMMs do not decode the 6-bit scales
// (kernel_f16_dequant here and kernel_mul_mm_q8_1_mma).
kernel void kernel_mma_q4_K_scales(
        global const uchar * src_s,
        global const half  * src_d,
        global const half  * src_dm,
        global half        * dst,
        ulong n_blk
) {
    const ulong ib = get_global_id(0);
    if (ib >= n_blk) {
        return;
    }

    global const uchar * sc = src_s + ib*12;
    const float d    = vload_half(ib, src_d);
    const float dmin = vload_half(ib, src_dm);
    for (int sb = 0; sb < 8; sb++) {
        uchar sc_d;
        uchar sc_m;
        if (sb < 4) {
            sc_d = sc[sb] & 63;
            sc_m = sc[sb + 4] & 63;
        } else {
            sc_d = (sc[sb + 4] & 0xF) | ((sc[sb - 4] >> 6) << 4);
            sc_m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
        }
        vstore_half2((float2)(d * sc_d, -dmin * sc_m), ib*8 + sb, dst);
    }
}
#endif

#ifdef DQ_Q6_K
// For each q6_K sub-block of 32, store d times the scales of its two halves as f16.
kernel void kernel_mma_q6_K_scales(
        global const char * src_s,
        global const half * src_d,
        global half       * dst,
        ulong n_blk
) {
    const ulong ib = get_global_id(0);
    if (ib >= n_blk) {
        return;
    }

    const float d = vload_half(ib, src_d);
    for (int sb = 0; sb < 8; sb++) {
        // same scale order as the h, qt mapping of the q6_K dequantization
        const int is = (sb / 4)*8 + (sb % 4)*2;
        vstore_half2((float2)(d * src_s[ib*16 + is], d * src_s[ib*16 + is + 1]), ib*8 + sb, dst);
    }
}
#endif

// MUL_MAT_ID of a prompt batch (ggml_cl_mul_mat_id_f16_img). The (token, slot) pairs routed to each expert are sorted into
// tiles of 32 positions (moe_sort_by_expert.cl): post_router[p] = token*topk + slot, or -1 for an unused position, and
// emap[tile] = the tile's expert. Column p of the activation image holds the activation row of position p, converted as
// kernel_f16_act_to_image converts a token; the GEMM multiplies it by the weights of the tile's expert, which must lie in
// [e0, e1) (the experts expanded into the weight buffer, M4 groups of 4 rows each), and writes the outputs to the dst row of
// (token, slot). Every output is summed as in f16_img_gemm.
kernel void kernel_f16_act_to_image_moe(
        global const char * src,
        ulong offset,
        ulong nb11,
        ulong nb12,
        int ne11,
        int K,
        write_only image2d_t img,
        global float * tscale,
        global const int * post_router,
        global const int * total_tiles,
        int topk
) {
    local float part[64];
    const int p = get_group_id(0);
    if (p >= total_tiles[0]*32) {
        return;
    }
    const int r = post_router[p];
    if (r < 0) {
        return;
    }
    const int tok  = r / topk;
    const int slot = r - tok*topk;
    const int tid = get_local_id(0);
    const int nth = get_local_size(0);
    global const float4 * x = (global const float4 *)(src + offset + (ulong)(slot % ne11)*nb11 + (ulong)tok*nb12);

    float amax = 0.0f;
    for (int s = tid; s < K/4; s += nth) {
        const float4 v = fabs(x[s]);
        amax = fmax(amax, fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3)));
    }
    amax = f16_act_amax(amax, part);

    int e = 0;
    if (amax > F16_ACT_MAX) {
        e = (int)ceil(log2(amax / F16_ACT_MAX));
    }
    const float scale = ldexp(1.0f, -e);
    for (int s = tid; s < K/4; s += nth) {
        write_imageh(img, (int2)(p, s), convert_half4(x[s] * scale));
    }
    if (tid == 0) {
        tscale[p] = ldexp(1.0f, e);
    }
}

inline void f16_img_gemm_moe(
        const int tb,
        read_only image2d_t img,
        global const half4 * w,
        global const float * tscale,
        global char * dst,
        ulong offsetd,
        int ld1,
        int ld2,
        int topk,
        global const int * post_router,
        global const ushort * emap,
        global const int * total_tiles,
        int e0,
        int e1,
        int K4,
        int M4,
        int s0,
        int s1,
        int acc_dst
) {
    const int t0 = get_global_id(0)*tb;
    const int o0 = get_global_id(2)*F16_OB;
    const int tile = t0 / 32;
    if (o0 >= M4 || tile >= total_tiles[0]) {
        return;
    }
    const int e = emap[tile];
    if (e < e0 || e >= e1) {
        return;
    }

    half4 acc[F16_TB_MAX][F16_OB];
    for (int i = 0; i < tb; i++) {
        for (int j = 0; j < F16_OB; j++) {
            acc[i][j] = 0;
        }
    }

    global const half4 * wp = w + ((size_t)((e - e0)*M4 + o0)*K4 + s0*F16_OB)*4;
    for (int s = s0; s < s1; s++) {
        half4 a[F16_TB_MAX];
        for (int i = 0; i < tb; i++) {
            a[i] = read_imageh(img, smp_f16, (int2)(t0 + i, s));
        }
        for (int j = 0; j < F16_OB; j++) {
            const half4 w0 = wp[4*j + 0];
            const half4 w1 = wp[4*j + 1];
            const half4 w2 = wp[4*j + 2];
            const half4 w3 = wp[4*j + 3];
            for (int i = 0; i < tb; i++) {
                acc[i][j] += w0*a[i].s0;
                acc[i][j] += w1*a[i].s1;
                acc[i][j] += w2*a[i].s2;
                acc[i][j] += w3*a[i].s3;
            }
        }
        wp += 4*F16_OB;
    }

    for (int i = 0; i < tb; i++) {
        const int pos = t0 + i;
        const int r = post_router[pos];
        if (r >= 0) {
            const int tok  = r / topk;
            const int slot = r - tok*topk;
            const float sc = tscale[pos];
            global float * dr = (global float *)(dst + offsetd) + (size_t)tok*ld2 + (size_t)slot*ld1;
            for (int j = 0; j < F16_OB; j++) {
                float4 v = convert_float4(acc[i][j])*sc;
                if (acc_dst) {
                    v += vload4(o0 + j, dr);
                }
                vstore4(v, o0 + j, dr);
            }
        }
    }
}

#define F16_IMG_GEMM_MOE_ARGS \
        read_only image2d_t img, global const half4 * w, global const float * tscale, global char * dst, ulong offsetd, \
        int ld1, int ld2, int topk, global const int * post_router, global const ushort * emap, global const int * total_tiles, \
        int e0, int e1, int K4, int M4, int s0, int s1, int acc_dst
#define F16_IMG_GEMM_MOE_CALL(tb) \
    f16_img_gemm_moe(tb, img, w, tscale, dst, offsetd, ld1, ld2, topk, post_router, emap, total_tiles, e0, e1, K4, M4, s0, s1, \
                     acc_dst)

kernel void kernel_mul_mm_f16_img_moe(F16_IMG_GEMM_MOE_ARGS) {
    F16_IMG_GEMM_MOE_CALL(4);
}

kernel void kernel_mul_mm_f16_img_moe_tb2(F16_IMG_GEMM_MOE_ARGS) {
    F16_IMG_GEMM_MOE_CALL(2);
}

#if defined(DQ_Q4_K) || defined(DQ_Q5_K) || defined(DQ_Q6_K)
// kernel_f16_dequant for q4_K, q5_K and q6_K with the sub-block scales decoded here instead of read from the pre-multiplied
// scale buffer (kernel_mma_q4_K_scales, kernel_mma_q6_K_scales), which would cost 4 bytes per 32 weights of every weight; the
// scales are rounded to f16 as those kernels round them, so the weights are the same. sc: the 12 (q4_K, q5_K) or 16 (q6_K)
// scale bytes of each block of 256, d, dm: its scale and min scale (dm unused for q6_K).
kernel void kernel_f16_dequant_ks(
        global const uint * q,
        global const uint * qh,
        global const uchar * sc8,
        global const half * d,
        global const half * dm,
        global half4 * dst,
        ulong dst_off,
        int K,
        int row0,
        int n_rows
) {
    const int gr  = get_global_id(0) % 8;
    const int r4  = get_global_id(0) / 8;
    const int ib0 = F16_DQ_NB*get_global_id(1);
    const int nb  = K / 32;
    if (4*r4 >= n_rows || ib0 >= nb) {
        return;
    }

    float4 v[F16_DQ_NB][4];
    for (int jb = 0; jb < F16_DQ_NB; jb++) {
        const int ib = min(ib0 + jb, nb - 1);
        int    blk[4];
        float2 sc[4];
        for (int i = 0; i < 4; i++) {
            blk[i] = (row0 + 4*r4 + i)*nb + ib;
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
#if defined(DQ_Q4_K) || defined(DQ_Q5_K)
            global const uchar * g = sc8 + ibs*12;
            uchar sc_d;
            uchar sc_m;
            if (sb < 4) {
                sc_d = g[sb] & 63;
                sc_m = g[sb + 4] & 63;
            } else {
                sc_d = (g[sb + 4] & 0xF) | ((g[sb - 4] >> 6) << 4);
                sc_m = (g[sb + 4] >> 4) | ((g[sb] >> 6) << 4);
            }
            const float dd   = vload_half(ibs, d);
            const float dmin = vload_half(ibs, dm);
            sc[i] = convert_float2(convert_half2_rte((float2)(dd * sc_d, -dmin * sc_m)));
#else
            global const char * g = (global const char *)sc8 + ibs*16;
            const int is = (sb / 4)*8 + (sb % 4)*2;
            const float dd = vload_half(ibs, d);
            sc[i] = convert_float2(convert_half2_rte((float2)(dd * g[is], dd * g[is + 1])));
#endif
        }

        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q4_K)
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b = as_uchar4(q[ibs*32 + (sb/2)*8 + gr]);
            v[jb][i] = sc[i].x*convert_float4((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) + sc[i].y;
#elif defined(DQ_Q5_K)
            // as q4_K, with the fifth bit of weight l of sub-block sb in bit sb of qh byte l
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b  = as_uchar4(q[ibs*32 + (sb/2)*8 + gr]);
            const uchar4 hb = ((as_uchar4(qh[ibs*8 + gr]) >> (uchar4)sb) & (uchar4)1) << (uchar4)4;
            v[jb][i] = sc[i].x*convert_float4(((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) | hb) + sc[i].y;
#else
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const int h   = sb / 4;
            const int qt  = sb % 4;
            const uchar4 lo = as_uchar4(q[ibs*32 + h*16 + (qt & 1)*8 + gr]);
            const uchar4 hi = as_uchar4(qh[ibs*16 + h*8 + gr]);
            const int4 n = convert_int4(((lo >> (uchar4)((qt/2)*4)) & (uchar4)0xF) | (((hi >> (uchar4)(qt*2)) & (uchar4)3) << (uchar4)4)) - 32;
            v[jb][i] = (gr < 4 ? sc[i].x : sc[i].y)*convert_float4(n);
#endif
        }
    }

    const int K4 = K / 4;
    for (int jb = 0; jb < F16_DQ_NB && ib0 + jb < nb; jb++) {
        global half4 * out = dst + dst_off + (((size_t)(r4 / F16_OB)*K4 + (ib0 + jb)*8)*F16_OB + r4 % F16_OB)*4 + gr*F16_OB*4;
        out[0] = convert_half4((float4)(v[jb][0].s0, v[jb][1].s0, v[jb][2].s0, v[jb][3].s0));
        out[1] = convert_half4((float4)(v[jb][0].s1, v[jb][1].s1, v[jb][2].s1, v[jb][3].s1));
        out[2] = convert_half4((float4)(v[jb][0].s2, v[jb][1].s2, v[jb][2].s2, v[jb][3].s2));
        out[3] = convert_half4((float4)(v[jb][0].s3, v[jb][1].s3, v[jb][2].s3, v[jb][3].s3));
    }
}
#endif
