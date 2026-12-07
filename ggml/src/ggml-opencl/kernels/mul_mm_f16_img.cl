#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Prefill weight GEMM in fp16 FMA for Mali: dst[t][o] = sum_k w[o][k] * a[t][k].
// - the activations are rounded to fp16 into an image (x = token, y = group of 4 inputs), and each token row
//   whose largest magnitude would not fit is scaled by a power of two that is undone on the fp32 result;
// - the weights are expanded to fp16 just before the GEMM, in groups of 4*F16_OB rows:
//   [row / (4*F16_OB)][k / 4][F16_OB][4 inputs][4 outputs];
// - a work-item computes 4 (kernel_mul_mm_f16_img) or 2 tokens (kernel_mul_mm_f16_img_tb2) x 4*F16_OB outputs in half4
//   sums over a range of inputs, each output summed in the same order by both; longer inputs are split into ranges whose
//   results are added up in fp32 in dst.
// Built with -DDQ_Q4_0, -DDQ_Q4_1, -DDQ_Q8_0, -DDQ_Q4_K or -DDQ_Q6_K for the matching dequantize kernel.

#define F16_TB_MAX 4
#define F16_OB 4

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

// One work-item expands block ib (32 weights) of 4 consecutive rows starting at 4*get_global_id(0): for each group of
// 4 inputs it decodes 4 weights per row and writes them as 4 half4 of 4 rows each.
// The block layouts are the flattened ones the backend keeps for the int8 GEMM (see mul_mm_q8_1_mma.cl).
#if defined(DQ_Q4_0) || defined(DQ_Q4_1) || defined(DQ_Q8_0) || defined(DQ_Q4_K) || defined(DQ_Q6_K)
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
    const int r4 = get_global_id(0);
    const int ib = get_global_id(1);
    const int nb = K / 32;
    if (4*r4 >= n_rows || ib >= nb) {
        return;
    }

    int    blk[4];
    float2 sc[4];
    for (int i = 0; i < 4; i++) {
        blk[i] = (row0 + 4*r4 + i)*nb + ib;
#if defined(DQ_Q4_K) || defined(DQ_Q6_K)
        // pre-multiplied sub-block scales from kernel_mma_q4_K_scales / kernel_mma_q6_K_scales
        sc[i] = vload_half2(blk[i], s);
#elif defined(DQ_Q4_1)
        sc[i] = (float2)(vload_half(blk[i], d), vload_half(blk[i], m));
#else
        sc[i] = (float2)(vload_half(blk[i], d), 0.0f);
#endif
    }

    const int K4 = K / 4;
    global half4 * out = dst + dst_off + (((size_t)(r4 / F16_OB)*K4 + ib*8)*F16_OB + r4 % F16_OB)*4;
    for (int g = 0; g < 8; g++) {
        float4 v[4];
        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q4_0) || defined(DQ_Q4_1)
            // weight e is the low nibble of byte e for e < 16, else the high nibble of byte e - 16
            const uchar4 b = as_uchar4(q[blk[i]*4 + g % 4]);
            const float4 n = convert_float4(g < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
#if defined(DQ_Q4_0)
            v[i] = sc[i].x*(n - 8.0f);
#else
            v[i] = sc[i].x*n + sc[i].y;
#endif
#elif defined(DQ_Q8_0)
            v[i] = sc[i].x*convert_float4(as_char4(q[blk[i]*8 + g]));
#elif defined(DQ_Q4_K)
            // sub-blocks 2p and 2p+1 are the low and high nibbles of the same 32 bytes
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const uchar4 b = as_uchar4(q[ibs*32 + (sb/2)*8 + g]);
            v[i] = sc[i].x*convert_float4((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) + sc[i].y;
#elif defined(DQ_Q6_K)
            // see dequantize_row_q6_K: sub-block sb uses quarter sb%4 of half sb/4
            const int ibs = blk[i] / 8;
            const int sb  = blk[i] % 8;
            const int h   = sb / 4;
            const int qt  = sb % 4;
            const uchar4 lo = as_uchar4(q[ibs*32 + h*16 + (qt & 1)*8 + g]);
            const uchar4 hi = as_uchar4(qh[ibs*16 + h*8 + g]);
            const int4 n = convert_int4(((lo >> (uchar4)((qt/2)*4)) & (uchar4)0xF) | (((hi >> (uchar4)(qt*2)) & (uchar4)3) << (uchar4)4)) - 32;
            v[i] = (g < 4 ? sc[i].x : sc[i].y)*convert_float4(n);
#endif
        }
        out[g*F16_OB*4 + 0] = convert_half4((float4)(v[0].s0, v[1].s0, v[2].s0, v[3].s0));
        out[g*F16_OB*4 + 1] = convert_half4((float4)(v[0].s1, v[1].s1, v[2].s1, v[3].s1));
        out[g*F16_OB*4 + 2] = convert_half4((float4)(v[0].s2, v[1].s2, v[2].s2, v[3].s2));
        out[g*F16_OB*4 + 3] = convert_half4((float4)(v[0].s3, v[1].s3, v[2].s3, v[3].s3));
    }
}
#endif

#if defined(DQ_Q4_0) || defined(DQ_Q4_1) || defined(DQ_Q8_0) || defined(DQ_Q4_K) || defined(DQ_Q6_K)
// The same expansion from the layouts the CPU backend keeps, read in place (src + src_off): its repacked weights, q4_0 and
// q8_0 in groups of 4 rows (block_q4_0x4, block_q8_0x4: the 4 scales, then chunks of 1 << ils bytes of the 4 rows in turn,
// the nibbles of q4_0 xor 8), q4_K and q6_K in groups of 8 rows (block_q4_Kx8, block_q6_Kx8), and the plain block_q4_1, which
// it does not repack. Chunks are 8 bytes on CPUs with int8 matrix multiply and 4 bytes on CPUs with only the dot product
// (ils 3 or 2). The k-quant scales are rounded to f16 as kernel_mma_q4_K_scales and kernel_mma_q6_K_scales round them, so the
// weights equal those of kernel_f16_dequant.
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
    const int r4 = get_global_id(0);
    const int ib = get_global_id(1);
    const int nb = K / 32;
    if (4*r4 >= n_rows || ib >= nb) {
        return;
    }
    src += src_off;
    const int row = row0 + 4*r4;

#if defined(DQ_Q4_0) || defined(DQ_Q8_0)
#if defined(DQ_Q4_0)
    global const uchar * blk = src + ((size_t)(row/4)*nb + ib)*72;
#else
    global const uchar * blk = src + ((size_t)(row/4)*nb + ib)*136;
#endif
    float sc[4];
    for (int i = 0; i < 4; i++) {
        sc[i] = vload_half(i, (global const half *)blk);
    }
#elif defined(DQ_Q4_1)
    global const uchar * blk[4];
    float2 sc[4];
    for (int i = 0; i < 4; i++) {
        blk[i] = src + ((size_t)(row + i)*nb + ib)*20;
        sc[i] = (float2)(vload_half(0, (global const half *)blk[i]), vload_half(1, (global const half *)blk[i]));
    }
#else
    const int sb = ib % 8;
    float2 sc[4];
#if defined(DQ_Q4_K)
    global const uchar * blk = src + ((size_t)(row/8)*(nb/8) + ib/8)*1152;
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
    const int K4 = K / 4;
    global half4 * out = dst + dst_off + (((size_t)(r4 / F16_OB)*K4 + ib*8)*F16_OB + r4 % F16_OB)*4;
    for (int gr = 0; gr < 8; gr++) {
        float4 v[4];
        for (int i = 0; i < 4; i++) {
#if defined(DQ_Q4_0)
            const int r = row % 4 + i;
            const int j = 4*(gr % 4);
            const uchar4 b = as_uchar4(*(global const uint *)(blk + 8 + CPU_CHUNK(j, 4, r)) ^ 0x88888888u);
            const float4 n = convert_float4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4));
            v[i] = sc[i]*(n - 8.0f);
#elif defined(DQ_Q8_0)
            const int r = row % 4 + i;
            const int j = 4*gr;
            v[i] = sc[i]*convert_float4(as_char4(*(global const uint *)(blk + 8 + CPU_CHUNK(j, 4, r))));
#elif defined(DQ_Q4_1)
            const uchar4 b = as_uchar4(*(global const uint *)(blk[i] + 4 + 4*(gr % 4)));
            v[i] = sc[i].x*convert_float4(gr < 4 ? (b & (uchar4)0xF) : (b >> (uchar4)4)) + sc[i].y;
#elif defined(DQ_Q4_K)
            const int r = row % 8 + i;
            const int j = 32*(sb/2) + 4*gr;
            const uchar4 b = as_uchar4(*(global const uint *)(blk + 128 + CPU_CHUNK(j, 8, r)));
            v[i] = sc[i].x*convert_float4((sb & 1) ? (b >> (uchar4)4) : (b & (uchar4)0xF)) + sc[i].y;
#else
            const int r  = row % 8 + i;
            const int jl = 64*h + 32*(qt & 1) + 4*gr;
            const int jh = 32*h + 4*gr;
            const uchar4 lo = as_uchar4(*(global const uint *)(blk + 144  + CPU_CHUNK(jl, 8, r)));
            const uchar4 hi = as_uchar4(*(global const uint *)(blk + 1168 + CPU_CHUNK(jh, 8, r)));
            const int4 n = convert_int4(((lo >> (uchar4)((qt/2)*4)) & (uchar4)0xF) | (((hi >> (uchar4)(qt*2)) & (uchar4)3) << (uchar4)4)) - 32;
            v[i] = (gr < 4 ? sc[i].x : sc[i].y)*convert_float4(n);
#endif
        }
        out[gr*F16_OB*4 + 0] = convert_half4((float4)(v[0].s0, v[1].s0, v[2].s0, v[3].s0));
        out[gr*F16_OB*4 + 1] = convert_half4((float4)(v[0].s1, v[1].s1, v[2].s1, v[3].s1));
        out[gr*F16_OB*4 + 2] = convert_half4((float4)(v[0].s2, v[1].s2, v[2].s2, v[3].s2));
        out[gr*F16_OB*4 + 3] = convert_half4((float4)(v[0].s3, v[1].s3, v[2].s3, v[3].s3));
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
