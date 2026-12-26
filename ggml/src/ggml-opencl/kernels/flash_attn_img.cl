#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Flash attention on the fp16 GEMM of mul_mm_f16_img.cl, for the cache layout of flash attention (rows of n_embd_gqa per
// token). Per query tile: scores = K x Q by the GEMM, whose epilogue writes fp16 probabilities against the max of each run
// of 16 columns, the row max and sums from the runs, P x V by the GEMM with each run scaled to the row max.
// The K and V rows of the active length are first copied into the weight layout of that GEMM:
// [row / (4*F16_OB)][input / 4][F16_OB][4 inputs][4 outputs] as half4 (rows are the outputs), one block per head.
// The rows of the GEMM are (kv head, query token, query head of that kv head), in that order, Nt rows per kv head.

#ifndef TB_SCORES
#define TB_SCORES 4
#endif
#ifndef TB_PV
#define TB_PV 4
#endif
#define F16_OB 4

// largest magnitude kept in fp16 without scaling the row
#define F16_ACT_MAX 4096.0f

#define FA_DEC_CHUNK 128

// x is -inf (a masked score): compared by its bits, since these programs are built with -cl-finite-math-only, under which a
// compiler may fold a float compare with infinity
#define FA_IS_NEG_INF(x) (as_uint(x) == 0xff800000u)
#define FA_DEC_D     256

// The type of the K or V rows of a cache: f16 (FA_KV_F16), q8_0 blocks (the scale as half, then 32 int8) or q4_0 blocks (the
// scale as half, then 16 bytes: value j of the block in the low 4 bits of byte j, value j + 16 in the high bits, both offset by 8)
#define FA_KV_F16  0
#define FA_KV_Q8_0 1
#define FA_KV_Q4_0 2

// 8 values of a K or V row starting at value i (a multiple of 8)
inline float8 fa_kv_load8(global const char * row, int i, int t) {
    if (t == FA_KV_Q8_0) {
        global const char * blk = row + (i/32)*34;
        return vload_half(0, (global const half *)blk)*convert_float8(vload8(0, blk + 2 + i%32));
    }
    if (t == FA_KV_Q4_0) {
        global const uchar * blk = (global const uchar *)row + (i/32)*18;
        const int j = i%32;
        const uchar8 b = vload8(0, blk + 2 + (j & 15));
        return vload_half(0, (global const half *)blk)*(convert_float8(j < 16 ? (b & (uchar8)(0xF)) : (b >> (uchar8)(4))) - 8.0f);
    }
    return convert_float8(vload8(0, (global const half *)row + i));
}

// 2 values of a K or V row starting at value 2*u
inline float2 fa_kv_load2(global const char * row, int u, int t) {
    if (t == FA_KV_Q8_0) {
        global const char * blk = row + (u/16)*34;
        return vload_half(0, (global const half *)blk)*convert_float2(vload2(0, blk + 2 + 2*(u%16)));
    }
    if (t == FA_KV_Q4_0) {
        global const uchar * blk = (global const uchar *)row + (u/16)*18;
        const int j = 2*(u%16);
        const uchar2 b = vload2(0, blk + 2 + (j & 15));
        return vload_half(0, (global const half *)blk)*(convert_float2(j < 16 ? (b & (uchar2)(0xF)) : (b >> (uchar2)(4))) - 8.0f);
    }
    return vload_half2(u, (global const half *)row);
}

#ifndef FA_DECODE_ONLY
__constant sampler_t smp_fa = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

// Q rows of the tile to the activation image, a power-of-two scale per row as kernel_f16_act_to_image, and smaller where
// the fp16 sums of K x Q could overflow: every partial sum of a row is at most sum|q| * max|k| (kmax: max|k| of each kv
// head, from kernel_fa_k_to_weights), which is kept below 2^15 (raw dot products overflow fp16 where Q and K are large and
// the softmax scale is small, granite: 1/64). The scale is a power of two, so rows that cannot overflow are unchanged.
// A row per work-group of 16 work-items. With subgroups the max and the sum are subgroup reductions (work-group
// reductions are much slower on Mali); the sum only bounds the scale, which is a power of two.
#if defined(cl_khr_subgroups) || defined(cl_intel_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define FA_Q_SG
#endif
kernel void kernel_fa_q_to_image(
        global const char * q,
        ulong offset,
        ulong nb1,
        ulong nb2,
        int K,
        int gqa,
        int Nt,
        int N,
        int q0,
        write_only image2d_t img,
        global float * tscale,
        global const uint * kmax
) {
#ifdef FA_Q_SG
    local float part[2][16];
#endif
    const int r  = get_group_id(0);
    const int rr = r % Nt;
    if (rr >= N) {
        return;
    }
    const int t = q0 + rr/gqa;
    const int h = (r/Nt)*gqa + rr%gqa;
    global const float * x = (global const float *)(q + offset + t*nb1 + h*nb2);
    const int tid = get_local_id(0);
    const int nth = get_local_size(0);

    float amax = 0.0f;
    float asum = 0.0f;
    for (int s = tid; s < K/4; s += nth) {
        const float4 v = fabs(vload4(s, x));
        amax = fmax(amax, fmax(fmax(v.s0, v.s1), fmax(v.s2, v.s3)));
        asum += (v.s0 + v.s1) + (v.s2 + v.s3);
    }
#ifdef FA_Q_SG
    amax = sub_group_reduce_max(amax);
    asum = sub_group_reduce_add(asum);
    if (get_num_sub_groups() > 1) {
        if (get_sub_group_local_id() == 0) {
            part[0][get_sub_group_id()] = amax;
            part[1][get_sub_group_id()] = asum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        amax = part[0][0];
        asum = part[1][0];
        for (int i = 1; i < (int)get_num_sub_groups(); i++) {
            amax = fmax(amax, part[0][i]);
            asum += part[1][i];
        }
    }
#else
    amax = work_group_reduce_max(amax);
    asum = work_group_reduce_add(asum);
#endif

    int e = 0;
    if (amax > F16_ACT_MAX) {
        e = (int)ceil(log2(amax / F16_ACT_MAX));
    }
    const float bound = fmin(asum * as_float(kmax[r/Nt]), 1e30f);
    if (bound > 32768.0f) {
        e = max(e, (int)ceil(log2(bound / 32768.0f)));
    }
    const float scale = ldexp(1.0f, -e);
    for (int s = tid; s < K/4; s += nth) {
        write_imageh(img, (int2)(r, s), convert_half4(vload4(s, x) * scale));
    }
    if (tid == 0) {
        tscale[r] = ldexp(1.0f, e);
    }
}

// 4 values of a K or V row starting at value 4*i4
inline half4 fa_kv_load4(global const char * row, int i4, int t) {
    if (t == FA_KV_Q8_0) {
        global const char * blk = row + (i4/8)*34;
        const float d = vload_half(0, (global const half *)blk);
        return convert_half4(d*convert_float4(vload4(0, blk + 2 + 4*(i4%8))));
    }
    if (t == FA_KV_Q4_0) {
        global const uchar * blk = (global const uchar *)row + (i4/8)*18;
        const float d = vload_half(0, (global const half *)blk);
        const int j = 4*(i4%8);
        const uchar4 b = vload4(0, blk + 2 + (j & 15));
        return convert_half4(d*(convert_float4(j < 16 ? (b & (uchar4)(0xF)) : (b >> (uchar4)(4))) - 8.0f));
    }
    return vload4(i4, (global const half *)row);
}

// K rows [0, n_kv) of every kv head to the weight layout, rows up to n_rows16*16 are zero; the max |k| of each kv head into
// kmax (float bits, zeroed by the host)
kernel void kernel_fa_k_to_weights(
        global const char * k,
        ulong offset,
        ulong nb1,
        ulong nb2,
        global half4 * dst,
        int n_kv,
        int K4,
        int n_rows16,
        int kv_type,
        global uint * kmax
) {
    const int s = get_global_id(0);
    const int G = get_global_id(1);
    const int h = get_global_id(2);
    if (s >= K4 || G >= n_rows16) {
        return;
    }
    half4 v[16];
    half4 m = (half4)(0);
    for (int r = 0; r < 16; r++) {
        const int row = 16*G + r;
        v[r] = row < n_kv ? fa_kv_load4(k + offset + row*nb1 + h*nb2, s, kv_type) : (half4)(0);
        m = fmax(m, fabs(v[r]));
    }
    // the bits of non-negative floats order as unsigned integers
    const float mf = fmax(fmax((float)m.s0, (float)m.s1), fmax((float)m.s2, (float)m.s3));
    if (mf > 0.0f) {
        atomic_max(kmax + h, as_uint(mf));
    }
    global half4 * out = dst + ((size_t)h*n_rows16*K4 + (size_t)G*K4 + s)*16;
    for (int jq = 0; jq < 4; jq++) {
        out[jq*4 + 0] = (half4)(v[4*jq + 0].s0, v[4*jq + 1].s0, v[4*jq + 2].s0, v[4*jq + 3].s0);
        out[jq*4 + 1] = (half4)(v[4*jq + 0].s1, v[4*jq + 1].s1, v[4*jq + 2].s1, v[4*jq + 3].s1);
        out[jq*4 + 2] = (half4)(v[4*jq + 0].s2, v[4*jq + 1].s2, v[4*jq + 2].s2, v[4*jq + 3].s2);
        out[jq*4 + 3] = (half4)(v[4*jq + 0].s3, v[4*jq + 1].s3, v[4*jq + 2].s3, v[4*jq + 3].s3);
    }
}

// V rows [0, n_kv) of every kv head, as the inputs of the P x V GEMM (the outputs are the dv columns), inputs up to
// 4*K4 and outputs up to n_cols16*16 are zero
kernel void kernel_fa_v_to_weights(
        global const char * v,
        ulong offset,
        ulong nb1,
        ulong nb2,
        global half4 * dst,
        int n_kv,
        int dv,
        int K4,
        int n_cols16,
        int kv_type
) {
    const int s = get_global_id(0);
    const int G = get_global_id(1);
    const int h = get_global_id(2);
    if (s >= K4 || G >= n_cols16) {
        return;
    }
    half4 val[4][4];
    for (int i = 0; i < 4; i++) {
        const int row = 4*s + i;
        for (int jq = 0; jq < 4; jq++) {
            const int col = 16*G + 4*jq;
            val[i][jq] = (row < n_kv && col < dv) ? fa_kv_load4(v + offset + row*nb1 + h*nb2, col/4, kv_type) : (half4)(0);
        }
    }
    global half4 * out = dst + ((size_t)h*n_cols16*K4 + (size_t)G*K4 + s)*16;
    for (int jq = 0; jq < 4; jq++) {
        for (int i = 0; i < 4; i++) {
            out[jq*4 + i] = val[i][jq];
        }
    }
}

// The GEMM loops of kernel_mul_mm_f16_img for the row x output tile of one work-item over the groups of 4 inputs [s0, s1):
// acc[i][j] = sum over inputs of w[o0*4 + 4*j + (0..3)] * activation row (x0 + i). The activations of the scores come from
// an image (x = row, y = group of 4 inputs), those of P x V from a buffer of half4 ordered [group of 4 inputs][row].
#define FA_GEMM_ACC(TB, wp, a, acc)                                                 \
    for (int j = 0; j < F16_OB; j++) {                                              \
        const half4 w0 = wp[4*j + 0];                                               \
        const half4 w1 = wp[4*j + 1];                                               \
        const half4 w2 = wp[4*j + 2];                                               \
        const half4 w3 = wp[4*j + 3];                                               \
        for (int i = 0; i < TB; i++) {                                              \
            acc[i][j] += w0*a[i].s0;                                                \
            acc[i][j] += w1*a[i].s1;                                                \
            acc[i][j] += w2*a[i].s2;                                                \
            acc[i][j] += w3*a[i].s3;                                                \
        }                                                                           \
    }                                                                               \
    wp += 4*F16_OB;

#define FA_ZERO(TB, acc)                                                            \
    for (int i = 0; i < TB; i++) {                                                  \
        for (int j = 0; j < F16_OB; j++) {                                          \
            acc[i][j] = 0;                                                          \
        }                                                                           \
    }

// Per query tile (global id 1) and run of 16 columns (global id 0): 1 if a row of the tile has a non-zero mask value in the
// run, else 0 (kernel_fa_scores reads the mask only for the runs marked 1: x + 0 == x). Zero is tested on the bits without
// the sign, since these programs are built with -cl-finite-math-only (-inf is not zero).
kernel void kernel_fa_mask_runs(
        global const char * mask,
        ulong mask_off,
        ulong mask_nb1,
        int mask_type,
        int n_q,
        int tq,
        int n_kv,
        int nz,
        global uchar * flags
) {
    const int z    = get_global_id(0);
    const int tile = get_global_id(1);
    if (z >= nz) {
        return;
    }
    const int q0 = tile*tq;
    const int q1 = min(q0 + tq, n_q);
    const int c1 = min(16*z + 16, n_kv);
    uint any = 0;
    for (int q = q0; q < q1 && any == 0; q++) {
        global const char * row = mask + mask_off + q*mask_nb1;
        for (int c = 16*z; c < c1; c++) {
            const float x = mask_type == 1 ? vload_half(c, (global const half *)row) : ((global const float *)row)[c];
            any |= as_uint(x) << 1;
        }
    }
    flags[(size_t)tile*nz + z] = any != 0;
}

// Number of kv columns that can be visible to the queries [q0, q1): the last column of those rows whose mask is not -inf,
// plus one; n_kv without a mask. One work-group per tile.
kernel void kernel_fa_bounds(
        global const char * mask,
        ulong mask_off,
        ulong mask_nb1,
        int mask_type,
        int n_q,
        int tq,
        int n_kv,
        global int * bounds
) {
    const int tile = get_group_id(0);
    const int q0 = tile*tq;
    const int q1 = min(q0 + tq, n_q);
    int last = 0;
    if (mask_type == 0) {
        last = n_kv;
    } else {
        for (int q = q0; q < q1; q++) {
            global const char * row = mask + mask_off + q*mask_nb1;
            for (int j = get_local_id(0); j < n_kv; j += get_local_size(0)) {
                const float x = mask_type == 1 ? vload_half(j, (global const half *)row) : ((global const float *)row)[j];
                if (!FA_IS_NEG_INF(x)) {
                    last = max(last, j + 1);
                }
            }
        }
    }
    last = work_group_reduce_max(last);
    if (get_local_id(0) == 0) {
        bounds[tile] = last;
    }
}

// scores x = scale * (K x Q) + mask in fp32 (columns from n_kv on are -inf); for every run of 16 columns of a row its max m
// (pmax[row][column / 16]), exp(x - m) as fp16 into the probability buffer p[group of 4 columns][row] (at most 1) and the
// sum of the fp32 exp(x - m) (psum, laid out as pmax). A run whose scores are all -inf has probabilities and sum 0. Column
// runs from the bound of the tile on are not computed. Global id 1 is the kv head.
kernel void kernel_fa_scores(
        read_only image2d_t img,
        global const half4 * w,
        global const float * tscale,
        global half4 * p,
        global float * pmax,
        global float * psum,
        global const char * mask,
        ulong mask_off,
        ulong mask_nb1,
        int mask_type,
        float scale,
        int stride,
        int K4,
        int M4,
        int N,
        int Nt,
        int gqa,
        int q0,
        int n_kv,
        ulong w_stride,
        global const int * bound,
        int tile,
        global const uchar * mruns
) {
    const int t0 = get_global_id(0)*TB_SCORES;
    const int o0 = get_global_id(2)*F16_OB;
    const int bnd = bound[tile];
    if (o0 >= M4 || t0 >= N || 4*o0 >= bnd) {
        return;
    }
    const int head = get_global_id(1);

    half4 acc[TB_SCORES][F16_OB];
    global const half4 * wp = w + head*w_stride + (size_t)o0*K4*4;
    FA_ZERO(TB_SCORES, acc)
    for (int s = 0; s < K4; s++) {
        half4 a[TB_SCORES];
        for (int i = 0; i < TB_SCORES; i++) {
            a[i] = read_imageh(img, smp_fa, (int2)(head*Nt + t0 + i, s));
        }
        FA_GEMM_ACC(TB_SCORES, wp, a, acc)
    }

    // the 16 columns of the work-item are one aligned run of 32 bytes in the mask, read where kernel_fa_mask_runs found
    // a non-zero value in it for a row of the tile
    const bool mrun = mask_type != 0 && mruns[(size_t)tile*(M4/4) + o0/4];
    for (int i = 0; i < TB_SCORES; i++) {
        const int t = t0 + i;
        if (t < N) {
            const float sc = tscale[head*Nt + t]*scale;
            const int row = head*Nt + t;
            global const char * mrow = mask + mask_off + (q0 + t/gqa)*mask_nb1;
            float16 x = (float16)(convert_float4(acc[i][0]), convert_float4(acc[i][1]), convert_float4(acc[i][2]), convert_float4(acc[i][3]))*sc;
            if (4*o0 + 16 <= n_kv) {
                if (mrun && mask_type == 1) {
                    x += vload_half16(o0/4, (global const half *)mrow);
                } else if (mrun && mask_type == 2) {
                    x += vload16(o0/4, (global const float *)mrow);
                }
            } else {
                float xs[16] = { x.s0, x.s1, x.s2, x.s3, x.s4, x.s5, x.s6, x.s7, x.s8, x.s9, x.sa, x.sb, x.sc, x.sd, x.se, x.sf };
                for (int c = 0; c < 16; c++) {
                    if (4*o0 + c >= n_kv) {
                        xs[c] = -INFINITY;
                    } else if (mask_type == 1) {
                        xs[c] += vload_half(4*o0 + c, (global const half *)mrow);
                    } else if (mask_type == 2) {
                        xs[c] += ((global const float *)mrow)[4*o0 + c];
                    }
                }
                x = (float16)(xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6], xs[7], xs[8], xs[9], xs[10], xs[11], xs[12], xs[13], xs[14], xs[15]);
            }
            const float8 m8 = fmax(x.lo, x.hi);
            const float4 m4 = fmax(m8.lo, m8.hi);
            const float  m  = fmax(fmax(m4.s0, m4.s1), fmax(m4.s2, m4.s3));
            const float16 e = FA_IS_NEG_INF(m) ? (float16)(0.0f) : exp(x - m);
            const float4 e4 = e.lo.lo + e.lo.hi + e.hi.lo + e.hi.hi;
            pmax[(size_t)row*(M4/4) + o0/4] = m;
            psum[(size_t)row*(M4/4) + o0/4] = (e4.s0 + e4.s1) + (e4.s2 + e4.s3);
            p[(size_t)(o0 + 0)*stride + row] = convert_half4(e.lo.lo);
            p[(size_t)(o0 + 1)*stride + row] = convert_half4(e.lo.hi);
            p[(size_t)(o0 + 2)*stride + row] = convert_half4(e.hi.lo);
            p[(size_t)(o0 + 3)*stride + row] = convert_half4(e.hi.hi);
        }
    }
}

// kernel_mul_mm_f16_img over the kv heads and over ranges of s_chunk groups of 4 inputs (global id 1 is kv head * n_split +
// split), for P x V: dst[(split*n_head_kv + head)*Nt + t][o] is the sum over the range of the head's weights times the
// probabilities of row head*Nt + t, each times the factor of its run of 16 columns (f[run][row], kernel_fa_stats), summed in
// half within the range and stored as such. Inputs from the bound of the tile on are not read. s_chunk is a multiple of 4.
kernel void kernel_fa_pv(
        global const half4 * p,
        global const half * f,
        global const half4 * w,
        global half * dst,
        int ldd,
        int K4,
        int M4,
        int N,
        int Nt,
        int stride,
        int n_head_kv,
        int n_split,
        int s_chunk,
        ulong w_stride,
        global const int * bound,
        int tile
) {
    const int t0 = get_global_id(0)*TB_PV;
    const int o0 = get_global_id(2)*F16_OB;
    if (o0 >= M4 || t0 >= N) {
        return;
    }
    const int head  = get_global_id(1)/n_split;
    const int split = get_global_id(1)%n_split;
    const int s0 = split*s_chunk;
    const int s1 = min(min(s0 + s_chunk, K4), (bound[tile] + 3)/4);

    half4 acc[TB_PV][F16_OB];
    global const half4 * wp = w + head*w_stride + ((size_t)o0*K4 + s0*F16_OB)*4;
    global const half4 * pp = p + (size_t)s0*stride + head*Nt + t0;
    global const half  * fp = f + (size_t)(s0/4)*stride + head*Nt + t0;
    FA_ZERO(TB_PV, acc)
    half fr[TB_PV];
    for (int s = s0; s < s1; s++) {
        if (s % 4 == 0) {
            for (int i = 0; i < TB_PV; i++) {
                fr[i] = fp[i];
            }
            fp += stride;
        }
        half4 a[TB_PV];
        for (int i = 0; i < TB_PV; i++) {
            a[i] = pp[i]*fr[i];
        }
        pp += stride;
        FA_GEMM_ACC(TB_PV, wp, a, acc)
    }

    for (int i = 0; i < TB_PV; i++) {
        const int t = t0 + i;
        if (t < N) {
            global half * d = dst + ((size_t)(split*n_head_kv + head)*Nt + t)*ldd;
            for (int j = 0; j < F16_OB; j++) {
                vstore4(acc[i][j], o0 + j, d);
            }
        }
    }
}

// From the runs of 16 columns of kernel_fa_scores: the row max M, the factor exp(m - M) of every run (fp16, f[run][row]) and
// the row sum, the sum over the runs of factor * run sum. A work-group takes 16 rows, 16 work-items per row, the 16
// work-items of a subgroup take the runs of one row so that the reads of the run maxima and sums are contiguous.
kernel void kernel_fa_stats(
        global const float * pmax,
        global const float * psum,
        int nz,
        int Nt,
        int N,
        int n_rows,
        int stride,
        global half * f,
        global float * sums,
        global const int * bound,
        int tile
) {
    local float part[256];
    const int lid  = get_local_id(0);
    const int slot = lid & 15;
    const int row  = lid >> 4;
    const int r    = get_group_id(0)*16 + row;
    const bool valid = r < n_rows && r % Nt < N;
    const int bnd = bound[tile];

    float mx = -INFINITY;
    if (valid) {
        for (int z = slot; z < (bnd + 15)/16; z += 16) {
            mx = fmax(mx, pmax[(size_t)r*nz + z]);
        }
    }
    part[lid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    mx = -INFINITY;
    for (int i = 0; i < 16; i++) {
        mx = fmax(mx, part[16*row + i]);
    }
    if (FA_IS_NEG_INF(mx)) {
        mx = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float sum = 0.0f;
    if (valid) {
        for (int z = slot; z < (bnd + 15)/16; z += 16) {
            const float m  = pmax[(size_t)r*nz + z];
            const float fz = FA_IS_NEG_INF(m) ? 0.0f : exp(m - mx);
            f[(size_t)z*stride + r] = convert_half(fz);
            sum += fz*psum[(size_t)r*nz + z];
        }
    }
    part[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (valid && slot == 0) {
        float total = 0.0f;
        for (int i = 0; i < 16; i++) {
            total += part[16*row + i];
        }
        sums[r] = total;
    }
}

// the partial results of the P x V GEMM (half) added up in float, divided by the row sums, in the layout of the op
kernel void kernel_fa_finish(
        global const half * part,
        global const float * sums,
        global char * dst,
        ulong offset,
        ulong nb1,
        ulong nb2,
        int dv,
        int dv_pad,
        int gqa,
        int Nt,
        int N,
        int q0,
        int n_head_kv,
        int n_split
) {
    const int d4 = get_global_id(0);
    const int r  = get_global_id(1);
    const int rr = r % Nt;
    if (4*d4 >= dv || rr >= N) {
        return;
    }
    float4 acc = 0.0f;
    for (int sp = 0; sp < n_split; sp++) {
        acc += vload_half4(d4, part + ((size_t)sp*n_head_kv*Nt + r)*dv_pad);
    }
    const float sum = sums[r];
    acc *= sum > 0.0f ? 1.0f/sum : 0.0f;
    const int t = q0 + rr/gqa;
    const int h = (r/Nt)*gqa + rr%gqa;
    vstore4(acc, d4, (global float *)(dst + offset + t*nb2 + h*nb1));
}

#endif

// Single token. One work-group per (kv head, group of FA_HPW query heads of it, chunk of FA_DEC_CHUNK keys): for every head
// the max, the sum of exp(score - max) and the exp-weighted sum of the V rows of the chunk go to part[head][chunk] as (max,
// sum, DV values); kernel_fa_decode_merge joins the chunks. Needs FA_DEC_CHUNK work-items, D % 8 == 0, D and DV <= 256, DV
// even. ng = FA_DEC_CHUNK/(DV/2) groups of work-items sum different keys of the chunk for the same pair of V columns.
// Group ids: 0 kv head, 1 group of heads, 2 chunk.
#ifdef FA_HPW
#if (defined(cl_khr_subgroups) || defined(cl_intel_subgroups)) && !defined(FA_DEC_NO_SG)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
// K rows by 16-wide subgroups (below)
#define FA_DEC_SG 16
#if defined(cl_khr_subgroup_clustered_reduce) && defined(cl_khr_subgroup_shuffle) && !defined(FA_DEC_NO_CL8)
// rows of at most 64 values by two keys per subgroup at a time (below)
#define FA_DEC_CL8
#endif
// FA_DEC_D64: the build the host takes for K rows of at most 64 values, without the subgroup K path for longer rows (on
// Mali-G715 that path's registers made the kernel spill to memory, also where it does not run)
#endif
// FA_DEC_NO_FOLD: the build the host takes for two or three query heads per work-group, whose partial results
// kernel_fa_decode_merge joins
#if defined(__opencl_c_atomic_order_acq_rel) && defined(__opencl_c_atomic_scope_device) && !defined(FA_DEC_NO_FOLD)
#define FA_DEC_FOLD
// present only where the merge can be folded into the split kernel (the host looks for it)
kernel void kernel_fa_decode_fold_probe(global int * x) {
    x[0] = 0;
}

// The merge of kernel_fa_decode_merge done by the work-group of a head group that finishes last: each work-group counts
// itself in cnt after its partial results are written. The same loops and expressions as kernel_fa_decode_merge. All
// work-items of the work-group call it.
inline void fa_dec_fold(global const float * part, global int * cnt, int n_split, global char * dst, ulong d_off,
                        ulong d_nb1, int DV, int h0, local int * last) {
    const int tid  = get_local_id(0);
    const int slot = get_group_id(0)*get_num_groups(1) + get_group_id(1);
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (tid == 0) {
        *last = atomic_fetch_add_explicit((volatile global atomic_int *)(cnt + slot), 1, memory_order_acq_rel, memory_scope_device) ==
                n_split - 1;
    }
    work_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE, memory_scope_device);
    if (!*last) {
        return;
    }
    const int ps = DV + 2;
    for (int g = 0; g < FA_HPW; g++) {
        const int h = h0 + g;
        global const float * p = part + (size_t)h*n_split*ps;
        float mt = -INFINITY;
        for (int c = 0; c < n_split; c++) {
            mt = fmax(mt, p[c*ps]);
        }
        float lt = 0.0f;
        for (int c = 0; c < n_split; c++) {
            lt += FA_IS_NEG_INF(p[c*ps]) ? 0.0f : exp(p[c*ps] - mt)*p[c*ps + 1];
        }
        global float * out = (global float *)(dst + d_off + h*d_nb1);
        for (int d = tid; d < DV; d += FA_DEC_CHUNK) {
            float a = 0.0f;
            for (int c = 0; c < n_split; c++) {
                if (!FA_IS_NEG_INF(p[c*ps])) {
                    a += exp(p[c*ps] - mt)*p[c*ps + 2 + d];
                }
            }
            out[d] = lt > 0.0f ? a/lt : 0.0f;
        }
    }
    if (tid == 0) {
        atomic_store_explicit((volatile global atomic_int *)(cnt + slot), 0, memory_order_relaxed, memory_scope_device);
    }
}
#endif

kernel void kernel_fa_decode_split(
        global const char * q,
        ulong q_off,
        ulong q_nb2,
        global const char * k,
        ulong k_off,
        ulong k_nb1,
        ulong k_nb2,
        global const char * v,
        ulong v_off,
        ulong v_nb1,
        ulong v_nb2,
        global const char * mask,
        ulong mask_off,
        int mask_type,
        global float * part,
        int D,
        int DV,
        int n_kv,
        int gqa,
        int ng,
        float scale,
        int k_type,
        int v_type,
        global int * cnt,
        global char * dst,
        ulong d_off,
        ulong d_nb1,
        int fold
) {
    local float q_loc[FA_HPW*FA_DEC_D];
    local float p_loc[FA_HPW*FA_DEC_CHUNK];
    local float2 acc_loc[FA_HPW*FA_DEC_CHUNK];
#ifdef FA_DEC_FOLD
    local int fold_last;
#endif
#ifdef FA_DEC_SG
    local float red[FA_HPW*(FA_DEC_CHUNK/FA_DEC_SG)];
    local float vred[(FA_DEC_CHUNK/FA_DEC_SG/2)*FA_HPW*8*FA_DEC_SG];
#endif

    const int hk  = get_group_id(0);
    const int h0  = hk*gqa + get_group_id(1)*FA_HPW;
    const int c   = get_group_id(2);
    const int tid = get_local_id(0);

    for (int i = tid; i < FA_HPW*D; i += FA_DEC_CHUNK) {
        const int g = i >= 3*D ? 3 : i >= 2*D ? 2 : i >= D ? 1 : 0;
        q_loc[i] = ((global const float *)(q + q_off + (h0 + g)*q_nb2))[i - g*D];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // kl: the key of this work-item in the chunk (its score, probability and V weight are at kl in p_loc)
#ifdef FA_DEC_SG
    const bool sgk = get_sub_group_size() == FA_DEC_SG && get_num_sub_groups()*FA_DEC_SG == FA_DEC_CHUNK;
    const int  sgl = get_sub_group_local_id();
    const int  kl  = sgk ? (int)get_sub_group_id()*FA_DEC_SG + sgl : tid;
#else
    const int  kl  = tid;
#endif
    const int key = c*FA_DEC_CHUNK + kl;
    float sc[FA_HPW];
    for (int g = 0; g < FA_HPW; g++) {
        sc[g] = -INFINITY;
    }
    float bias = 0.0f;
    if (key < n_kv) {
        if (mask_type == 1) {
            bias = vload_half(key, (global const half *)(mask + mask_off));
        } else if (mask_type == 2) {
            bias = ((global const float *)(mask + mask_off))[key];
        }
    }
    // a masked key (the cache is padded, see llama_kv_cache) adds nothing: its K row is not read, and the V loop below ends at
    // the last key of the chunk that is not masked
    local int last;
    if (tid == 0) {
        last = -1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const bool live = key < n_kv && !FA_IS_NEG_INF(bias);
    if (live) {
        atomic_max(&last, kl);
    }
#ifdef FA_DEC_SG
    // a subgroup takes its 16 keys one after the other: its work-items read consecutive 16-byte pieces of the K row (on Mali the
    // four work-items of a quad then read one cache line, instead of one row each 2 KB apart) and the dot is summed over the
    // subgroup; the work-item of the key keeps the score
#ifdef FA_DEC_CL8
    // D <= 64: 8 work-items cover a K row, so the two halves of the subgroup take keys j and j + 8 at once and each half sums its
    // dot by a clustered reduction (one reduction per head for two keys; with 16 work-items per key half of them were idle)
    if (sgk && D <= 8*FA_DEC_SG/2) {
        const int l8 = sgl & 7;
        const int hf = sgl >> 3;
        float8 q0[FA_HPW];
        for (int g = 0; g < FA_HPW; g++) {
            q0[g] = 8*l8 < D ? vload8(0, q_loc + g*D + 8*l8) : (float8)(0.0f);
        }
        const int kb = c*FA_DEC_CHUNK + (int)get_sub_group_id()*FA_DEC_SG;
        for (int j = 0; j < FA_DEC_SG/2; j++) {
            const int live0 = sub_group_broadcast((int)live, j);
            const int live1 = sub_group_broadcast((int)live, j + 8);
            if (!live0 && !live1) {
                continue;
            }
            float acc[FA_HPW];
            for (int g = 0; g < FA_HPW; g++) {
                acc[g] = 0.0f;
            }
            if ((hf ? live1 : live0) && 8*l8 < D) {
                global const char * kr = k + k_off + (kb + j + 8*hf)*k_nb1 + hk*k_nb2;
                const float8 kv = fa_kv_load8(kr, 8*l8, k_type);
                for (int g = 0; g < FA_HPW; g++) {
                    acc[g] += dot(kv.lo, q0[g].lo) + dot(kv.hi, q0[g].hi);
                }
            }
            // the key of the other half may be live while this one is not: a key that is not live keeps -inf
            for (int g = 0; g < FA_HPW; g++) {
                const float s = sub_group_clustered_reduce_add(acc[g], 8);
                if (l8 == j && live) {
                    sc[g] = s*scale + bias;
                }
            }
        }
    } else
#endif
#if !(defined(FA_DEC_CL8) && defined(FA_DEC_D64))
    if (sgk) {
        float8 q0[FA_HPW];
        for (int g = 0; g < FA_HPW; g++) {
            q0[g] = 8*sgl < D ? vload8(0, q_loc + g*D + 8*sgl) : (float8)(0.0f);
        }
        const int kb = c*FA_DEC_CHUNK + (int)get_sub_group_id()*FA_DEC_SG;
        for (int j = 0; j < FA_DEC_SG; j++) {
            if (!sub_group_broadcast((int)live, j)) {
                continue;
            }
            global const char * kr = k + k_off + (kb + j)*k_nb1 + hk*k_nb2;
            float acc[FA_HPW];
            for (int g = 0; g < FA_HPW; g++) {
                acc[g] = 0.0f;
            }
            for (int i = 8*sgl; i < D; i += 8*FA_DEC_SG) {
                const float8 kv = fa_kv_load8(kr, i, k_type);
                if (i == 8*sgl) {
                    for (int g = 0; g < FA_HPW; g++) {
                        acc[g] += dot(kv.lo, q0[g].lo) + dot(kv.hi, q0[g].hi);
                    }
                } else {
                    for (int g = 0; g < FA_HPW; g++) {
                        acc[g] += dot(kv.lo, vload4(0, q_loc + g*D + i)) + dot(kv.hi, vload4(0, q_loc + g*D + i + 4));
                    }
                }
            }
            for (int g = 0; g < FA_HPW; g++) {
                const float s = sub_group_reduce_add(acc[g]);
                if (sgl == j) {
                    sc[g] = s*scale + bias;
                }
            }
        }
    } else
#endif
#endif
    if (live) {
        global const char * kr = k + k_off + key*k_nb1 + hk*k_nb2;
        float acc[FA_HPW];
        for (int g = 0; g < FA_HPW; g++) {
            acc[g] = 0.0f;
        }
        for (int i = 0; i < D; i += 8) {
            const float8 kv = fa_kv_load8(kr, i, k_type);
            for (int g = 0; g < FA_HPW; g++) {
                acc[g] += dot(kv.lo, vload4(0, q_loc + g*D + i)) + dot(kv.hi, vload4(0, q_loc + g*D + i + 4));
            }
        }
        for (int g = 0; g < FA_HPW; g++) {
            sc[g] = acc[g]*scale + bias;
        }
    }

    const int n_split = get_num_groups(2);
#ifdef FA_DEC_SG
    float pe_r[FA_HPW];  // the weight of this work-item's key, for the V rows below
    // max and sum over the chunk: in the subgroups, then over the subgroups in local memory
    if (sgk) {
        const int nsg = FA_DEC_CHUNK/FA_DEC_SG;
        const int sg  = get_sub_group_id();
        float m[FA_HPW];
        for (int g = 0; g < FA_HPW; g++) {
            const float t = sub_group_reduce_max(sc[g]);
            if (sgl == 0) {
                red[g*nsg + sg] = t;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int g = 0; g < FA_HPW; g++) {
            m[g] = red[g*nsg];
            for (int s = 1; s < nsg; s++) {
                m[g] = fmax(m[g], red[g*nsg + s]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int g = 0; g < FA_HPW; g++) {
            const float pe = FA_IS_NEG_INF(m[g]) ? 0.0f : exp(sc[g] - m[g]);
            pe_r[g] = pe;
            p_loc[g*FA_DEC_CHUNK + kl] = pe;
            const float t = sub_group_reduce_add(pe);
            if (sgl == 0) {
                red[g*nsg + sg] = t;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            for (int g = 0; g < FA_HPW; g++) {
                float s = 0.0f;
                for (int i = 0; i < nsg; i++) {
                    s += red[g*nsg + i];
                }
                global float * o = part + ((size_t)(h0 + g)*n_split + c)*(DV + 2);
                o[0] = m[g];
                o[1] = s;
            }
        }
    } else
#endif
    {
    // max and sum over the chunk, by trees in local memory (work_group_reduce_* are slower here)
    for (int g = 0; g < FA_HPW; g++) {
        p_loc[g*FA_DEC_CHUNK + tid] = sc[g];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = FA_DEC_CHUNK/2; st > 0; st >>= 1) {
        if (tid < st) {
            for (int g = 0; g < FA_HPW; g++) {
                p_loc[g*FA_DEC_CHUNK + tid] = fmax(p_loc[g*FA_DEC_CHUNK + tid], p_loc[g*FA_DEC_CHUNK + tid + st]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float m[FA_HPW];
    for (int g = 0; g < FA_HPW; g++) {
        m[g] = p_loc[g*FA_DEC_CHUNK];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float pe[FA_HPW];
    for (int g = 0; g < FA_HPW; g++) {
        pe[g] = FA_IS_NEG_INF(m[g]) ? 0.0f : exp(sc[g] - m[g]);
        p_loc[g*FA_DEC_CHUNK + tid] = pe[g];
        acc_loc[g*FA_DEC_CHUNK + tid] = (float2)(pe[g], 0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = FA_DEC_CHUNK/2; st > 0; st >>= 1) {
        if (tid < st) {
            for (int g = 0; g < FA_HPW; g++) {
                acc_loc[g*FA_DEC_CHUNK + tid].x += acc_loc[g*FA_DEC_CHUNK + tid + st].x;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        for (int g = 0; g < FA_HPW; g++) {
            global float * o = part + ((size_t)(h0 + g)*n_split + c)*(DV + 2);
            o[0] = m[g];
            o[1] = acc_loc[g*FA_DEC_CHUNK].x;
        }
    }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n = last + 1;
#ifdef FA_DEC_SG
    // V rows of the subgroup's own keys: a work-item takes 8 V columns (one 16-byte load per row) and gets the weight of the key
    // from its work-item by a broadcast; then the sums of the subgroups are added in local memory, in halves
    if (sgk && DV <= 8*FA_DEC_SG && DV % 8 == 0) {
        const int sg  = get_sub_group_id();
        const int kb  = sg*FA_DEC_SG;
        const int jn  = min(FA_DEC_SG, n - kb);
        float8 va[FA_HPW];
        for (int g = 0; g < FA_HPW; g++) {
            va[g] = (float8)(0.0f);
        }
#ifdef FA_DEC_CL8
        // DV <= 64: the halves take keys j and j + 8 (keys kb + 8.. by the second half); the second half's sums sit in columns
        // 64.. of vred and are added to the first half's at the end
        const bool cl8 = DV <= 8*FA_DEC_SG/2;
        const int  col = cl8 ? 8*(sgl & 7) : 8*sgl;
        if (cl8) {
            const int hf = sgl >> 3;
            for (int j = 0; j < min(FA_DEC_SG/2, jn); j++) {
                float w[FA_HPW];
                for (int g = 0; g < FA_HPW; g++) {
                    const float w0 = sub_group_broadcast(pe_r[g], j);
                    const float w1 = sub_group_broadcast(pe_r[g], j + 8);
                    w[g] = hf ? w1 : w0;
                }
                if (col < DV && j + 8*hf < jn) {
                    global const char * vr = v + v_off + (c*FA_DEC_CHUNK + kb + j + 8*hf)*v_nb1 + hk*v_nb2;
                    const float8 vv = fa_kv_load8(vr, col, v_type);
                    for (int g = 0; g < FA_HPW; g++) {
                        va[g] += w[g]*vv;
                    }
                }
            }
        } else
#else
        const int col = 8*sgl;
#endif
        for (int j = 0; j < jn; j++) {
            float w[FA_HPW];
            for (int g = 0; g < FA_HPW; g++) {
                w[g] = sub_group_broadcast(pe_r[g], j);
            }
            if (col < DV) {
                global const char * vr = v + v_off + (c*FA_DEC_CHUNK + kb + j)*v_nb1 + hk*v_nb2;
                const float8 vv = fa_kv_load8(vr, col, v_type);
                for (int g = 0; g < FA_HPW; g++) {
                    va[g] += w[g]*vv;
                }
            }
        }
#ifdef FA_DEC_CL8
        // slot of this work-item's 8 columns in vred: the second half after the first
        const int vc = cl8 ? 8*sgl : col;
#else
        const int vc = col;
#endif
        for (int h = FA_DEC_CHUNK/FA_DEC_SG/2; h > 0; h >>= 1) {
            if (sg >= h && sg < 2*h && col < DV) {
                for (int g = 0; g < FA_HPW; g++) {
                    vstore8(va[g], 0, vred + ((sg - h)*FA_HPW + g)*(8*FA_DEC_SG) + vc);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg < h && col < DV) {
                for (int g = 0; g < FA_HPW; g++) {
                    va[g] += vload8(0, vred + (sg*FA_HPW + g)*(8*FA_DEC_SG) + vc);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
#ifdef FA_DEC_CL8
        if (cl8 && sg == 0) {
            for (int g = 0; g < FA_HPW; g++) {
                float8 o;
                o.s0 = sub_group_shuffle_xor(va[g].s0, 8);
                o.s1 = sub_group_shuffle_xor(va[g].s1, 8);
                o.s2 = sub_group_shuffle_xor(va[g].s2, 8);
                o.s3 = sub_group_shuffle_xor(va[g].s3, 8);
                o.s4 = sub_group_shuffle_xor(va[g].s4, 8);
                o.s5 = sub_group_shuffle_xor(va[g].s5, 8);
                o.s6 = sub_group_shuffle_xor(va[g].s6, 8);
                o.s7 = sub_group_shuffle_xor(va[g].s7, 8);
                va[g] += o;
            }
        }
        if (sg == 0 && col < DV && !(cl8 && sgl >= 8)) {
#else
        if (sg == 0 && col < DV) {
#endif
            for (int g = 0; g < FA_HPW; g++) {
                vstore8(va[g], 0, part + ((size_t)(h0 + g)*n_split + c)*(DV + 2) + 2 + col);
            }
        }
#ifdef FA_DEC_FOLD
        if (fold) {
            fa_dec_fold(part, cnt, n_split, dst, d_off, d_nb1, DV, h0, &fold_last);
        }
#endif
        return;
    }
#endif
    const int np = DV/2;
    int gk = 0;
    for (int i = 1; i < ng; i++) {
        gk += tid >= i*np;
    }
    if (tid >= ng*np) {
        gk = ng;
    }
    const int u = tid - gk*np;
    float2 acc[FA_HPW];
    for (int g = 0; g < FA_HPW; g++) {
        acc[g] = 0.0f;
    }
    if (gk < ng) {
        for (int j = gk; j < n; j += ng) {
            global const char * vr = v + v_off + (c*FA_DEC_CHUNK + j)*v_nb1 + hk*v_nb2;
            const float2 vv = fa_kv_load2(vr, u, v_type);
            for (int g = 0; g < FA_HPW; g++) {
                acc[g] += p_loc[g*FA_DEC_CHUNK + j]*vv;
            }
        }
        if (gk > 0) {
            for (int g = 0; g < FA_HPW; g++) {
                acc_loc[g*FA_DEC_CHUNK + tid] = acc[g];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (gk == 0) {
        for (int g = 0; g < FA_HPW; g++) {
            for (int i = 1; i < ng; i++) {
                acc[g] += acc_loc[g*FA_DEC_CHUNK + u + i*np];
            }
            vstore2(acc[g], u, part + ((size_t)(h0 + g)*n_split + c)*(DV + 2) + 2);
        }
    }
#ifdef FA_DEC_FOLD
    if (fold) {
        fa_dec_fold(part, cnt, n_split, dst, d_off, d_nb1, DV, h0, &fold_last);
    }
#endif
}
#endif

// one output value per work-item: work-groups of 64 (at most 64: red), group 0 = head, group 1 = range of 64 values. The
// max of the splits by a parallel reduction (exact), the weight exp(m - max), max and sum of each split once per
// work-group in local memory, FA_MERGE_C splits per pass (1024 bytes of local memory with red, as kernel_fa_stats: on
// Mali the kernel then adds no allocation of its own); the sums run over the splits in order, with the same expressions
// as the fold in kernel_fa_decode_split, so both give the same results
#define FA_MERGE_C 64
kernel void kernel_fa_decode_merge(
        global const float * part,
        global char * dst,
        ulong offset,
        ulong nb1,
        int DV,
        int n_split
) {
    local float ml[FA_MERGE_C], wl[FA_MERGE_C], ll[FA_MERGE_C], red[64];
    const int h   = get_group_id(0);
    const int tid = get_local_id(0);
    const int nth = get_local_size(0);
    const int d   = get_group_id(1)*nth + tid;
    const int ps  = DV + 2;
    global const float * p = part + (size_t)h*n_split*ps;

    float m = -INFINITY;
    for (int c = tid; c < n_split; c += nth) {
        m = fmax(m, p[c*ps]);
    }
    red[tid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    float mt = -INFINITY;
    for (int i = 0; i < nth; i++) {
        mt = fmax(mt, red[i]);
    }
    float lt = 0.0f;
    float a  = 0.0f;
    for (int c0 = 0; c0 < n_split; c0 += FA_MERGE_C) {
        const int nc = min(FA_MERGE_C, n_split - c0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int c = tid; c < nc; c += nth) {
            const float mc = p[(c0 + c)*ps];
            ml[c] = mc;
            wl[c] = exp(mc - mt);
            ll[c] = p[(c0 + c)*ps + 1];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int c = 0; c < nc; c++) {
            lt += FA_IS_NEG_INF(ml[c]) ? 0.0f : wl[c]*ll[c];
        }
        if (d < DV) {
            global const float * pv = p + (size_t)c0*ps + 2 + d;
            for (int c = 0; c < nc; c++) {
                if (!FA_IS_NEG_INF(ml[c])) {
                    a += wl[c]*pv[c*ps];
                }
            }
        }
    }
    if (d < DV) {
        global float * out = (global float *)(dst + offset + h*nb1);
        out[d] = lt > 0.0f ? a/lt : 0.0f;
    }
}
