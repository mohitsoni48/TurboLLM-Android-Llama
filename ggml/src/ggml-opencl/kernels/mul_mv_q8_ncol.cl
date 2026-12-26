#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// q4_0, q4_K, q5_K, q6_K and q8_0 weights times a batch of a few columns (tokens) quantized to 8 bits, with the signed
// 8-bit dot products of cl_khr_integer_dot_product, for GPUs with 16-wide subgroups that accelerate them. The fp32
// few-token kernels (mul_mv_q4_0_f32_ncol.cl, mul_mv_q4_k_f32_ncol.cl, mul_mv_q6_k_f32_ncol.cl) convert every weight to
// float once per group of 2 to 4 columns, the single-token kernels once per column, and multiply in fp32; here the weights
// stay bytes, four products take one dot product, and a work-group takes NC (2 or 4) columns. The activations are quantized
// first (kernel_quantize_q8_32): blocks of 32 values with d = max|x|/127 and the sum of the 8-bit values, as the q8_1
// activations of the Vulkan and CUDA integer matmuls (the CPU rounds them to 8 bits per 256 values for the k-quants, per 32
// without the sum for q4_0 and q8_0); that rounding is the only difference from the fp32 kernels. Columns past ne11 in the
// last group read the last column and are not written. ne01 must be even.

#ifndef NC
#define NC 4
#endif

// f32 columns (ne11 of them, ldy floats apart) -> 8-bit blocks of 32: qa holds column c at c*ne00 bytes, da the float2
// {d, d*(sum of the block's 8-bit values)} of its blocks at c*(ne00/32). One work-item per block.
kernel void kernel_quantize_q8_32(
        global const float * src,
        ulong offset,
        int ne00,
        int ldy,
        global char * qa,
        global float2 * da
) {
    src = (global const float *)((global const char *)src + offset);
    const int nb = ne00/32;
    const int ib = get_global_id(0);
    const int c  = get_global_id(1);
    if (ib >= nb) {
        return;
    }
    global const float4 * x = (global const float4 *)(src + (size_t)c*ldy + ib*32);
    float4 v[8];
    float4 m = (float4)(0.0f);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = x[i];
        m = fmax(m, fabs(v[i]));
    }
    const float amax = fmax(fmax(m.x, m.y), fmax(m.z, m.w));
    const float d    = amax/127.0f;
    const float id   = amax > 0.0f ? 127.0f/amax : 0.0f;
    global char4 * q = (global char4 *)(qa + (size_t)c*ne00 + ib*32);
    int s = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const char4 qi = convert_char4_sat_rte(v[i]*id);
        q[i] = qi;
        s += (int)qi.x + (int)qi.y + (int)qi.z + (int)qi.w;
    }
    da[(size_t)c*nb + ib] = (float2)(d, d*(float)s);
}

#define IDOT4(w, a) (dot_4x8packed_ss_int((w).s0, (a).s0) + dot_4x8packed_ss_int((w).s1, (a).s1) + \
                     dot_4x8packed_ss_int((w).s2, (a).s2) + dot_4x8packed_ss_int((w).s3, (a).s3))

#define Q8_OUT(c) { \
    const float r0 = sub_group_reduce_add(s0_##c), r1 = sub_group_reduce_add(s1_##c); \
    if (lane == 0 && col0 + (c) < ne11) { \
        dst[(size_t)(col0 + (c))*ldd + row]     = r0; \
        dst[(size_t)(col0 + (c))*ldd + row + 1] = r1; \
    } }

// q4_K (flat layout: q, 128 bytes per super-block; s, 12 bytes of 6-bit scales and mins; d, dmin). A subgroup takes 2 rows;
// per step lanes 0-7 take super-block ib and lanes 8-15 ib + 1. Lane l takes the 16 bytes at 16*(l%2) of the 32-byte group
// g = (l%8)/2: 16 weights of sub-block 2g (low nibbles) and the 16 at the same places of sub-block 2g + 1 (high nibbles).
// Per sub-block j, with w = d*sc*q - dmin*m and x = da*a: sum(w*x) = da*(d*sc*sum((q - 8)*a) + (8*d*sc - dmin*m)*sum(a)),
// the nibbles become the signed bytes q - 8, and the lane with l%2 == 0 adds the second term from the block's sum.

inline uint q4k_s8(uint x) { return (x + 0x78787878u) ^ 0x80808080u; } // bytes 0..15 -> (char)(q - 8)

#define Q4K_LO(q) (uint4)(q4k_s8((q).s0 & 0x0F0F0F0Fu), q4k_s8((q).s1 & 0x0F0F0F0Fu), \
                          q4k_s8((q).s2 & 0x0F0F0F0Fu), q4k_s8((q).s3 & 0x0F0F0F0Fu))
#define Q4K_HI(q) (uint4)(q4k_s8(((q).s0 >> 4) & 0x0F0F0F0Fu), q4k_s8(((q).s1 >> 4) & 0x0F0F0F0Fu), \
                          q4k_s8(((q).s2 >> 4) & 0x0F0F0F0Fu), q4k_s8(((q).s3 >> 4) & 0x0F0F0F0Fu))

// the factors of the lane's sub-block pair (2g, 2g + 1) of one row: (d*sc, fdes*(zo*d*sc - dmin*m)) for each, where the
// weights were made signed by subtracting zo (q4_K 8, q5_K 16); the scales and mins are packed alike in q4_K and q5_K
inline float4 q4k_q8_coef(uint3 s, uint sh, int hi4, float d, float dm, float fdes, float zo) {
    const uint x = s.s0 >> sh, y = s.s1 >> sh, z = s.s2 >> sh;
    uint sc0, sc1, m0, m1;
    if (hi4) {
        // sub-blocks 4-7: low 4 bits in byte j + 4, high 2 bits in the top of byte j - 4 (scale) or byte j (min)
        sc0 = (z & 0xF)        | ((x >> 2) & 0x30); sc1 = ((z >> 8) & 0xF)  | ((x >> 10) & 0x30);
        m0  = ((z >> 4) & 0xF) | ((y >> 2) & 0x30); m1  = ((z >> 12) & 0xF) | ((y >> 10) & 0x30);
    } else {
        // sub-blocks 0-3: 6-bit scale in byte j, min in byte j + 4
        sc0 = x & 63; sc1 = (x >> 8) & 63;
        m0  = y & 63; m1  = (y >> 8) & 63;
    }
    const float a0 = d*(float)sc0, a1 = d*(float)sc1;
    return (float4)(a0, fdes*(zo*a0 - dm*(float)m0), a1, fdes*(zo*a1 - dm*(float)m1));
}

#define Q4K_COL(c) { \
    const int    cc = min(col0 + (c), ne11 - 1); \
    global const uchar * ap = qa + (size_t)cc*ne00 + ib*256 + 64*g + 16*hf; \
    const uint4  al = *(global const uint4 *)ap; \
    const uint4  ah = *(global const uint4 *)(ap + 32); \
    const float4 dd = *(global const float4 *)(da + ((size_t)cc*(ne00/32) + ib*8 + 2*g)); \
    s0_##c += c0.s0*(dd.s0*(float)IDOT4(l0, al)) + c0.s1*dd.s1 + c0.s2*(dd.s2*(float)IDOT4(h0, ah)) + c0.s3*dd.s3; \
    s1_##c += c1.s0*(dd.s0*(float)IDOT4(l1, al)) + c1.s1*dd.s1 + c1.s2*(dd.s2*(float)IDOT4(h1, ah)) + c1.s3*dd.s3; }

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q4_K_q8_ncol(
        global const uchar  * src0_q,
        global const uchar  * src0_s,
        global const half   * src0_d,
        global const half   * src0_dm,
        global const uchar  * qa,
        global const float2 * da,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldd
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int   nb   = ne00/256;
    const int   lane = get_sub_group_local_id();
    const int   row  = get_group_id(0)*2;
    const int   col0 = get_group_id(1)*NC;
    const int   g    = (lane%8)/2;
    const int   hf   = lane%2;
    const uint  sh   = 16*(g & 1);
    const int   hi4  = g >= 2;
    const float fdes = hf == 0 ? 1.0f : 0.0f;

    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
#if NC > 2
    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
#endif

    for (int ib = lane/8; ib < nb; ib += 2) {
        const size_t b0 = (size_t)row*nb + ib, b1 = b0 + nb;
        const uint4  q0 = *(global const uint4 *)(src0_q + b0*128 + 32*g + 16*hf);
        const uint4  q1 = *(global const uint4 *)(src0_q + b1*128 + 32*g + 16*hf);
        const uint4  l0 = Q4K_LO(q0), h0 = Q4K_HI(q0), l1 = Q4K_LO(q1), h1 = Q4K_HI(q1);
        const float4 c0 = q4k_q8_coef(vload3(0, (global const uint *)(src0_s + b0*12)), sh, hi4,
                                      vload_half(b0, src0_d), vload_half(b0, src0_dm), fdes, 8.0f);
        const float4 c1 = q4k_q8_coef(vload3(0, (global const uint *)(src0_s + b1*12)), sh, hi4,
                                      vload_half(b1, src0_d), vload_half(b1, src0_dm), fdes, 8.0f);
        Q4K_COL(0) Q4K_COL(1)
#if NC > 2
        Q4K_COL(2) Q4K_COL(3)
#endif
    }

    Q8_OUT(0) Q8_OUT(1)
#if NC > 2
    Q8_OUT(2) Q8_OUT(3)
#endif
}

// q5_K (flat layout: q, 128 bytes of low 4 bits per super-block as in q4_K; qh, 32 bytes of high bits: bit 2g of qh[l] for
// weight l of sub-block 2g, bit 2g + 1 for sub-block 2g + 1; s, d, dmin as in q4_K). The lanes as in the q4_K kernel; the
// 5-bit weights become the signed bytes q - 16.

inline uint q5k_s8(uint x) { return (x + 0x70707070u) ^ 0x80808080u; } // bytes 0..31 -> (char)(q - 16)

#define Q5K_W(q, h, sq, sh) q5k_s8((((q) >> (sq)) & 0x0F0F0F0Fu) | ((((h) >> (sh)) & 0x01010101u) << 4))
#define Q5K_UNPACK(q, h, sq, sh) (uint4)(Q5K_W((q).s0, (h).s0, sq, sh), Q5K_W((q).s1, (h).s1, sq, sh), \
                                         Q5K_W((q).s2, (h).s2, sq, sh), Q5K_W((q).s3, (h).s3, sq, sh))

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q5_K_q8_ncol(
        global const uchar  * src0_q,
        global const uchar  * src0_qh,
        global const uchar  * src0_s,
        global const half   * src0_d,
        global const half   * src0_dm,
        global const uchar  * qa,
        global const float2 * da,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldd
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int   nb   = ne00/256;
    const int   lane = get_sub_group_local_id();
    const int   row  = get_group_id(0)*2;
    const int   col0 = get_group_id(1)*NC;
    const int   g    = (lane%8)/2;
    const int   hf   = lane%2;
    const uint  sh   = 16*(g & 1);
    const int   hi4  = g >= 2;
    const float fdes = hf == 0 ? 1.0f : 0.0f;

    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
#if NC > 2
    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
#endif

    for (int ib = lane/8; ib < nb; ib += 2) {
        const size_t b0 = (size_t)row*nb + ib, b1 = b0 + nb;
        const uint4  q0 = *(global const uint4 *)(src0_q + b0*128 + 32*g + 16*hf);
        const uint4  q1 = *(global const uint4 *)(src0_q + b1*128 + 32*g + 16*hf);
        const uint4  e0 = *(global const uint4 *)(src0_qh + b0*32 + 16*hf);
        const uint4  e1 = *(global const uint4 *)(src0_qh + b1*32 + 16*hf);
        const uint4  l0 = Q5K_UNPACK(q0, e0, 0, 2*g), h0 = Q5K_UNPACK(q0, e0, 4, 2*g + 1);
        const uint4  l1 = Q5K_UNPACK(q1, e1, 0, 2*g), h1 = Q5K_UNPACK(q1, e1, 4, 2*g + 1);
        const float4 c0 = q4k_q8_coef(vload3(0, (global const uint *)(src0_s + b0*12)), sh, hi4,
                                      vload_half(b0, src0_d), vload_half(b0, src0_dm), fdes, 16.0f);
        const float4 c1 = q4k_q8_coef(vload3(0, (global const uint *)(src0_s + b1*12)), sh, hi4,
                                      vload_half(b1, src0_d), vload_half(b1, src0_dm), fdes, 16.0f);
        Q4K_COL(0) Q4K_COL(1)
#if NC > 2
        Q4K_COL(2) Q4K_COL(3)
#endif
    }

    Q8_OUT(0) Q8_OUT(1)
#if NC > 2
    Q8_OUT(2) Q8_OUT(3)
#endif
}

// q4_0 (flat layout: q, 16 bytes per block of 32, weight j in the low nibble of byte j and weight j + 16 in the high one; d).
// A subgroup takes 2 rows, lane l blocks l, l + 16, ...; the nibbles become the signed bytes q - 8.

#define Q40_COL(c) { \
    const int    cc = min(col0 + (c), ne11 - 1); \
    global const uchar * ap = qa + (size_t)cc*ne00 + ib*32; \
    const uint4  aa = *(global const uint4 *)ap; \
    const uint4  ab = *(global const uint4 *)(ap + 16); \
    const float  dd = da[(size_t)cc*nb + ib].x; \
    s0_##c += d0*(dd*(float)(IDOT4(l0, aa) + IDOT4(h0, ab))); \
    s1_##c += d1*(dd*(float)(IDOT4(l1, aa) + IDOT4(h1, ab))); }

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q4_0_q8_ncol(
        global const uchar  * src0_q,
        global const half   * src0_d,
        global const uchar  * qa,
        global const float2 * da,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldd
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int nb   = ne00/32;
    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*2;
    const int col0 = get_group_id(1)*NC;

    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
#if NC > 2
    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
#endif

    for (int ib = lane; ib < nb; ib += 16) {
        const size_t b0 = (size_t)row*nb + ib, b1 = b0 + nb;
        const uint4  q0 = *(global const uint4 *)(src0_q + b0*16);
        const uint4  q1 = *(global const uint4 *)(src0_q + b1*16);
        const uint4  l0 = Q4K_LO(q0), h0 = Q4K_HI(q0), l1 = Q4K_LO(q1), h1 = Q4K_HI(q1);
        const float  d0 = vload_half(b0, src0_d), d1 = vload_half(b1, src0_d);
        Q40_COL(0) Q40_COL(1)
#if NC > 2
        Q40_COL(2) Q40_COL(3)
#endif
    }

    Q8_OUT(0) Q8_OUT(1)
#if NC > 2
    Q8_OUT(2) Q8_OUT(3)
#endif
}

// q8_0 (flat layout: q, 32 signed bytes per block; d). A subgroup takes 2 rows, lane l blocks l, l + 16, ...: the weights
// are signed bytes already, a block of a row and a token takes one scale each.

#define Q80_COL(c) { \
    const int    cc = min(col0 + (c), ne11 - 1); \
    global const uchar * ap = qa + (size_t)cc*ne00 + ib*32; \
    const uint4  aa = *(global const uint4 *)ap; \
    const uint4  ab = *(global const uint4 *)(ap + 16); \
    const float  dd = da[(size_t)cc*nb + ib].x; \
    s0_##c += d0*(dd*(float)(IDOT4(w0a, aa) + IDOT4(w0b, ab))); \
    s1_##c += d1*(dd*(float)(IDOT4(w1a, aa) + IDOT4(w1b, ab))); }

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q8_0_q8_ncol(
        global const uchar  * src0_q,
        global const half   * src0_d,
        global const uchar  * qa,
        global const float2 * da,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldd
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int nb   = ne00/32;
    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*2;
    const int col0 = get_group_id(1)*NC;

    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
#if NC > 2
    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
#endif

    for (int ib = lane; ib < nb; ib += 16) {
        const size_t b0 = (size_t)row*nb + ib, b1 = b0 + nb;
        const uint4  w0a = *(global const uint4 *)(src0_q + b0*32), w0b = *(global const uint4 *)(src0_q + b0*32 + 16);
        const uint4  w1a = *(global const uint4 *)(src0_q + b1*32), w1b = *(global const uint4 *)(src0_q + b1*32 + 16);
        const float  d0 = vload_half(b0, src0_d), d1 = vload_half(b1, src0_d);
        Q80_COL(0) Q80_COL(1)
#if NC > 2
        Q80_COL(2) Q80_COL(3)
#endif
    }

    Q8_OUT(0) Q8_OUT(1)
#if NC > 2
    Q8_OUT(2) Q8_OUT(3)
#endif
}

// q6_K (flat layout: ql, 128 bytes of low 4 bits per super-block; qh, 64 bytes of high 2 bits; s, 16 signed 8-bit scales;
// d). Quarter q of half n of a super-block holds the weights 128n + 32q + 0..31: the low nibbles of ql[64n + 32(q%2) + l]
// for q < 2, their high nibbles for q >= 2, and bits 2q, 2q + 1 of qh[32n + l]; scale 8n + 2q + l/16. A subgroup takes 2
// rows; per step lanes 0-7 take super-block ib and lanes 8-15 ib + 1. Lane l takes, of half n = (l%8)/4, quarters
// qq = (l/2)%2 and qq + 2 (the low and high nibbles of the same ql bytes) at places 16*(l%2) + 0..15: 16 weights of each,
// one scale each, as the signed bytes q - 32.

inline uint q6k_s8(uint x) { return (x + 0x60606060u) ^ 0x80808080u; } // bytes 0..63 -> (char)(q - 32)

#define Q6K_W(l, h, sl, shh) q6k_s8((((l) >> (sl)) & 0x0F0F0F0Fu) | ((((h) >> (shh)) & 0x03030303u) << 4))
#define Q6K_UNPACK(l, h, sl, shh) (uint4)(Q6K_W((l).s0, (h).s0, sl, shh), Q6K_W((l).s1, (h).s1, sl, shh), \
                                          Q6K_W((l).s2, (h).s2, sl, shh), Q6K_W((l).s3, (h).s3, sl, shh))

#define Q6K_COL(c) { \
    const int    cc = min(col0 + (c), ne11 - 1); \
    global const uchar * ap = qa + (size_t)cc*ne00 + ib*256 + 128*n + 32*qq + 16*pg; \
    const uint4  aa = *(global const uint4 *)ap; \
    const uint4  ab = *(global const uint4 *)(ap + 64); \
    const size_t ia = (size_t)cc*(ne00/32) + ib*8 + 4*n + qq; \
    const float  da_ = da[ia].x, db_ = da[ia + 2].x; \
    s0_##c += A0a*(da_*(float)IDOT4(w0a, aa)) + A0b*(db_*(float)IDOT4(w0b, ab)); \
    s1_##c += A1a*(da_*(float)IDOT4(w1a, aa)) + A1b*(db_*(float)IDOT4(w1b, ab)); }

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mv_q6_K_q8_ncol(
        global const uchar  * src0_ql,
        global const uchar  * src0_qh,
        global const char   * src0_s,
        global const half   * src0_d,
        global const uchar  * qa,
        global const float2 * da,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldd
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int  nb   = ne00/256;
    const int  lane = get_sub_group_local_id();
    const int  row  = get_group_id(0)*2;
    const int  col0 = get_group_id(1)*NC;
    const int  n    = (lane%8)/4;
    const int  qq   = (lane/2)%2;
    const int  pg   = lane%2;
    const uint shh  = 2*qq;
    const int  is   = 8*n + 2*qq + pg;

    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
#if NC > 2
    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
#endif

    for (int ib = lane/8; ib < nb; ib += 2) {
        const size_t b0 = (size_t)row*nb + ib, b1 = b0 + nb;
        const uint4  l0 = *(global const uint4 *)(src0_ql + b0*128 + 64*n + 32*qq + 16*pg);
        const uint4  h0 = *(global const uint4 *)(src0_qh + b0*64 + 32*n + 16*pg);
        const uint4  l1 = *(global const uint4 *)(src0_ql + b1*128 + 64*n + 32*qq + 16*pg);
        const uint4  h1 = *(global const uint4 *)(src0_qh + b1*64 + 32*n + 16*pg);
        const uint4  w0a = Q6K_UNPACK(l0, h0, 0, shh), w0b = Q6K_UNPACK(l0, h0, 4, shh + 4);
        const uint4  w1a = Q6K_UNPACK(l1, h1, 0, shh), w1b = Q6K_UNPACK(l1, h1, 4, shh + 4);
        const float  d0 = vload_half(b0, src0_d), d1 = vload_half(b1, src0_d);
        const float  A0a = d0*(float)src0_s[b0*16 + is], A0b = d0*(float)src0_s[b0*16 + is + 4];
        const float  A1a = d1*(float)src0_s[b1*16 + is], A1b = d1*(float)src0_s[b1*16 + is + 4];
        Q6K_COL(0) Q6K_COL(1)
#if NC > 2
        Q6K_COL(2) Q6K_COL(3)
#endif
    }

    Q8_OUT(0) Q8_OUT(1)
#if NC > 2
    Q8_OUT(2) Q8_OUT(3)
#endif
}
