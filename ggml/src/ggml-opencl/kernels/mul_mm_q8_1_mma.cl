#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_matrix_multiply : enable

// Weights x q8_1 activations GEMM, built with one of -DMMA_Q4_0, -DMMA_Q4_1, -DMMA_Q8_0, -DMMA_Q4_K, -DMMA_Q6_K.
// The loop runs over blocks of 32 weights, for q4_K and q6_K these are the sub-blocks of a super-block.
// int arm_matrix_multiply(char4 a, char4 b, int c) is a 4x4x16 int8 matrix multiply over a 16-wide subgroup.
// Lane l holds A[l/4][4*(l%4) .. 4*(l%4)+3] in a and B[4*(l/4) .. 4*(l/4)+3][l%4] in b, and returns c + sum over k of A[l/4][k] * B[k][l%4].
// Each subgroup computes (4*RT) weight rows x (4*CT) activation columns.
#define RT 8
#define CT 4

kernel void kernel_mul_mm_q8_1_mma(
        global const uint * src0_q,
        global const uint * src0_qh,
        global const half * src0_d,
        global const half * src0_m,
        global const char * src0_s,
        global const uint * src1_qa,
        global const half * src1_da,
        global const half * src1_sa,
        global float      * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11
) {
    dst = (global float *)((global char *)dst + offsetd);

    const int nb = ne00 / 32;
    const int l  = get_sub_group_local_id();
    const int lr = l / 4;
    const int lc = l % 4;
    const int r0 = get_group_id(0) * 4 * RT;
    const int c0 = get_global_id(1) * 4 * CT;

    int row[RT];
    int col[CT];
    for (int i = 0; i < RT; i++) {
        row[i] = min(r0 + 4*i + lr, ne01 - 1) * nb;
    }
    for (int j = 0; j < CT; j++) {
        col[j] = min(c0 + 4*j + lc, ne11 - 1) * nb;
    }

    float acc[RT][CT];
    for (int i = 0; i < RT; i++) {
        for (int j = 0; j < CT; j++) {
            acc[i][j] = 0.0f;
        }
    }

    for (int ib = 0; ib < nb; ib++) {
        char4 alo[RT];
        char4 ahi[RT];
        float dw[RT];
#ifdef MMA_Q6_K
        float dw_hi[RT];
#endif
#if defined(MMA_Q4_1) || defined(MMA_Q4_K)
        float mw[RT];
#endif
        for (int i = 0; i < RT; i++) {
#if defined(MMA_Q8_0)
            alo[i] = as_char4(src0_q[(row[i] + ib)*8 + lc]);
            ahi[i] = as_char4(src0_q[(row[i] + ib)*8 + 4 + lc]);
#elif defined(MMA_Q4_K)
            // sub-blocks 2p and 2p+1 share 32 bytes, low and high nibbles
            const int ibs = (row[i] + ib) / 8;
            const int sb  = ib % 8;
            const int sh  = (sb & 1) * 4;
            const uint qlo = src0_q[ibs*32 + (sb/2)*8 + lc];
            const uint qhi = src0_q[ibs*32 + (sb/2)*8 + 4 + lc];
            alo[i] = as_char4((qlo >> sh) & 0x0F0F0F0Fu);
            ahi[i] = as_char4((qhi >> sh) & 0x0F0F0F0Fu);
#elif defined(MMA_Q6_K)
            // see dequantize_row_q6_K: sub-block sb uses quarter sb%4 of half sb/4
            const int ibs = (row[i] + ib) / 8;
            const int sb  = ib % 8;
            const int h   = sb / 4;
            const int qt  = sb % 4;
            const int shl = (qt / 2) * 4;
            const int shh = qt * 2;
            const uint l0 = src0_q[ibs*32 + h*16 + (qt & 1)*8 + lc];
            const uint l1 = src0_q[ibs*32 + h*16 + (qt & 1)*8 + 4 + lc];
            const uint h0 = src0_qh[ibs*16 + h*8 + lc];
            const uint h1 = src0_qh[ibs*16 + h*8 + 4 + lc];
            alo[i] = as_char4(((l0 >> shl) & 0x0F0F0F0Fu) | (((h0 >> shh) & 0x03030303u) << 4)) - (char4)32;
            ahi[i] = as_char4(((l1 >> shl) & 0x0F0F0F0Fu) | (((h1 >> shh) & 0x03030303u) << 4)) - (char4)32;
#else
            const uint q = src0_q[(row[i] + ib)*4 + lc];
            alo[i] = as_char4(q & 0x0F0F0F0Fu);
            ahi[i] = as_char4((q >> 4) & 0x0F0F0F0Fu);
#endif
#ifdef MMA_Q4_0
            alo[i] -= (char4)8;
            ahi[i] -= (char4)8;
#endif
#if defined(MMA_Q4_K)
            // src0_s holds the sub-block scales from kernel_mma_q4_K_scales
            const float2 dm = vload_half2(row[i] + ib, (global const half *)src0_s);
            dw[i] = dm.x;
            mw[i] = dm.y;
#elif defined(MMA_Q6_K)
            // src0_s holds the sub-block scales from kernel_mma_q6_K_scales
            const float2 dd = vload_half2(row[i] + ib, (global const half *)src0_s);
            dw[i]    = dd.x;
            dw_hi[i] = dd.y;
#else
            dw[i] = vload_half(row[i] + ib, src0_d);
#endif
#ifdef MMA_Q4_1
            mw[i] = vload_half(row[i] + ib, src0_m);
#endif
        }

        char4 blo[CT];
        char4 bhi[CT];
        float da[CT];
#if defined(MMA_Q4_1) || defined(MMA_Q4_K)
        float sa[CT];
#endif
        for (int j = 0; j < CT; j++) {
            blo[j] = as_char4(src1_qa[(col[j] + ib)*8 + lr]);
            bhi[j] = as_char4(src1_qa[(col[j] + ib)*8 + 4 + lr]);
            da[j]  = vload_half(col[j] + ib, src1_da);
#if defined(MMA_Q4_1) || defined(MMA_Q4_K)
            sa[j]  = vload_half(col[j] + ib, src1_sa);
#endif
        }

        for (int i = 0; i < RT; i++) {
            for (int j = 0; j < CT; j++) {
#ifdef MMA_Q6_K
                // the two halves of a q6_K sub-block have their own scales
                const int s_lo = arm_matrix_multiply(alo[i], blo[j], 0);
                const int s_hi = arm_matrix_multiply(ahi[i], bhi[j], 0);
                acc[i][j] += da[j] * (dw[i] * (float)s_lo + dw_hi[i] * (float)s_hi);
#else
                int s = arm_matrix_multiply(alo[i], blo[j], 0);
                s = arm_matrix_multiply(ahi[i], bhi[j], s);
                acc[i][j] += dw[i] * da[j] * (float)s;
#endif
#if defined(MMA_Q4_1) || defined(MMA_Q4_K)
                acc[i][j] += mw[i] * sa[j];
#endif
            }
        }
    }

    for (int i = 0; i < RT; i++) {
        for (int j = 0; j < CT; j++) {
            const int r = r0 + 4*i + lr;
            const int c = c0 + 4*j + lc;
            if (r < ne01 && c < ne11) {
                dst[c*ne01 + r] = acc[i][j];
            }
        }
    }
}

#ifdef MMA_Q4_K
// For each q4_K sub-block, store (d * scale, -dmin * min) as f16 so the GEMM does not decode the 6-bit scales.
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

#ifdef MMA_Q6_K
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
        // same scale order as the h, qt mapping in kernel_mul_mm_q8_1_mma
        const int is = (sb / 4)*8 + (sb % 4)*2;
        vstore_half2((float2)(d * src_s[ib*16 + is], d * src_s[ib*16 + is + 1]), ib*8 + sb, dst);
    }
}
#endif
