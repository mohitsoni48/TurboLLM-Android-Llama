kernel void kernel_ssm_conv_f32_f32(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
){
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc  = ne10;

    global float * s = (global float *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float * c = (global float *) (src1 + ir*nb11);
    global float * d = (global float *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    d[0] = sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
    global char * src0,
    ulong         offset0,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    ulong         nb00,
    ulong         nb01,
    ulong         nb02,
    int           ne10,
    ulong         nb11,
    ulong         nb0,
    ulong         nb1,
    ulong         nb2
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int ir = get_global_id(0);
    int i2 = get_global_id(1);
    int i3 = get_global_id(2);

    int nc = ne10;

    global float4 * s = (global float4 *) (src0 + ir*nb01 + i2*nb00 + i3*nb02);
    global float4 * c = (global float4 *) (src1 + ir*nb11);
    global float  * d = (global float  *) (dst  + ir*nb0  + i2*nb1  + i3*nb2);

    float sumf = 0.0f;

    for (int i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    d[0] = sumf;
}

// 4-wide kernel, contiguous time axis (nb00 == 4), several tokens: a work-group takes 16 channels x 64 tokens; the
// 16 x 67 source block goes through local memory (read along time), the outputs are written along the channels. The
// same dot() of the same 4 values as kernel_ssm_conv_f32_f32_4. Work-group 16 x 16; grid {channels rounded up to 16,
// 16 per 64 tokens, sequences}.
kernel void kernel_ssm_conv_f32_f32_4_tile(
    global char * src0, ulong offset0,
    global char * src1, ulong offset1,
    global char * dst,  ulong offsetd,
    ulong nb01, ulong nb02,
    ulong nb11,
    ulong nb0, ulong nb1, ulong nb2,
    int n_t, int n_c
) {
    local float tile[16][64 + 3];
    src0 += offset0; src1 += offset1; dst += offsetd;
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int c0 = get_group_id(0)*16, t0 = get_group_id(1)*64, i3 = get_group_id(2);
    const int nt = min(64, n_t - t0);
    for (int e = ly*16 + lx; e < 16*(64 + 3); e += 256) {
        const int ch = e / (64 + 3), tt = e - ch*(64 + 3);
        if (c0 + ch < n_c && tt < nt + 3) {
            tile[ch][tt] = ((global const float *)(src0 + (c0 + ch)*nb01 + i3*nb02))[t0 + tt];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int ir = c0 + lx;
    if (ir >= n_c) {
        return;
    }
    const float4 c = *(global const float4 *)(src1 + ir*nb11);
    for (int tt = ly; tt < nt; tt += 16) {
        const float4 s = (float4)(tile[lx][tt], tile[lx][tt + 1], tile[lx][tt + 2], tile[lx][tt + 3]);
        *(global float *)(dst + ir*nb0 + (t0 + tt)*nb1 + i3*nb2) = 0.0f + dot(s, c);
    }
}

// One token of the short conv (d_conv 4), fused: CONCAT(state, x^T, dim 0) + the CPY of its last 3 columns to the cache
// + SSM_CONV (+ SILU). A work-item takes 4 channels of one sequence. Each work-item reads the state and x of its own
// channels before it writes them, so the cache rows may be the state input itself and the output may be x itself (the
// host allows only these exact overlaps). conv = 0.0f + dot(state ++ x, w), as kernel_ssm_conv_f32_f32_4; the SILU as
// kernel_silu_4. flags: 1 = write the cache rows, 2 = write the conv output, 4 = write the SILU of it.
kernel void kernel_ssm_conv_cat_dec(
    global const char * st,   ulong off_st,  ulong nbs1, ulong nbs2,
    global const char * xs,   ulong off_x,   ulong nbx1, ulong nbx2,
    global const char * ws,   ulong off_w,   ulong nbw1,
    global       char * cs,   ulong off_c,   ulong nbc1,
    global       char * ds,   ulong off_d,   ulong nbd2,
    global       char * us,   ulong off_u,   ulong nbu2,
    int n_c4, int flags
) {
    const int q = get_global_id(0);
    const int s = get_global_id(1);
    if (q >= n_c4) {
        return;
    }
    st += off_st + s*nbs2; xs += off_x + s*nbx2; ws += off_w; cs += off_c + s*nbc1; ds += off_d + s*nbd2; us += off_u + s*nbu2;

    float a0[4], a1[4], a2[4], xv[4];
    for (int j = 0; j < 4; ++j) {
        const int ch = 4*q + j;
        global const float * sp = (global const float *)(st + ch*nbs1);
        a0[j] = sp[0]; a1[j] = sp[1]; a2[j] = sp[2];
        xv[j] = *(global const float *)(xs + ch*nbx1);
    }
    float4 r;
    float  rr[4];
    for (int j = 0; j < 4; ++j) {
        const int ch = 4*q + j;
        const float4 w = *(global const float4 *)(ws + ch*nbw1);
        float sumf = 0.0f;
        sumf += dot((float4)(a0[j], a1[j], a2[j], xv[j]), w);
        rr[j] = sumf;
    }
    r = (float4)(rr[0], rr[1], rr[2], rr[3]);
    if (flags & 1) {
        global float * cp = (global float *) cs;
        for (int j = 0; j < 4; ++j) {
            const int ch = 4*q + j;
            cp[3*ch + 0] = a1[j]; cp[3*ch + 1] = a2[j]; cp[3*ch + 2] = xv[j];
        }
    }
    if (flags & 2) {
        ((global float4 *) ds)[q] = r;
    }
    if (flags & 4) {
        ((global float4 *) us)[q] = r / (1.0f + exp(-r));
    }
}
