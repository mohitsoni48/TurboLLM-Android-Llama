#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

// the angle functions of rope.cl
float rope_yarn_ramp(float low, float high, int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

float2 rope_yarn(
    float theta_extrap, float freq_scale, float2 corr_dims, int i0, float ext_factor, float mscale
) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.s0, corr_dims.s1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    return (float2)(cos(theta) * mscale, sin(theta) * mscale);
}

float rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2 * M_PI_F)) / (2 * log(base));
}

float2 rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow
) {
    return (float2)(
        max(0.0f,         floor(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base))),
        min(n_dims - 1.0f, ceil(rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)))
    );
}

//------------------------------------------------------------------------------
// rms_norm, mul by the weight and rope of a [ne00, heads, tokens] tensor, in one pass
//------------------------------------------------------------------------------
// A work-group holds get_local_size(0)/nth rows (heads) of one token, a row takes nth lanes (a multiple of the subgroup
// size sgs), lane i holds float4 i of its row and the sum of squares is added as in kernel_rms_norm_mul.
// The cos and sin of the token are computed once per work-group, by the lanes of its first row.
// All ne00 values are rotated (n_dims == ne00, no offset): neox pairs (i, i + ne00/2), else pairs (2i, 2i + 1).
// With dst_f16 the result goes as f16 to row src3[token] of dst (SET_ROWS into the K cache), else as f32 to dst.
// src0 is read before the barriers and dst written after them, so dst may be src0.
// g0 is the work-group's place along the rows, i02 the token and i03 the last dimension; all work-items of the work-group
// call this function.
inline void qk_norm_rope_rows(
        global char * src0,
        global char * src1,
        global int * src2,
        global char * src3,
        global char * dst,
        int ne00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        float eps,
        int nth,
        int sgs,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        int neox,
        int dst_f16,
        local float * sum,
        local float * tab,
        int g0,
        int i02,
        int i03
) {
    const int row  = get_local_id(0) / nth;
    const int lid  = get_local_id(0) - row*nth;
    const int rows = get_local_size(0) / nth;

    const int n4   = ne00/4;
    const int nh   = n4/2;
    const int np   = ne00/2;

    local float * rsum = sum + row*sgs;

    if (lid < sgs) {
        rsum[lid] = 0.0f;
    }

    const int i01 = g0*rows + row;

    global float4 * x = (global float4 *) (src0 + i03*nb03 + i02*nb02 + i01*nb01);
    global float4 * f = (global float4 *) src1;

    if (row == 0 && lid < n4) {
        const float2 corr_dims  = rope_yarn_corr_dims(ne00, n_ctx_orig, freq_base, beta_fast, beta_slow);
        const float  theta_base = (float) src2[i02];
        const float  inv_ndims  = -1.f/ne00;

        for (int p = 2*lid; p < 2*lid + 2; p++) {
            const int   iw    = 2*p;
            const float theta = theta_base * pow(freq_base, inv_ndims*iw);

            const float2 cos_sin_theta = rope_yarn(theta, freq_scale, corr_dims, iw, ext_factor, attn_factor);

            tab[p]      = cos_sin_theta.s0;
            tab[np + p] = cos_sin_theta.s1;
        }
    }

    // the float4 of this lane and, for neox, the one that holds the other value of each of its pairs
    const int ip = lid < nh ? lid + nh : lid - nh;

    float4 xv = 0.0f;
    float4 xp = 0.0f;

    float sumf = 0;

    for (int i00 = lid; i00 < n4; i00 += nth) {
        xv = x[i00];
        sumf += dot(xv, xv);
        if (neox) {
            xp = x[ip];
        }
    }
    sumf = sub_group_reduce_add(sumf);

    barrier(CLK_LOCAL_MEM_FENCE);

    if (get_sub_group_local_id() == 0) {
        rsum[lid/sgs] = sumf;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    sumf = rsum[get_sub_group_local_id()];
    sumf = sub_group_reduce_add(sumf);

    if (lid >= n4) {
        return;
    }

    const float mean  = sumf / ne00;
    const float scale = 1.0f/sqrt(mean + eps);

    const float4 y = (xv * scale) * f[lid];

    float4 r;
    if (neox) {
        const float4 yp = (xp * scale) * f[ip];
        const float4 c  = vload4(lid < nh ? lid : lid - nh, tab);
        const float4 s  = vload4(lid < nh ? lid : lid - nh, tab + np);

        // x0 is the value in the low half of the row, x1 the one in the high half
        r = lid < nh ? y*c - yp*s : yp*s + y*c;
    } else {
        const float2 c = vload2(lid, tab);
        const float2 s = vload2(lid, tab + np);

        r = (float4)(y.s0*c.s0 - y.s1*s.s0, y.s0*s.s0 + y.s1*c.s0,
                     y.s2*c.s1 - y.s3*s.s1, y.s2*s.s1 + y.s3*c.s1);
    }

    if (dst_f16) {
        const long i1 = ((global long *)(src3 + i02*sizeof(long)))[0];
        vstore_half4(r, lid, (global half *)(dst + i1*nb2 + i01*nb1));
    } else {
        global float4 * out = (global float4 *) (dst + i03*nb3 + i02*nb2 + i01*nb1);
        out[lid] = r;
    }
}

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_32
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_qk_norm_rope_f32(
        global char * src0,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global int * src2,
        ulong offset2,
        global char * src3,
        ulong offset3,
        global char * dst,
        ulong offsetd,
        int ne00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        float eps,
        int nth,
        int sgs,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        int neox,
        int dst_f16,
        local float * sum, // sgs values per row
        local float * tab  // ne00 values: the cos of each pair, then the sin of each pair
) {
    qk_norm_rope_rows(src0 + offset0, src1 + offset1, (global int *)((global char *)src2 + offset2), src3 + offset3, dst + offsetd,
                      ne00, nb01, nb02, nb03, nb1, nb2, nb3, eps, nth, sgs, n_ctx_orig, freq_base, freq_scale, ext_factor,
                      attn_factor, beta_fast, beta_slow, neox, dst_f16, sum, tab, get_group_id(0), get_group_id(1), get_group_id(2));
}

//------------------------------------------------------------------------------
// the Q, K and V of one token in one launch
//------------------------------------------------------------------------------
// Work-groups [0, gq) take the rows of Q (f32 to dst_q), [gq, gq + gk) those of K (f16 to row idx_k[0] of the K cache),
// both as in kernel_qk_norm_rope_f32, and the others convert the V row to f16 in row idx_v[0] of the V cache, a float4 per
// work-item, as kernel_set_rows_f16_i64 converts it.
#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_32
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_qkv_norm_rope_f32(
        global char * src_q,
        ulong off_q,
        global char * w_q,
        ulong off_wq,
        global char * dst_q,
        ulong off_dq,
        ulong nb01_q,
        ulong nb1_q,
        global char * src_k,
        ulong off_k,
        global char * w_k,
        ulong off_wk,
        global char * idx_k,
        ulong off_ik,
        global char * dst_k,
        ulong off_dk,
        ulong nb01_k,
        ulong nb2_k,
        global char * src_v,
        ulong off_v,
        global char * idx_v,
        ulong off_iv,
        global char * dst_v,
        ulong off_dv,
        int n4_v,
        ulong nb1_v,
        global int * pos,
        ulong off_p,
        int gq,
        int gk,
        int ne00,
        float eps,
        int nth,
        int sgs,
        int n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        int neox,
        local float * sum,
        local float * tab
) {
    const int g = get_group_id(0);
    pos = (global int *)((global char *)pos + off_p);
    if (g < gq) {
        qk_norm_rope_rows(src_q + off_q, w_q + off_wq, pos, src_q, dst_q + off_dq, ne00, nb01_q, 0, 0, nb1_q, 0, 0, eps, nth, sgs,
                          n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow, neox, 0, sum, tab,
                          g, 0, 0);
    } else if (g < gq + gk) {
        qk_norm_rope_rows(src_k + off_k, w_k + off_wk, pos, idx_k + off_ik, dst_k + off_dk, ne00, nb01_k, 0, 0,
                          ne00*sizeof(half), nb2_k, 0, eps, nth, sgs, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor,
                          beta_fast, beta_slow, neox, 1, sum, tab, g - gq, 0, 0);
    } else {
        const int j = (g - gq - gk)*get_local_size(0) + get_local_id(0);
        if (j < n4_v) {
            const long i1 = ((global long *)(idx_v + off_iv))[0];
            vstore_half4(vload4(j, (global float *)(src_v + off_v)), j, (global half *)(dst_v + off_dv + i1*nb1_v));
        }
    }
}
