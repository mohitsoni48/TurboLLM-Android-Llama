#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// Row soft_max with the row held in registers by a whole work-group, so src0 is read once and dst written once.
// The work-group has at most SOFT_MAX_WG_N4 float4 values per work-item; the host checks ne00/4 against it.
#define SOFT_MAX_WG_N4 8

// work_group_reduce_add is not order-stable on every driver, so sum per subgroup and then in subgroup order
inline float wg_sum_ordered(float x, local float * part) {
    x = sub_group_reduce_add(x);
    if (get_sub_group_local_id() == 0) {
        part[get_sub_group_id()] = x;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0.0f;
    for (uint i = 0; i < get_num_sub_groups(); i++) {
        s += part[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return s;
}

// the max of a work-group by subgroups (work_group_reduce_max is much slower on Mali); exact in any order
inline float wg_max(float x, local float * part) {
    x = sub_group_reduce_max(x);
    if (get_sub_group_local_id() == 0) {
        part[get_sub_group_id()] = x;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float m = part[0];
    for (uint i = 1; i < get_num_sub_groups(); i++) {
        m = fmax(m, part[i]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return m;
}

// With SOFT_MAX_OUT_F16 the row is stored as f16 at the start of the f32 row of dst, for kernel_mul_mm_f16_f16_mma:
// the values are rounded the way kernel_mul_mm_f16_f32_mma rounds the f32 values it reads.
#ifdef SOFT_MAX_OUT_F16
#define SOFT_MAX_4_WG kernel_soft_max_4_wg_f16
#else
#define SOFT_MAX_4_WG kernel_soft_max_4_wg
#endif

kernel void SOFT_MAX_4_WG(
        global char * src0,
        ulong offset0,
        global char * src1,
        ulong offset1,
        global char * src2,
        ulong offset2,
        global char * dst,
        ulong offsetd,
        int ne00,
        ulong nb01,
        ulong nb02,
        ulong nb03,
        int ne12,
        int ne13,
        ulong nb11,
        ulong nb12,
        ulong nb13,
        ulong nb1,
        ulong nb2,
        ulong nb3,
        float scale,
        float max_bias,
        float m0,
        float m1,
        int n_head_log2,
        int mask_f16
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    src2 = src2 + offset2;
    dst  = dst  + offsetd;

    const int i03 = get_group_id(2);
    const int i02 = get_group_id(1);
    const int i01 = get_group_id(0);

    const int i13 = i03%ne13;
    const int i12 = i02%ne12;
    const int i11 = i01;

    global float4 * psrc4 = (global float4 *)(src0 + i01*nb01 + i02*nb02 + i03*nb03);
    global char   * pmask = src1 != src0 ? src1 + i11*nb11 + i12*nb12 + i13*nb13 : 0;
    global float  * psrc2 = src2 != src0 ? (global float *)(src2) : 0;
    global float4 * pdst4 = (global float4 *)(dst  + i01*nb1 + i02*nb2 + i03*nb3);

    float slope = 1.0f;

    // ALiBi
    if (max_bias > 0.0f) {
        const int h = i02;

        const float base = h < n_head_log2 ? m0 : m1;
        const int   exp  = h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1;

        slope = pow(base, exp);
    }

    const int n4  = ne00/4;
    const int tid = get_local_id(0);
    const int nth = get_local_size(0);

    local float part[64];

    float4 v[SOFT_MAX_WG_N4];
    float lmax = psrc2 ? psrc2[i02] : -FLT_MAX;
    for (int k = 0; k < SOFT_MAX_WG_N4; k++) {
        const int i00 = tid + k*nth;
        if (i00 < n4) {
            float4 m = 0.0f;
            if (pmask) {
                m = mask_f16 ? vload_half4(i00, (global half *)pmask) : vload4(i00, (global float *)pmask);
            }
            v[k] = psrc4[i00]*scale + slope*m;
            lmax = fmax(lmax, fmax(fmax(v[k].s0, v[k].s1), fmax(v[k].s2, v[k].s3)));
        }
    }
    const float max = wg_max(lmax, part);

    float lsum = 0.0f;
    for (int k = 0; k < SOFT_MAX_WG_N4; k++) {
        const int i00 = tid + k*nth;
        if (i00 < n4) {
            v[k] = exp(v[k] - max);
            lsum += v[k].s0 + v[k].s1 + v[k].s2 + v[k].s3;
        }
    }
    float sum = wg_sum_ordered(lsum, part);

    if (psrc2) {
        sum += exp(psrc2[i02] - max);
    }

    const float inv_sum = 1.0f/sum;
    for (int k = 0; k < SOFT_MAX_WG_N4; k++) {
        const int i00 = tid + k*nth;
        if (i00 < n4) {
#ifdef SOFT_MAX_OUT_F16
            vstore4(convert_half4(clamp(v[k]*inv_sum, -65504.0f, 65504.0f)), i00, (global half *)pdst4);
#else
            pdst4[i00] = v[k]*inv_sum;
#endif
        }
    }
}
