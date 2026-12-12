#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// Single-token attention: mul_mat(k, q) -> soft_max(scale, mask) -> mul_mat(v, p) in one work-group per query head.
// The scores of one head stay in local memory, so n_kv is limited to ATTN_DECODE_MAX_KV.
#define ATTN_DECODE_MAX_KV 4096
#define ATTN_DECODE_MAX_D  256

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

kernel void kernel_attn_decode(
        global const char * k,
        ulong offset_k,
        ulong nb_k1,
        ulong nb_k2,
        global const char * q,
        ulong offset_q,
        ulong nb_q2,
        global const char * mask,
        ulong offset_mask,
        int   mask_f16,
        global const char * v,
        ulong offset_v,
        ulong nb_v1,
        ulong nb_v2,
        global char * dst,
        ulong offset_dst,
        ulong nb_dst2,
        int   D,
        int   n_kv,
        int   r2,
        float scale
) {
    local float q_loc[ATTN_DECODE_MAX_D];
    local float p_loc[ATTN_DECODE_MAX_KV];
    local float part[64];

    const int h    = get_group_id(0);
    const int h_kv = h / r2;
    const int tid  = get_local_id(0);
    const int nth  = get_local_size(0);

    global const float * qh = (global const float *)(q + offset_q + h*nb_q2);
    for (int i = tid; i < D; i += nth) {
        q_loc[i] = qh[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    global const char * kh = k + offset_k + h_kv*nb_k2;
    global const char * mp = mask ? mask + offset_mask : 0;

    float lmax = -FLT_MAX;
    for (int j = tid; j < n_kv; j += nth) {
        global const half * kr = (global const half *)(kh + j*nb_k1);
        float s = 0.0f;
        for (int i = 0; i < D; i += 8) {
            const float8 kv = vload_half8(0, kr + i);
            const float8 qv = vload8(0, q_loc + i);
            s += dot(kv.lo, qv.lo) + dot(kv.hi, qv.hi);
        }
        s *= scale;
        if (mp) {
            s += mask_f16 ? vload_half(j, (global const half *)mp) : ((global const float *)mp)[j];
        }
        p_loc[j] = s;
        lmax = fmax(lmax, s);
    }
    const float max = wg_max(lmax, part);

    float lsum = 0.0f;
    for (int j = tid; j < n_kv; j += nth) {
        const float p = exp(p_loc[j] - max);
        p_loc[j] = p;
        lsum += p;
    }
    const float sum = wg_sum_ordered(lsum, part);

    // v is stored transposed: one row of n_kv values per output dimension
    global const char * vh = v + offset_v + h_kv*nb_v2;
    global float * out = (global float *)(dst + offset_dst + h*nb_dst2);
    const float inv_sum = 1.0f/sum;
    for (int i = tid; i < D; i += nth) {
        global const half * vr = (global const half *)(vh + i*nb_v1);
        float acc = 0.0f;
        int j = 0;
        for (; j + 8 <= n_kv; j += 8) {
            acc += dot(vload_half4(0, vr + j), vload4(0, p_loc + j)) + dot(vload_half4(0, vr + j + 4), vload4(0, p_loc + j + 4));
        }
        for (; j < n_kv; j++) {
            acc += vload_half(j, vr) * p_loc[j];
        }
        out[i] = acc*inv_sum;
    }
}
