#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_arm_matrix_multiply : enable

// f16 x f32 GEMM with the fp16 form of arm_matrix_multiply, src1 is rounded to f16 and the sums are f32.
// arm_matrix_multiply_af{x}_bf{y}(half2 a, half2 b, float c) over a 16-wide subgroup, lane l = 4*r + q:
// - A is 8 rows x 4 k: lane l holds row r + 4*(q/2), k = 2*(q%2) and 2*(q%2)+1; af{x} reads rows 4*x .. 4*x+3.
// - B is 4 k x 8 cols: lane l holds k = l/4, cols 2*q and 2*q+1; bf{y} reads cols 4*y .. 4*y+3.
// - lane l returns c + sum over k of A[4*x + r][k] * B[k][4*y + q].
// k is consumed in chunks of 16, mapped to the 4 k slots so that every lane does contiguous loads.
// Each subgroup computes (8*RT) rows of src0 x (8*CT) rows of src1.
#define RT 4
#define CT 2

// With MMA_SRC1_F16 src1 already holds f16 values (kernel_soft_max_4_wg_f16), with strides in f16 elements.
#ifdef MMA_SRC1_F16
#define MMA_KERNEL     kernel_mul_mm_f16_f16_mma
#define MMA_SRC1_T     half
#define MMA_LOAD_B(p)  vload4(0, p)
#else
#define MMA_KERNEL     kernel_mul_mm_f16_f32_mma
#define MMA_SRC1_T     float
// src1 keeps f16 precision, values beyond the f16 range are clamped to +-65504
#define MMA_LOAD_B(p)  convert_half4(clamp(vload4(0, p), -65504.0f, 65504.0f))
#endif

kernel void MMA_KERNEL(
    global half  * src0,
    ulong offset0,
    global MMA_SRC1_T * src1,
    ulong offset1,
    global float * dst,
    ulong offsetd,

    int ne00,
    int ne01,
    int ne02,
    int ne11,
    int ne12,

    int stride_a,
    int stride_b,
    int stride_d,

    int batch_stride_a,
    int batch_stride_b,
    int batch_stride_d,

    int r2,
    int r3
) {
    const int batch_idx = get_global_id(2);

    const int i13 = batch_idx / ne12;
    const int i12 = batch_idx % ne12;
    const int i03 = i13 / r3;
    const int i02 = i12 / r2;

    src0 = (global half  *)((global char *)src0 + offset0) + (i03 * ne02 + i02) * batch_stride_a;
    src1 = (global MMA_SRC1_T *)((global char *)src1 + offset1) + batch_idx * batch_stride_b;
    dst  = (global float *)((global char *)dst  + offsetd) + batch_idx * batch_stride_d;

    const int l  = get_sub_group_local_id();
    const int r0 = get_group_id(0) * 8 * RT;
    const int c0 = get_global_id(1) * 8 * CT;

    // k slot s of chunk k0 is k0 + 4*s + t for sub-step t, so A lanes load 8 halves and B lanes 4 floats
    const int a_row = l / 4 + 4 * ((l % 4) / 2);
    const int a_k   = 8 * (l % 2);
    const int b_col = 2 * (l % 4);
    const int b_k   = 4 * (l / 4);

    int ra[RT];
    int cb[CT][2];
    for (int i = 0; i < RT; i++) {
        ra[i] = min(r0 + 8*i + a_row, ne01 - 1) * stride_a + a_k;
    }
    for (int j = 0; j < CT; j++) {
        cb[j][0] = min(c0 + 8*j + b_col,     ne11 - 1) * stride_b + b_k;
        cb[j][1] = min(c0 + 8*j + b_col + 1, ne11 - 1) * stride_b + b_k;
    }

    float acc[RT][CT][4];
    for (int i = 0; i < RT; i++) {
        for (int j = 0; j < CT; j++) {
            for (int q = 0; q < 4; q++) {
                acc[i][j][q] = 0.0f;
            }
        }
    }

    for (int k0 = 0; k0 < ne00; k0 += 16) {
        half a[RT][8];
        half b0[CT][4];
        half b1[CT][4];
        for (int i = 0; i < RT; i++) {
            vstore8(vload8(0, src0 + ra[i] + k0), 0, a[i]);
        }
        for (int j = 0; j < CT; j++) {
            vstore4(MMA_LOAD_B(src1 + cb[j][0] + k0), 0, b0[j]);
            vstore4(MMA_LOAD_B(src1 + cb[j][1] + k0), 0, b1[j]);
        }

        #pragma unroll
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < RT; i++) {
                const half2 av = (half2)(a[i][t], a[i][4 + t]);
                for (int j = 0; j < CT; j++) {
                    const half2 bv = (half2)(b0[j][t], b1[j][t]);
                    acc[i][j][0] = arm_matrix_multiply_af0_bf0(av, bv, acc[i][j][0]);
                    acc[i][j][1] = arm_matrix_multiply_af0_bf1(av, bv, acc[i][j][1]);
                    acc[i][j][2] = arm_matrix_multiply_af1_bf0(av, bv, acc[i][j][2]);
                    acc[i][j][3] = arm_matrix_multiply_af1_bf1(av, bv, acc[i][j][3]);
                }
            }
        }
    }

    for (int i = 0; i < RT; i++) {
        for (int j = 0; j < CT; j++) {
            for (int q = 0; q < 4; q++) {
                const int r = r0 + 8*i + l/4 + 4*(q/2);
                const int c = c0 + 8*j + l%4 + 4*(q%2);
                if (r < ne01 && c < ne11) {
                    dst[c*stride_d + r] = acc[i][j][q];
                }
            }
        }
    }
}
