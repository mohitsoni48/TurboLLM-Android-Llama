#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// v = { mp, L, d }
inline uint fastdiv(uint n, uint4 v) {
    uint msbs;
    msbs = mul_hi(n, v.s0);
    return (msbs + n) >> v.s1;
}
inline uint fastmod(uint n, uint4 v) {
    uint q = fastdiv(n, v);
    return n - q * v.s2;
}

kernel void kernel_set_rows_f32_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    //int i12 = i03%ne12;
    //int i11 = i02%ne11;
    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global float * dst_row = (global float *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ind = get_local_id(0); ind < nblk0; ind += get_local_size(0)) {
        dst_row[ind] = (float)src_row[ind];
    }
}

kernel void kernel_set_rows_f16_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    //int i12 = i03%ne12;
    //int i11 = i02%ne11;
    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global half  * dst_row = (global half  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ind = get_local_id(0); ind < nblk0; ind += get_local_size(0)) {
        dst_row[ind] = src_row[ind];
    }
}

kernel void kernel_set_rows_f32_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    //int i12 = i03%ne12;
    //int i11 = i02%ne11;
    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global float * dst_row = (global float *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ind = get_local_id(0); ind < nblk0; ind += get_local_size(0)) {
        dst_row[ind] = (float)src_row[ind];
    }
}

// f32 -> q8_0 quantize set_rows. Block = half d + char qs[32].
#define QK8_0 32

inline void quantize_q8_0_block(global float * x, global char * qs, global half * d_out) {
    float amax = 0.0f;
    for (int j = 0; j < QK8_0; j++) {
        amax = fmax(amax, fabs(x[j]));
    }

    float d  = amax / 127.0f;
    float id = (d != 0.0f) ? 127.0f / amax : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK8_0; j++) {
        qs[j] = (char)((int)round(x[j] * id));
    }
}

kernel void kernel_set_rows_q8_0_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global char  * dst_row = (global char  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x = src_row + blk * QK8_0;
        global char  * y = dst_row + blk * (2 + QK8_0);

        quantize_q8_0_block(x, y + 2, (global half *)y);
    }
}

kernel void kernel_set_rows_q8_0_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global char  * dst_row = (global char  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x = src_row + blk * QK8_0;
        global char  * y = dst_row + blk * (2 + QK8_0);

        quantize_q8_0_block(x, y + 2, (global half *)y);
    }
}

// SoA q8_0 variants. dst_q: int8[QK8_0] per block; dst_d: fp16 scale per block.
// Layout matches kernel_convert_block_q8_0; block index follows dst element order.
kernel void kernel_set_rows_q8_0_soa_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst_q,
        ulong         offset_q,
        global char * dst_d,
        ulong         offset_d,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        int           ne1_dst,
        int           ne2_dst,
        int           ne3_dst
) {
    src0  = src0  + offset0;
    src1  = src1  + offset1;
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    long row_blk_base = ((long)i03 * ne2_dst * ne1_dst + (long)i02 * ne1_dst + i1) * nblk0;

    global half  * d_row = (global half  *)(dst_d) + row_blk_base;
    global char  * q_row = (global char  *)(dst_q) + row_blk_base * QK8_0;
    global float * src_row = (global float *)(src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x = src_row + blk * QK8_0;
        global char  * q = q_row + blk * QK8_0;

        quantize_q8_0_block(x, q, d_row + blk);
    }
}

kernel void kernel_set_rows_q8_0_soa_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst_q,
        ulong         offset_q,
        global char * dst_d,
        ulong         offset_d,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        int           ne1_dst,
        int           ne2_dst,
        int           ne3_dst
) {
    src0  = src0  + offset0;
    src1  = src1  + offset1;
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    long row_blk_base = ((long)i03 * ne2_dst * ne1_dst + (long)i02 * ne1_dst + i1) * nblk0;

    global half  * d_row = (global half  *)(dst_d) + row_blk_base;
    global char  * q_row = (global char  *)(dst_q) + row_blk_base * QK8_0;
    global float * src_row = (global float *)(src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x = src_row + blk * QK8_0;
        global char  * q = q_row + blk * QK8_0;

        quantize_q8_0_block(x, q, d_row + blk);
    }
}

kernel void kernel_set_rows_f16_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    //int i12 = i03%ne12;
    //int i11 = i02%ne11;
    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global half  * dst_row = (global half  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int ind = get_local_id(0); ind < nblk0; ind += get_local_size(0)) {
        dst_row[ind] = src_row[ind];
    }
}

// f32 -> q4_0 quantize set_rows. Block = half d + uchar qs[16] (shuffled
// nibbles: qs[j] low/high = elem j / j+16).
// Dequant: val[i] = d * (nibble_i - 8)
// nblk0 = number of q4_0 blocks per row = ne00 / 32.
#define QK4_0 32
#define Q4_0_BLOCK_SIZE 18

inline void quantize_q4_0_block(global float * x, global uchar * qs, global half * d_out) {
    // Find the signed value with the largest absolute magnitude (matches ggml ref).
    float max  = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < QK4_0; j++) {
        float v = x[j];
        float a = fabs(v);
        if (a > amax) {
            amax = a;
            max  = v;
        }
    }

    float d  = max / -8.0f;
    float id = (d != 0.0f) ? 1.0f / d : 0.0f;

    vstore_half(d, 0, d_out);

    for (int j = 0; j < QK4_0/2; j++) {
        float x0 = x[j]           * id;
        float x1 = x[j + QK4_0/2] * id;

        int i0 = (int)(x0 + 8.5f);
        int i1 = (int)(x1 + 8.5f);
        if (i0 < 0)  i0 = 0;
        if (i0 > 15) i0 = 15;
        if (i1 < 0)  i1 = 0;
        if (i1 > 15) i1 = 15;

        qs[j] = (uchar)i0 | ((uchar)i1 << 4);
    }
}

kernel void kernel_set_rows_q4_0_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global char  * dst_row = (global char  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x    = src_row + blk * QK4_0;
        global char  * y    = dst_row + blk * Q4_0_BLOCK_SIZE;
        global half  * yd   = (global half  *)(y);
        global uchar * yqs  = (global uchar *)(y + 2);

        quantize_q4_0_block(x, yqs, yd);
    }
}

kernel void kernel_set_rows_q4_0_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst,
        ulong         offsetd,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        ulong         nb1,
        ulong         nb2,
        ulong         nb3
) {
    src0 = src0 + offset0;
    src1 = src1 + offset1;
    dst  = dst  + offsetd;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    global char  * dst_row = (global char  *) (dst  +  i1*nb1  + i02*nb2  + i03*nb3);
    global float * src_row = (global float *) (src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x    = src_row + blk * QK4_0;
        global char  * y    = dst_row + blk * Q4_0_BLOCK_SIZE;
        global half  * yd   = (global half  *)(y);
        global uchar * yqs  = (global uchar *)(y + 2);

        quantize_q4_0_block(x, yqs, yd);
    }
}

// SoA variants for q4_0 dst. Used when the backend has split block_q4_0 records
// into separate quant (dst_q) and scale (dst_d) sub-buffers — same pattern as
// the q8_0 SoA variants above.
//
// Layout (matches kernel_convert_block_q4_0, the "shuffled" variant):
//   dst_q: contiguous 16 packed nibbles per block, block i at offset i * 16 bytes.
//   dst_d: contiguous fp16 scales, block i at offset i * 2 bytes.
// Nibble layout inside each byte is unchanged from AoS: qs[j] low nibble = element j,
// qs[j] high nibble = element j+16. kernel_restore_block_q4_0 copies bytes as-is.
kernel void kernel_set_rows_q4_0_soa_i64(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst_q,
        ulong         offset_q,
        global char * dst_d,
        ulong         offset_d,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        int           ne1_dst,
        int           ne2_dst,
        int           ne3_dst
) {
    src0  = src0  + offset0;
    src1  = src1  + offset1;
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    long i1 = ((global long *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    long row_blk_base = ((long)i03 * ne2_dst * ne1_dst + (long)i02 * ne1_dst + i1) * nblk0;

    global half  * d_row   = (global half  *)(dst_d) + row_blk_base;
    global uchar * q_row   = (global uchar *)(dst_q) + row_blk_base * (QK4_0/2);
    global float * src_row = (global float *)(src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x    = src_row + blk * QK4_0;
        global uchar * qs   = q_row   + blk * (QK4_0/2);
        global half  * d_bk = d_row   + blk;

        quantize_q4_0_block(x, qs, d_bk);
    }
}

kernel void kernel_set_rows_q4_0_soa_i32(
        global char * src0,
        ulong         offset0,
        global char * src1,
        ulong         offset1,
        global char * dst_q,
        ulong         offset_q,
        global char * dst_d,
        ulong         offset_d,
        int           ne01,
        ulong         nb01,
        ulong         nb02,
        ulong         nb03,
        uint4         ne11,
        uint4         ne12,
        ulong         nb10,
        ulong         nb11,
        ulong         nb12,
        int           nblk0,
        int           ne1_dst,
        int           ne2_dst,
        int           ne3_dst
) {
    src0  = src0  + offset0;
    src1  = src1  + offset1;
    dst_q = dst_q + offset_q;
    dst_d = dst_d + offset_d;

    int i03 = get_group_id(2);
    int i02 = get_group_id(1);
    int i01 = get_group_id(0)*get_local_size(1) + get_local_id(1);

    if (i01 >= ne01) {
        return;
    }

    int i12 = fastmod(i03, ne12);
    int i11 = fastmod(i02, ne11);

    int i10 = i01;
    int i1  = ((global int *)(src1 + i10*nb10 + i11*nb11 + i12*nb12))[0];

    long row_blk_base = ((long)i03 * ne2_dst * ne1_dst + (long)i02 * ne1_dst + i1) * nblk0;

    global half  * d_row   = (global half  *)(dst_d) + row_blk_base;
    global uchar * q_row   = (global uchar *)(dst_q) + row_blk_base * (QK4_0/2);
    global float * src_row = (global float *)(src0 + i01*nb01 + i02*nb02 + i03*nb03);

    for (int blk = get_local_id(0); blk < nblk0; blk += get_local_size(0)) {
        global float * x    = src_row + blk * QK4_0;
        global uchar * qs   = q_row   + blk * (QK4_0/2);
        global half  * d_bk = d_row   + blk;

        quantize_q4_0_block(x, qs, d_bk);
    }
}

// CPY between a contiguous f32 tensor and a contiguous q8_0 or q4_0 tensor of as many elements, as the K-shift of a quantized
// cache does (the cache to f32, RoPE, back into the cache). Four work-items per block, 8 values each, so that the loads and
// stores of a subgroup are contiguous; quantized as the kernels above do (the block's maximum through local memory, then the
// same float operations per value). The quantized tensor is in plain blocks at p + offp, or (soa != 0) in the SoA layout of
// the kernels above, its first block being block blk0 of q and d. f is the f32 tensor. Work-groups of CPYQ_WG work-items.
#define CPYQ_WG 64

kernel void kernel_cpy_f32_q8_0(
        global char * f, ulong offf,
        global char * p, ulong offp,
        global char * q, global char * d, ulong blk0, int soa, ulong nblk
) {
    local float lmax[CPYQ_WG];

    const ulong gid  = get_global_id(0);
    const int   lid  = get_local_id(0);
    const ulong b    = gid/4;
    const int   part = gid%4;

    float8 x = (float8)(0.0f);
    if (b < nblk) {
        x = vload8(0, (global float *)(f + offf) + b*QK8_0 + 8*part);
    }
    const float8 ax = fabs(x);
    lmax[lid] = fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)), fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7)));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b >= nblk) {
        return;
    }
    const int   l0   = lid & ~3;
    const float amax = fmax(fmax(lmax[l0], lmax[l0 + 1]), fmax(lmax[l0 + 2], lmax[l0 + 3]));

    const float dd = amax / 127.0f;
    const float id = (dd != 0.0f) ? 127.0f / amax : 0.0f;

    const char8 qv = convert_char8(convert_int8(round(x * id)));
    global char * qs;
    if (soa) {
        qs = q + (blk0 + b)*QK8_0 + 8*part;
        if (part == 0) {
            vstore_half(dd, blk0 + b, (global half *)d);
        }
    } else {
        global char * y = p + offp + b*(2 + QK8_0);
        qs = y + 2 + 8*part;
        if (part == 0) {
            vstore_half(dd, 0, (global half *)y);
        }
    }
    vstore8(qv, 0, qs);
}

kernel void kernel_cpy_q8_0_f32(
        global char * f, ulong offf,
        global char * p, ulong offp,
        global char * q, global char * d, ulong blk0, int soa, ulong nblk
) {
    const ulong gid  = get_global_id(0);
    const ulong b    = gid/4;
    const int   part = gid%4;
    if (b >= nblk) {
        return;
    }
    global char * qs;
    float dd;
    if (soa) {
        qs = q + (blk0 + b)*QK8_0 + 8*part;
        dd = vload_half(blk0 + b, (global half *)d);
    } else {
        global char * y = p + offp + b*(2 + QK8_0);
        qs = y + 2 + 8*part;
        dd = vload_half(0, (global half *)y);
    }
    vstore8(convert_float8(convert_int8(vload8(0, qs))) * dd, 0, (global float *)(f + offf) + b*QK8_0 + 8*part);
}

// q4_0: work-item `part` of a block takes the bytes 4*part .. 4*part + 3, i.e. the values 4*part .. 4*part + 3 (low nibbles)
// and 16 + 4*part .. 16 + 4*part + 3 (high nibbles). The scale comes from the value of largest magnitude, the first one in
// index order on a tie, as quantize_q4_0_block picks it.
kernel void kernel_cpy_f32_q4_0(
        global char * f, ulong offf,
        global char * p, ulong offp,
        global char * q, global char * d, ulong blk0, int soa, ulong nblk
) {
    local float lamax[CPYQ_WG];
    local float lval[CPYQ_WG];
    local int   lidx[CPYQ_WG];

    const ulong gid  = get_global_id(0);
    const int   lid  = get_local_id(0);
    const ulong b    = gid/4;
    const int   part = gid%4;

    float4 xl = (float4)(0.0f), xh = (float4)(0.0f);
    if (b < nblk) {
        global const float * x = (global const float *)(f + offf) + b*QK4_0;
        xl = vload4(0, x + 4*part);
        xh = vload4(0, x + QK4_0/2 + 4*part);
    }
    // this work-item's candidate: values in index order, a strictly larger magnitude replaces
    float bm = 0.0f, bv = 0.0f;
    int   bi = QK4_0;
    const float vs[8] = { xl.s0, xl.s1, xl.s2, xl.s3, xh.s0, xh.s1, xh.s2, xh.s3 };
    for (int k = 0; k < 8; k++) {
        const float a = fabs(vs[k]);
        if (a > bm) {
            bm = a;
            bv = vs[k];
            bi = k < 4 ? 4*part + k : QK4_0/2 + 4*part + k - 4;
        }
    }
    lamax[lid] = bm;
    lval[lid]  = bv;
    lidx[lid]  = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (b >= nblk) {
        return;
    }
    const int l0 = lid & ~3;
    float amax = 0.0f, max = 0.0f;
    int   imax = QK4_0;
    for (int l = l0; l < l0 + 4; l++) {
        if (lamax[l] > amax || (lamax[l] == amax && lamax[l] > 0.0f && lidx[l] < imax)) {
            amax = lamax[l];
            max  = lval[l];
            imax = lidx[l];
        }
    }

    const float dd = max / -8.0f;
    const float id = (dd != 0.0f) ? 1.0f / dd : 0.0f;

    uchar4 qv;
    {
        const float4 x0 = xl * id;
        const float4 x1 = xh * id;
        const int4 i0 = clamp(convert_int4(x0 + 8.5f), 0, 15);
        const int4 i1 = clamp(convert_int4(x1 + 8.5f), 0, 15);
        qv = convert_uchar4(i0 | (i1 << 4));
    }
    global uchar * qs;
    if (soa) {
        qs = (global uchar *)q + (blk0 + b)*(QK4_0/2) + 4*part;
        if (part == 0) {
            vstore_half(dd, blk0 + b, (global half *)d);
        }
    } else {
        global char * y = p + offp + b*Q4_0_BLOCK_SIZE;
        qs = (global uchar *)(y + 2) + 4*part;
        if (part == 0) {
            vstore_half(dd, 0, (global half *)y);
        }
    }
    vstore4(qv, 0, qs);
}

kernel void kernel_cpy_q4_0_f32(
        global char * f, ulong offf,
        global char * p, ulong offp,
        global char * q, global char * d, ulong blk0, int soa, ulong nblk
) {
    const ulong gid  = get_global_id(0);
    const ulong b    = gid/4;
    const int   part = gid%4;
    if (b >= nblk) {
        return;
    }
    global uchar * qs;
    float dd;
    if (soa) {
        qs = (global uchar *)q + (blk0 + b)*(QK4_0/2);
        dd = vload_half(blk0 + b, (global half *)d);
    } else {
        global char * y = p + offp + b*Q4_0_BLOCK_SIZE;
        qs = (global uchar *)(y + 2);
        dd = vload_half(0, (global half *)y);
    }
    const uchar4 v = vload4(0, qs + 4*part);
    global float * o = (global float *)(f + offf) + b*QK4_0;
    vstore4(convert_float4(convert_int4(v & (uchar4)(0x0F)) - 8) * dd, 0, o + 4*part);
    vstore4(convert_float4(convert_int4(v >> (uchar4)(4))   - 8) * dd, 0, o + QK4_0/2 + 4*part);
}
