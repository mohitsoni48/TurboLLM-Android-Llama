#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// f32 weights with few rows (a MoE router: one row per expert) times a batch of tokens, for GPUs with 16-wide subgroups. The
// tiled f32 GEMM (mul_mm_f32_f32_l4_lm.cl) computes 64 x 64 output tiles, so a weight of a few dozen rows runs as a handful
// of work-groups. Here a subgroup takes TILE rows and TILE tokens: its work-items split the inputs in steps of 4 values and
// reduce at the end, and the batch runs as many small work-groups. Built with TILE = 2 and 4.
// src0: ne01 rows of ne00 floats, ldx floats apart; src1: ne11 columns of ne00 floats, ldy apart; dst: ne11 columns of ne01
// floats, ldd apart. ne00 must be a multiple of 4. Rows and columns past the end read the last one and are not written.

#ifndef TILE
#define TILE 4
#endif

__attribute__((reqd_work_group_size(16, 1, 1)))
kernel void kernel_mul_mm_f32_f32_small(
        global const float * src0,
        ulong offset0,
        global const float * src1,
        ulong offset1,
        global float * dst,
        ulong offsetd,
        int ne00,
        int ne01,
        int ne11,
        int ldx,
        int ldy,
        int ldd
) {
    src0 = (global const float *)((global const char *)src0 + offset0);
    src1 = (global const float *)((global const char *)src1 + offset1);
    dst  = (global float *)((global char *)dst + offsetd);

    const int lane = get_sub_group_local_id();
    const int row  = get_group_id(0)*TILE;
    const int col  = get_group_id(1)*TILE;

    // one pointer per operand, the other rows and columns as offsets: fewer registers
    global const float * xp = src0 + (size_t)row*ldx + 4*lane;
    global const float * yp = src1 + (size_t)col*ldy + 4*lane;
    const int x1 = min(row + 1, ne01 - 1)*ldx - row*ldx;
    const int y1 = min(col + 1, ne11 - 1)*ldy - col*ldy;
#if TILE > 2
    const int x2 = min(row + 2, ne01 - 1)*ldx - row*ldx;
    const int x3 = min(row + 3, ne01 - 1)*ldx - row*ldx;
    const int y2 = min(col + 2, ne11 - 1)*ldy - col*ldy;
    const int y3 = min(col + 3, ne11 - 1)*ldy - col*ldy;
#endif

    float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f; // row, column
#if TILE > 2
    float s02 = 0.0f, s03 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f, s23 = 0.0f;
    float s30 = 0.0f, s31 = 0.0f, s32 = 0.0f, s33 = 0.0f;
#endif

    for (int k = 4*lane; k < ne00; k += 64) {
        const float4 a0 = vload4(0, yp), a1 = vload4(0, yp + y1);
#if TILE > 2
        const float4 a2 = vload4(0, yp + y2), a3 = vload4(0, yp + y3);
#endif
        {
            const float4 w = vload4(0, xp);
            s00 += dot(w, a0); s01 += dot(w, a1);
#if TILE > 2
            s02 += dot(w, a2); s03 += dot(w, a3);
#endif
        }
        {
            const float4 w = vload4(0, xp + x1);
            s10 += dot(w, a0); s11 += dot(w, a1);
#if TILE > 2
            s12 += dot(w, a2); s13 += dot(w, a3);
#endif
        }
#if TILE > 2
        {
            const float4 w = vload4(0, xp + x2);
            s20 += dot(w, a0); s21 += dot(w, a1); s22 += dot(w, a2); s23 += dot(w, a3);
        }
        {
            const float4 w = vload4(0, xp + x3);
            s30 += dot(w, a0); s31 += dot(w, a1); s32 += dot(w, a2); s33 += dot(w, a3);
        }
#endif
        xp += 64;
        yp += 64;
    }

    s00 = sub_group_reduce_add(s00); s01 = sub_group_reduce_add(s01);
    s10 = sub_group_reduce_add(s10); s11 = sub_group_reduce_add(s11);
#if TILE > 2
    s02 = sub_group_reduce_add(s02); s03 = sub_group_reduce_add(s03);
    s12 = sub_group_reduce_add(s12); s13 = sub_group_reduce_add(s13);
    s20 = sub_group_reduce_add(s20); s21 = sub_group_reduce_add(s21);
    s22 = sub_group_reduce_add(s22); s23 = sub_group_reduce_add(s23);
    s30 = sub_group_reduce_add(s30); s31 = sub_group_reduce_add(s31);
    s32 = sub_group_reduce_add(s32); s33 = sub_group_reduce_add(s33);
#endif
    if (lane == 0) {
        global float * o = dst + (size_t)col*ldd + row;
        const bool r1 = row + 1 < ne01;
        o[0] = s00;
        if (r1) { o[1] = s10; }
#if TILE > 2
        const bool r2 = row + 2 < ne01, r3 = row + 3 < ne01;
        if (r2) { o[2] = s20; }
        if (r3) { o[3] = s30; }
#endif
        if (col + 1 < ne11) {
            o += ldd;
            o[0] = s01;
            if (r1) { o[1] = s11; }
#if TILE > 2
            if (r2) { o[2] = s21; }
            if (r3) { o[3] = s31; }
#endif
        }
#if TILE > 2
        if (col + 2 < ne11) {
            o += ldd;
            o[0] = s02;
            if (r1) { o[1] = s12; }
            if (r2) { o[2] = s22; }
            if (r3) { o[3] = s32; }
        }
        if (col + 3 < ne11) {
            o += ldd;
            o[0] = s03;
            if (r1) { o[1] = s13; }
            if (r2) { o[2] = s23; }
            if (r3) { o[3] = s33; }
        }
#endif
    }
}
