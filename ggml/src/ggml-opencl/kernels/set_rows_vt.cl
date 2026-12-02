#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// SET_ROWS of single-element f32 rows into an f16 tensor with i64 indices, as the transposed V cache is written:
// src has nt tokens of n values and value j of token t goes to dst[idx[t*n + j]].
// The cache gives every token the indices idx[t*n] + j*step, with step = idx[1] - idx[0]. kernel_set_rows_vt_check
// tests that for all t and j and clears `ok` when one index differs; kernel_set_rows_f16_vt then reads only idx[t*n],
// or every index when `ok` is 0.

kernel void kernel_set_rows_vt_check(
        global long * idx,
        ulong offset1,
        global int * ok,
        int n,
        int nt
) {
    idx = (global long *)((global char *)idx + offset1);

    const int t  = get_global_id(1);
    const int j0 = get_global_id(0)*16;

    if (t >= nt || j0 >= n) {
        return;
    }

    const long step = idx[1] - idx[0];
    const long base = idx[(long)t*n];

    int bad = 0;
    for (int j = j0; j < min(j0 + 16, n); j++) {
        bad |= idx[(long)t*n + j] != base + j*step;
    }
    if (bad) {
        ok[0] = 0;
    }
}

// A work-group of 64 moves a tile of 16 tokens x 16 values through local memory: float4 loads along a token,
// half4 stores along 4 tokens where their rows are consecutive (and 8 bytes aligned), else single stores.
kernel void kernel_set_rows_f16_vt(
        global float * src0,
        ulong offset0,
        global long * idx,
        ulong offset1,
        global half * dst,
        ulong offsetd,
        global int * ok,
        int n,
        int nt,
        local float * tile, // 16 x 16
        local long * rows   // 16
) {
    src0 = (global float *)((global char *)src0 + offset0);
    idx  = (global long  *)((global char *)idx  + offset1);
    dst  = (global half  *)((global char *)dst  + offsetd);

    const int a  = get_local_id(0)/4;
    const int b  = get_local_id(0)%4;
    const int j0 = get_group_id(0)*16;
    const int t0 = get_group_id(1)*16;

    const int  fast = ok[0];
    const long step = idx[1] - idx[0];

    // token t0 + a, values j0 + 4*b .. j0 + 4*b + 3
    if (t0 + a < nt) {
        vstore4(vload4(0, src0 + (long)(t0 + a)*n + j0 + 4*b), 0, tile + 16*a + 4*b);
        if (b == 0) {
            rows[a] = idx[(long)(t0 + a)*n];
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // value j0 + a of tokens t0 + 4*b .. t0 + 4*b + 3
    const int j  = j0 + a;
    const int ts = t0 + 4*b;

    if (ts >= nt) {
        return;
    }

    float v[4];
    for (int i = 0; i < 4; i++) {
        v[i] = ts + i < nt ? tile[16*(4*b + i) + a] : 0.0f;
    }

    if (fast) {
        const long r0 = rows[4*b] + j*step;
        if (ts + 3 < nt && (r0 & 3) == 0 &&
            rows[4*b + 1] == rows[4*b] + 1 && rows[4*b + 2] == rows[4*b] + 2 && rows[4*b + 3] == rows[4*b] + 3) {
            vstore_half4(vload4(0, v), 0, dst + r0);
        } else {
            for (int i = 0; i < 4; i++) {
                if (ts + i < nt) {
                    dst[rows[4*b + i] + j*step] = v[i];
                }
            }
        }
    } else {
        for (int i = 0; i < 4; i++) {
            if (ts + i < nt) {
                dst[idx[(long)(ts + i)*n + j]] = v[i];
            }
        }
    }
}
