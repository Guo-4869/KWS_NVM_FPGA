#include "readout_types.h"

static readout_i32_t scale_q20(readout_i32_t dot, readout_i32_t mul_q30) {
#pragma HLS INLINE
    readout_i64_t p = readout_i64_t(dot) * readout_i64_t(mul_q30);
    readout_i64_t half = readout_i64_t(1) << 9;
    return p >= 0
        ? readout_i32_t((p + half) >> 10)
        : readout_i32_t(-(((-p) + half) >> 10));
}

extern "C" void fc_readout_runtime(
    const readout_i8_t *embedding,
    const readout_i8_t *weights,
    const readout_i32_t *mul_q30,
    const readout_i32_t *bias_q20,
    readout_i32_t *logits
) {
#pragma HLS INTERFACE m_axi port=embedding offset=slave bundle=gmem0 depth=24
#pragma HLS INTERFACE m_axi port=weights offset=slave bundle=gmem1 depth=240
#pragma HLS INTERFACE m_axi port=mul_q30 offset=slave bundle=gmem2 depth=10
#pragma HLS INTERFACE m_axi port=bias_q20 offset=slave bundle=gmem3 depth=10
#pragma HLS INTERFACE m_axi port=logits offset=slave bundle=gmem4 depth=10
#pragma HLS INTERFACE s_axilite port=embedding bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=mul_q30 bundle=control
#pragma HLS INTERFACE s_axilite port=bias_q20 bundle=control
#pragma HLS INTERFACE s_axilite port=logits bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    readout_i8_t x[24];
#pragma HLS ARRAY_PARTITION variable=x complete

    for (int i = 0; i < 24; ++i) {
#pragma HLS PIPELINE II=1
        x[i] = embedding[i];
    }

    for (int o = 0; o < 10; ++o) {
        readout_i32_t dot = 0;
        for (int i = 0; i < 24; ++i) {
#pragma HLS PIPELINE II=1
            dot += readout_i32_t(x[i])
                 * readout_i32_t(weights[o * 24 + i]);
        }
        logits[o] = bias_q20[o] + scale_q20(dot, mul_q30[o]);
    }
}
