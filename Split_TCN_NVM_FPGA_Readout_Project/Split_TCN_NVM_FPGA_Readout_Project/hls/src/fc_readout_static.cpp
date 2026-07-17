#include "readout_types.h"
#include "readout_weights.h"

static readout_i32_t scale_q20(readout_i32_t dot, readout_i32_t mul_q30) {
#pragma HLS INLINE
    readout_i64_t p = readout_i64_t(dot) * readout_i64_t(mul_q30);
    readout_i64_t half = readout_i64_t(1) << 9;
    return p >= 0
        ? readout_i32_t((p + half) >> 10)
        : readout_i32_t(-(((-p) + half) >> 10));
}

extern "C" void fc_readout_static(
    const readout_i8_t *embedding,
    readout_i32_t *logits
) {
#pragma HLS INTERFACE m_axi port=embedding offset=slave bundle=gmem0 depth=24
#pragma HLS INTERFACE m_axi port=logits offset=slave bundle=gmem1 depth=10
#pragma HLS INTERFACE s_axilite port=embedding bundle=control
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
            dot += readout_i32_t(x[i]) * readout_i32_t(READOUT_W[o][i]);
        }
        logits[o] = READOUT_BIAS_Q20[o] + scale_q20(dot, READOUT_MUL_Q30[o]);
    }
}
