#include <iostream>
#include "readout_types.h"
#include "readout_weights.h"
#include "readout_test_vectors.h"

extern "C" void fc_readout_runtime(
    const readout_i8_t *embedding,
    const readout_i8_t *weights,
    const readout_i32_t *mul_q30,
    const readout_i32_t *bias_q20,
    readout_i32_t *logits
);

int main() {
    int errors = 0;
    for (int s = 0; s < READOUT_TV_NUM; ++s) {
        readout_i32_t logits[10] = {0};
        fc_readout_runtime(
            READOUT_TV_EMBEDDINGS[s],
            &READOUT_W[0][0],
            READOUT_MUL_Q30,
            READOUT_BIAS_Q20,
            logits
        );

        for (int o = 0; o < 10; ++o) {
            if (logits[o] != READOUT_TV_LOGITS_Q20[s][o]) {
                std::cerr << "Mismatch s=" << s << " o=" << o
                          << " got=" << logits[o]
                          << " ref=" << READOUT_TV_LOGITS_Q20[s][o] << "\n";
                ++errors;
            }
        }
    }
    std::cout << "errors=" << errors << "\n";
    return errors == 0 ? 0 : 1;
}
