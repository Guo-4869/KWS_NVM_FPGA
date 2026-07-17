#include <iostream>
#include "readout_types.h"
#include "readout_test_vectors.h"

extern "C" void fc_readout_static(
    const readout_i8_t *embedding,
    readout_i32_t *logits
);

int main() {
    int errors = 0;
    for (int s = 0; s < READOUT_TV_NUM; ++s) {
        readout_i32_t logits[10] = {0};
        fc_readout_static(READOUT_TV_EMBEDDINGS[s], logits);

        int pred = 0;
        for (int o = 0; o < 10; ++o) {
            if (logits[o] != READOUT_TV_LOGITS_Q20[s][o]) {
                std::cerr << "Mismatch s=" << s << " o=" << o
                          << " got=" << logits[o]
                          << " ref=" << READOUT_TV_LOGITS_Q20[s][o] << "\n";
                ++errors;
            }
            if (logits[o] > logits[pred]) pred = o;
        }
        std::cout << "sample=" << s
                  << " pred=" << pred
                  << " expected=" << READOUT_TV_PRED[s] << "\n";
    }
    std::cout << "errors=" << errors << "\n";
    return errors == 0 ? 0 : 1;
}
