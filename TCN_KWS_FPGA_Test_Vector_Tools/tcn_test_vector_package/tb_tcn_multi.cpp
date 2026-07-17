#include <cstdio>
#include <cstdint>
#include "tcn_kws.h"
#include "test_vectors.h"

static int argmax10(const int32_t_hls logits[N_CLASSES]) {
    int best = 0;
    for (int i = 1; i < N_CLASSES; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

int main() {
    static int8_t_hls input[TV_INPUT_SIZE];
    static int32_t_hls logits[N_CLASSES];

    FILE *csv = std::fopen("hls_c_reference.csv", "w");
    if (!csv) {
        std::printf("ERROR: cannot create hls_c_reference.csv\n");
        return 1;
    }
    std::fprintf(csv, "sample_index,sample_name,true_label,qat_pred,hls_pred");
    for (int c = 0; c < N_CLASSES; ++c) std::fprintf(csv, ",logit_%d", c);
    std::fprintf(csv, "\n");

    int top1_match_qat = 0;
    int top1_match_true = 0;

    for (int s = 0; s < TV_NUM_SAMPLES; ++s) {
        for (int i = 0; i < TV_INPUT_SIZE; ++i) {
            input[i] = int8_t_hls(TV_INPUTS[s][i]);
        }
        for (int c = 0; c < N_CLASSES; ++c) logits[c] = 0;

        tcn_kws_accel(input, logits, TV_INPUT_LENGTHS[s]);
        const int pred = argmax10(logits);
        if (pred == TV_QAT_PRED_LABELS[s]) ++top1_match_qat;
        if (pred == TV_TRUE_LABELS[s]) ++top1_match_true;

        std::printf(
            "[%02d] %-24s true=%d(%s) qat=%d(%s) hls=%d(%s)\n",
            s,
            TV_SAMPLE_NAMES[s],
            TV_TRUE_LABELS[s], TV_CLASS_NAMES[TV_TRUE_LABELS[s]],
            TV_QAT_PRED_LABELS[s], TV_CLASS_NAMES[TV_QAT_PRED_LABELS[s]],
            pred, TV_CLASS_NAMES[pred]
        );
        std::printf("     HLS logits Q12.20:");
        for (int c = 0; c < N_CLASSES; ++c) {
            std::printf(" %d", (int)logits[c]);
        }
        std::printf("\n");

        std::fprintf(
            csv, "%d,%s,%d,%d,%d",
            s, TV_SAMPLE_NAMES[s], TV_TRUE_LABELS[s], TV_QAT_PRED_LABELS[s], pred
        );
        for (int c = 0; c < N_CLASSES; ++c) {
            std::fprintf(csv, ",%d", (int)logits[c]);
        }
        std::fprintf(csv, "\n");
    }

    std::fclose(csv);
    std::printf("\nHLS vs QAT Top-1: %d/%d\n", top1_match_qat, TV_NUM_SAMPLES);
    std::printf("HLS vs true label: %d/%d\n", top1_match_true, TV_NUM_SAMPLES);
    std::printf("Generated hls_c_reference.csv\n");

    /* For co-simulation, require exact Top-1 agreement with QAT on the easy set. */
    return (top1_match_qat == TV_NUM_SAMPLES) ? 0 : 2;
}
