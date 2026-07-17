#include "xparameters.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xtime_l.h"
#include "xfc_readout_runtime.h"

#define EMBED_DIM 24
#define N_CLASSES 10

static signed char embedding[EMBED_DIM] __attribute__((aligned(64)));
static signed char weights[N_CLASSES * EMBED_DIM] __attribute__((aligned(64)));
static int mul_q30[N_CLASSES] __attribute__((aligned(64)));
static int bias_q20[N_CLASSES] __attribute__((aligned(64)));
static int logits[N_CLASSES] __attribute__((aligned(64)));

int main(void) {
    XFc_readout_runtime ip;
    if (XFc_readout_runtime_Initialize(
            &ip, XPAR_FC_READOUT_RUNTIME_0_DEVICE_ID) != XST_SUCCESS) {
        xil_printf("IP init failed\r\n");
        return -1;
    }

    /*
     * 将export_readout_hls.py导出的数组复制到上述缓冲区。
     * 第一阶段可放DDR；真实NVM版本把weights/mul/bias地址指向NVM映射区。
     */

    Xil_DCacheFlushRange((UINTPTR)embedding, sizeof(embedding));
    Xil_DCacheFlushRange((UINTPTR)weights, sizeof(weights));
    Xil_DCacheFlushRange((UINTPTR)mul_q30, sizeof(mul_q30));
    Xil_DCacheFlushRange((UINTPTR)bias_q20, sizeof(bias_q20));
    Xil_DCacheFlushRange((UINTPTR)logits, sizeof(logits));

    XFc_readout_runtime_Set_embedding(&ip, (u32)embedding);
    XFc_readout_runtime_Set_weights(&ip, (u32)weights);
    XFc_readout_runtime_Set_mul_q30(&ip, (u32)mul_q30);
    XFc_readout_runtime_Set_bias_q20(&ip, (u32)bias_q20);
    XFc_readout_runtime_Set_logits(&ip, (u32)logits);

    XTime t0, t1;
    XTime_GetTime(&t0);
    XFc_readout_runtime_Start(&ip);
    while (!XFc_readout_runtime_IsDone(&ip)) {}
    XTime_GetTime(&t1);

    Xil_DCacheInvalidateRange((UINTPTR)logits, sizeof(logits));

    int pred = 0;
    for (int o = 1; o < N_CLASSES; ++o) {
        if (logits[o] > logits[pred]) pred = o;
    }

    xil_printf("pred=%d timer_counts=%llu\r\n",
               pred, (unsigned long long)(t1 - t0));
    return 0;
}
