#include <stdio.h>
#include "axiom_pjrt.h"
int main(void) {
    const PjrtApi *api = GetPjrtApi();
    if (!api || !api->compile_and_prove) return 1;
    const size_t MB = 1024 * 1024;
    PjrtTensorSpec g[4] = {{1,5*MB,64,0,6},{2,4*MB,64,1,4},{3,3*MB,64,2,5},{4,1*MB,64,5,7}};
    PjrtCompileReceipt r;
    if (api->compile_and_prove(0, g, 4, &r) != 0) return 1;
    printf("[pjrt-abi] PASS v%d.%d coral | sram=%.2fMiB spilled=%zu (%.2fMiB) | sha256=%.16s...\n",
           api->api_version.major, api->api_version.minor,
           (double)r.sram_peak_bytes/(double)MB, r.spilled_tensors, (double)r.spilled_bytes/(double)MB, r.receipt_hex);
    return 0;
}
