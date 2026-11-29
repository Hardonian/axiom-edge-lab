#include <stdio.h>
#include "axiom_edge.h"

int main(void) {
    CAxiomTensor graph[3] = {
        {1, 1024 * 512, 64, 0, 2},
        {2, 1024 * 512, 64, 1, 3},
        {3, 1024 * 512, 64, 3, 5}
    };
    CAxiomReceipt r;
    int32_t rc = axiom_plan_and_prove(0, graph, 3, &r);
    if (rc != 0) {
        fprintf(stderr, "[c-abi] FAIL rc=%d\n", rc);
        return 1;
    }
    printf("[c-abi] PASS coral-edgetpu | peak=%zu naive=%zu limit=%zu | sha256=%.16s...\n",
           r.peak_bytes, r.naive_bytes, r.sram_limit_bytes, r.receipt_hex);
    return 0;
}
