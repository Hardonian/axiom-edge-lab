#ifndef AXIOM_EDGE_H
#define AXIOM_EDGE_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t id;
    size_t size;
    size_t align;
    uint32_t birth;
    uint32_t death;
} CAxiomTensor;

typedef struct {
    size_t peak_bytes;
    size_t naive_bytes;
    size_t sram_limit_bytes;
    char receipt_hex[65];
} CAxiomReceipt;

int32_t axiom_plan_and_prove(
    uint32_t target_id,
    const CAxiomTensor *tensors,
    size_t count,
    CAxiomReceipt *out
);
#endif
