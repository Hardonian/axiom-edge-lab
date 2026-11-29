#ifndef AXIOM_PJRT_H
#define AXIOM_PJRT_H
#include <stddef.h>
#include <stdint.h>
typedef struct { uint32_t id; size_t size; size_t align; uint32_t birth; uint32_t death; } PjrtTensorSpec;
typedef struct { size_t sram_peak_bytes; size_t naive_bytes; size_t spilled_tensors; size_t spilled_bytes; char receipt_hex[65]; } PjrtCompileReceipt;
typedef struct { int32_t major; int32_t minor; } PjrtApiVersion;
typedef struct { size_t struct_size; PjrtApiVersion api_version; int32_t (*compile_and_prove)(uint32_t, const PjrtTensorSpec *, size_t, PjrtCompileReceipt *); } PjrtApi;
const PjrtApi *GetPjrtApi(void);
#endif
