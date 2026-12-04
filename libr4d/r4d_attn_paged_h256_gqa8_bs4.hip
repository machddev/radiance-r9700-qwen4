// R4D attention at eight queries per KV head, head_dim 256, paged block 4:
// Qwen4-35B-A3B QSA layers (16 query heads over 2 KV heads, TP1/TP2).
#define R4D_ATTN_GQA     8
#define R4D_ATTN_SYM_TAG 8_bs4
#define R4D_ATTN_H128    0
#define G8_BLOCK_SIZE    4
#define G8_MAX_DECODE_ROWS 128
#define G8_USEL_GEOMS(X) X(0, 8, 0) X(1, 24, 8)

#include "r4d_attn_paged_gqa8.hip"
