#ifndef M264_CABAC_H
#define M264_CABAC_H

#include <stddef.h>
#include <stdint.h>

#define M264_CABAC_CONTEXTS 1024

typedef struct {
    const uint8_t *data;
    size_t size, bit_count, pos;
    uint32_t range, val;
    int bits, error;
    uint8_t state[M264_CABAC_CONTEXTS];
} m264_cabac;

extern const uint8_t m264_cabac_lps[256];
extern const uint8_t m264_cabac_next_mps[128];
extern const uint8_t m264_cabac_next_lps[128];
extern const uint8_t m264_cabac_norm[256];

int m264_cabac_init(m264_cabac *c, const uint8_t *data, size_t size,
                    size_t bit_count, size_t bit_pos);
int m264_cabac_init_context(m264_cabac *c, unsigned index, int m, int n, int qp);
int m264_cabac_init_contexts(m264_cabac *c, const int8_t (*params)[2],
                             size_t count, int qp);
int m264_cabac_init_h264_contexts(m264_cabac *c, int slice_type,
                                  int cabac_init_idc, int qp);
int m264_cabac_restart(m264_cabac *c, size_t bit_pos);
int m264_cabac_intra_mb_type(m264_cabac *c, int left_i16_or_pcm,
                             int top_i16_or_pcm);

static inline void m264_cabac_refill(m264_cabac *c) {
    size_t p = c->pos;
    uint32_t v;
    if (p + 2 <= c->size) {
        v = ((uint32_t)c->data[p] << 8) | c->data[p + 1];
    } else {
        uint32_t hi = p < c->size ? c->data[p] : 0;
        uint32_t lo = p + 1 < c->size ? c->data[p + 1] : 0;
        v = (hi << 8) | lo;
    }
    c->val = (c->val << 16) | v; c->bits += 16; c->pos = p + 2;
}

static inline size_t m264_cabac_pos(const m264_cabac *c) { return c->pos * 8 - (size_t)c->bits; }
static inline int m264_cabac_err(const m264_cabac *c) { return c->error || m264_cabac_pos(c) > c->bit_count; }

static inline int m264_cabac_bin(m264_cabac *c, unsigned index) {
    uint8_t *sp = &c->state[index & (M264_CABAC_CONTEXTS - 1)];
    unsigned s = *sp, bin;
    uint32_t range = c->range, lps = m264_cabac_lps[((s >> 1) << 2) | ((range >> 6) & 3)], scaled;
    range -= lps; scaled = range << c->bits;
    if (c->val < scaled) {
        bin = s & 1; *sp = m264_cabac_next_mps[s];
        if (range >= 256) { c->range = range; return (int)bin; }
    } else {
        bin = (s & 1) ^ 1; c->val -= scaled; range = lps;
        *sp = m264_cabac_next_lps[s];
    }
    { unsigned n = m264_cabac_norm[range]; c->range = range << n; c->bits -= (int)n; }
    if (c->bits < 8) m264_cabac_refill(c);
    return (int)bin;
}

static inline int m264_cabac_bypass(m264_cabac *c) {
    uint32_t scaled; int bin = 0;
    c->bits--; scaled = c->range << c->bits;
    if (c->val >= scaled) { c->val -= scaled; bin = 1; }
    if (c->bits < 8) m264_cabac_refill(c);
    return bin;
}

static inline int m264_cabac_terminate(m264_cabac *c) {
    c->range -= 2;
    if (c->val >= c->range << c->bits) return 1;
    if (c->range < 256) {
        c->range <<= 1; c->bits--;
        if (c->bits < 8) m264_cabac_refill(c);
    }
    return 0;
}

#endif
