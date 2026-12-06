#include "cabac.h"
#include <string.h>

extern const int8_t m264_h264_cabac_init[4][M264_CABAC_CONTEXTS][2];

const uint8_t m264_cabac_lps[256] = {
    128,176,208,240,128,167,197,227,128,158,187,216,123,150,178,205,
    116,142,169,195,111,135,160,185,105,128,152,175,100,122,144,166,
    95,116,137,158,90,110,130,150,85,104,123,142,81,99,117,135,
    77,94,111,128,73,89,105,122,69,85,100,116,66,80,95,110,
    62,76,90,104,59,72,86,99,56,69,81,94,53,65,77,89,
    51,62,73,85,48,59,69,80,46,56,66,76,43,53,63,72,
    41,50,59,69,39,48,56,65,37,45,54,62,35,43,51,59,
    33,41,48,56,32,39,46,53,30,37,43,50,29,35,41,48,
    27,33,39,45,26,31,37,43,24,30,35,41,23,28,33,39,
    22,27,32,37,21,26,30,35,20,24,29,33,19,23,27,31,
    18,22,26,30,17,21,25,28,16,20,23,27,15,19,22,25,
    14,18,21,24,14,17,20,23,13,16,19,22,12,15,18,21,
    12,14,17,20,11,14,16,19,11,13,15,18,10,12,15,17,
    10,12,14,16,9,11,13,15,9,11,12,14,8,10,12,14,
    8,9,11,13,7,9,11,12,7,9,10,12,7,8,10,11,
    6,8,9,11,6,7,9,10,6,7,8,9,2,2,2,2
};
const uint8_t m264_cabac_next_mps[128] = {
    2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,
    18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,
    34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,
    50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,
    66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,
    82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,
    98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,
    114,115,116,117,118,119,120,121,122,123,124,125,124,125,126,127
};
const uint8_t m264_cabac_next_lps[128] = {
    1,0,0,1,2,3,4,5,4,5,8,9,8,9,10,11,
    12,13,14,15,16,17,18,19,18,19,22,23,22,23,24,25,
    26,27,26,27,30,31,30,31,32,33,32,33,36,37,36,37,
    38,39,38,39,42,43,42,43,44,45,44,45,46,47,48,49,
    48,49,50,51,52,53,52,53,54,55,54,55,56,57,58,59,
    58,59,60,61,60,61,60,61,62,63,64,65,64,65,66,67,
    66,67,66,67,68,69,68,69,70,71,70,71,70,71,72,73,
    72,73,72,73,74,75,74,75,74,75,76,77,76,77,126,127
};
const uint8_t m264_cabac_norm[256] = {
    0,8,7,7,6,6,6,6,5,5,5,5,5,5,5,5,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static int start(m264_cabac *c, size_t bit_pos) {
    size_t end = bit_pos + 9, i;
    uint32_t v = 0; int r = (int)(-end & 7);
    if (end > c->bit_count) { c->error = 1; return -1; }
    for (i = bit_pos; i < end + (size_t)r; i++) v = v << 1 | ((c->data[i >> 3] >> (7 - (i & 7))) & 1);
    c->range = 510; c->val = v; c->bits = r; c->pos = (end + 7) >> 3; c->error = 0;
    if ((v >> r) >= c->range) { c->error = 1; return -1; }
    if (c->bits < 8) m264_cabac_refill(c);
    return 0;
}

int m264_cabac_init(m264_cabac *c, const uint8_t *data, size_t size,
                    size_t bit_count, size_t bit_pos) {
    if (!c || (!data && size) || size > (size_t)-1 / 8 ||
        bit_count > size * 8 || bit_pos > bit_count) return -1;
    memset(c, 0, sizeof *c);
    c->data = data; c->size = size; c->bit_count = bit_count;
    return start(c, bit_pos);
}

int m264_cabac_init_context(m264_cabac *c, unsigned index, int m, int n, int qp) {
    int pre;
    if (!c || index >= M264_CABAC_CONTEXTS || qp < 0 || qp > 51) return -1;
    pre = ((m * qp) >> 4) + n;
    pre = pre < 1 ? 1 : pre > 126 ? 126 : pre;
    c->state[index] = (uint8_t)(pre <= 63 ? (63 - pre) << 1 : ((pre - 64) << 1) | 1);
    return 0;
}

int m264_cabac_init_contexts(m264_cabac *c, const int8_t (*params)[2],
                             size_t count, int qp) {
    size_t i;
    if (!c || (!params && count) || count > M264_CABAC_CONTEXTS ||
        qp < 0 || qp > 51) return -1;
    for (i = 0; i < count; i++)
        if (m264_cabac_init_context(c, (unsigned)i, params[i][0], params[i][1], qp))
            return -1;
    return 0;
}

int m264_cabac_init_h264_contexts(m264_cabac *c, int slice_type,
                                  int cabac_init_idc, int qp) {
    unsigned table;
    if (!c || slice_type < 0 || slice_type > 4 || qp < 0 || qp > 51)
        return -1;
    if (slice_type == 2 || slice_type == 4) table = 0;
    else {
        if (cabac_init_idc < 0 || cabac_init_idc > 2) return -1;
        table = (unsigned)cabac_init_idc + 1;
    }
    return m264_cabac_init_contexts(c, m264_h264_cabac_init[table],
                                    M264_CABAC_CONTEXTS, qp);
}

int m264_cabac_restart(m264_cabac *c, size_t bit_pos) {
    if (!c || bit_pos > c->bit_count) return -1;
    return start(c, bit_pos);
}

int m264_cabac_intra_mb_type(m264_cabac *c, int left_i16_or_pcm,
                             int top_i16_or_pcm) {
    unsigned ctx;
    int bin, type, chroma;
    if (!c || (left_i16_or_pcm != 0 && left_i16_or_pcm != 1) ||
        (top_i16_or_pcm != 0 && top_i16_or_pcm != 1)) return -1;
    ctx = (unsigned)(left_i16_or_pcm + top_i16_or_pcm);
    bin = m264_cabac_bin(c, 3 + ctx);
    if (bin < 0) return -1;
    if (!bin) return 0;
    bin = m264_cabac_terminate(c);
    if (bin < 0) return -1;
    if (bin) return 25;

    type = 1 + 12 * m264_cabac_bin(c, 6 + ctx);
    if (c->error) return -1;
    chroma = m264_cabac_bin(c, 7 + ctx);
    if (chroma < 0) return -1;
    if (chroma) {
        type += 4 + 4 * m264_cabac_bin(c, 8 + ctx);
        if (c->error) return -1;
    }
    type += 2 * m264_cabac_bin(c, 9 + ctx);
    if (c->error) return -1;
    type += m264_cabac_bin(c, 10 + ctx);
    if (c->error) return -1;
    return type;
}
