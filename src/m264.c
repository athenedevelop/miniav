#include <stdlib.h>
#include <string.h>
#include "m264.h"
#include "cabac.h"
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(__GNUC__)
#define M264_AINLINE static inline __attribute__((always_inline))
#define M264_ALIGN(n) __attribute__((aligned(n)))
#define M264_NOINLINE __attribute__((noinline))
#define M264_LIKELY(x) __builtin_expect(!!(x), 1)
#define M264_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define M264_AINLINE static inline
#define M264_ALIGN(n)
#define M264_NOINLINE
#define M264_LIKELY(x) (x)
#define M264_UNLIKELY(x) (x)
#endif

typedef struct {
    const uint8_t *d;
    size_t pos, nbits;
    int err;
} br_t;

typedef struct {
    int id, profile, level, cset3;
    int log2_max_fn, poc_type, log2_max_poc, delta_poc_always_zero;
    int off_non_ref, off_top_bot, n_cycle;
    int32_t off_ref[256];
    int max_refs, gaps;
    int w, h, crop[4];
    int mbw, mbh, nmb;
    int direct8x8;
    int vui_reorder, vui_maxdec;
    int vui_matrix_coeffs, vui_full_range;
    int valid;
    int sl_present; uint8_t sl_state[8]; uint8_t sl4[6][16], sl8[2][64];
} sps_t;

typedef struct {
    int id, sps_id;
    int entropy;
    int bottom_poc_present;
    int constrained;
    int cqp_off[2];
    int nref_def[2];
    int weighted, bipred;
    int init_qp;
    int dbk_ctrl;
    int redundant;
    int valid;
    int t8x8, sl_present; uint8_t sl_state[8]; uint8_t sl4[6][16], sl8[2][64];
} pps_t;

typedef struct {
    uint8_t *buf;
    uint8_t *p[3];
    int16_t *mv[2];
    int8_t *ref[2];
    int32_t *refid[2];
    int fn, serial, poc;
    uint8_t waiting, ready;
} pic_t;

typedef struct {
    uint8_t *data;
    size_t size, pos, cap;
    int avcc_len;
    int ended;
} m264_stream_t;

typedef struct {
    uint16_t coeff_token[4][512];
    uint16_t chroma_dc_token[64];
    uint16_t total_zeros[15][64];
    uint16_t run[7][16];
} cavlc_luts;

enum { SL_P = 0, SL_B = 1, SL_I = 2 };

typedef struct {
    int type;
    int idr, ref_idc, slice_id, first_mb, frame_num, idr_pic_id;
    int poc_lsb, delta_poc_bottom, delta_poc[2];
    int qp, cabac_init_idc;
    int nref[2];
    int direct_spatial;
    int luma_denom, chroma_denom;
    int16_t weight[2][32][3], offset[2][32][3];
    pic_t *list[2][34];
    pps_t *pps;
    int n_reord[2], reord_idc[2][34], reord_val[2][34];
    int mmco_adaptive, n_mmco, mmco_op[34], mmco_val[34];
    int dbk_idc, offa, offb;
    int skip;
    int16_t dsf[16];
    uint8_t dsf_zero[16];
    int16_t iw0[16][16], iw1[16][16];
} sl_t;

struct m264 {
    unsigned flags;
    sps_t sps[32];
    sps_t act;
    pps_t pps[256];
    sl_t sl;
    int err_code;
    char err_msg[128];
    int w, h, cw, w4, mbw, mbh, nmb;
    pic_t pool[32];
    int npool;
    pic_t *cur, *last_out;
    pic_t *refs[32]; int nrefs;
    pic_t *waiting[34]; int nwait;
    pic_t *ready[34]; int nready;
    int serial, prev_fn;
    int dpb_size, reorder_lim;

    int prev_poc_msb, prev_poc_lsb, prev_fn_num, prev_fn_offset;
    int cur_poc_msb, cur_fn_offset, cur_top, cur_bot, cur_mmco5;

    int key_valid, key_fn, key_pps, key_refzero, key_lsb, key_dbot, key_d0, key_d1, key_idr, key_idrid;
    int qp, last_dqp;
    int mbs_done, slice_counter;
    int16_t *mv[2];
    int8_t *ref[2];
    int32_t *refid[2];
    uint8_t *mvd[2];
    uint8_t *nzy;
    uint16_t *nzm;
    uint8_t *nzc[2];
    int8_t *ipm;
    int *mbslice;
    uint8_t *mbintra;
    int8_t *mbqp;
    int8_t *mboa, *mbob;
    uint8_t *mbdbk;
    uint8_t *mbt8;
    uint8_t *mbskip, *mbdirect, *mbcbp, *mbdc, *mbcmode, *mbi16pcm;
    uint8_t *mbuni, *mbqpc[2];
    uint8_t qpc_lut[2][52];
    int dbk_next, dbk_at, mb_prefix;
    cavlc_luts cavlc_lut;
    m264_cabac cabac;
    int use_cabac;
    int32_t dq4[6][52][16], dq8[2][52][64]; int stamp, dq_stamp, dq_pps;
    int dsp_mb, dsp_ref[2], dsp_mv[2][2];
    uint8_t direct_same;
    uint8_t *rbsp;
    size_t rbsp_cap;
    m264_stream_t stream;
};

static void set_nzmask(m264 *d, int mbx, int mby);
static void set_mbqp(m264 *d, int mbn, int qp);
static void deblock_rows(m264 *d, int end);
static void deblock_progress(m264 *d, int done);

static int fail(m264 *d, const char *msg, int code) {
    d->err_code = code;
    if (msg) { strncpy(d->err_msg, msg, sizeof(d->err_msg) - 1); d->err_msg[sizeof(d->err_msg) - 1] = 0; }
    return code;
}

static int clip1(int x) { return x < 0 ? 0 : x > 255 ? 255 : x; }
M264_AINLINE int clip_u8(int v) { return M264_LIKELY((unsigned)v <= 255) ? v : (~v >> 31) & 255; }

M264_AINLINE void copy_block(uint8_t *dst, int ds, const uint8_t *src, int ss, int w, int h) {
    int y;
    switch (w) {
    case 16: for (y = 0; y < h; y++, dst += ds, src += ss) memcpy(dst, src, 16); break;
    case 8: for (y = 0; y < h; y++, dst += ds, src += ss) memcpy(dst, src, 8); break;
    case 4: for (y = 0; y < h; y++, dst += ds, src += ss) memcpy(dst, src, 4); break;
    case 2: for (y = 0; y < h; y++, dst += ds, src += ss) memcpy(dst, src, 2); break;
    default: for (y = 0; y < h; y++, dst += ds, src += ss) memcpy(dst, src, (size_t)w); break;
    }
}
static int clip3(int lo, int hi, int x) { return x < lo ? lo : x > hi ? hi : x; }
static int iabs(int x) { return x < 0 ? -x : x; }
static int imax(int a, int b) { return a > b ? a : b; }
static int imin(int a, int b) { return a < b ? a : b; }
static int median3(int a, int b, int c) { return imax(imin(a, b), imin(imax(a, b), c)); }

static inline uint32_t rd_be32(const uint8_t *p) {
#if defined(__GNUC__) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && defined(__ORDER_BIG_ENDIAN__)
    uint32_t v;
    memcpy(&v, p, sizeof v);
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    v = __builtin_bswap32(v);
#elif __BYTE_ORDER__ != __ORDER_BIG_ENDIAN__
#error unsupported byte order
#endif
    return v;
#else
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
#endif
}

static inline int clz32(uint32_t v) {
#if defined(__GNUC__)
    return __builtin_clz(v);
#else
    int n = 0;
    while (!(v & 0x80000000u)) { v <<= 1; n++; }
    return n;
#endif
}

static inline uint32_t br_show32(const br_t *b) {
    const uint8_t *p = b->d + (b->pos >> 3);
    unsigned bit = (unsigned)(b->pos & 7);
    return (rd_be32(p) << bit) | (uint32_t)(p[4] >> (8 - bit));
}

static inline int br_bad(const br_t *b) { return b->err || b->pos > b->nbits + 8; }

static inline uint32_t br_peek(br_t *b, int n) {
    uint32_t v;
    if (M264_UNLIKELY((unsigned)n - 1u > 31u)) { if (n) b->err = 1; return 0; }
    if (M264_UNLIKELY(br_bad(b))) return 0;
    v = br_show32(b);
    return n == 32 ? v : v >> (32 - n);
}

static inline uint32_t br_get(br_t *b, int n) {
    uint32_t v = br_peek(b, n);
    b->pos += n;
    if (b->pos > b->nbits + 8) b->err = 1;
    return v;
}

static inline uint32_t br_get1(br_t *b) {
    uint32_t v = 0;
    if (M264_LIKELY(!br_bad(b))) v = (b->d[b->pos >> 3] >> (7 - (b->pos & 7))) & 1;
    b->pos++;
    if (b->pos > b->nbits + 8) b->err = 1;
    return v;
}

static inline void br_skip(br_t *b, int n) { b->pos += n; }

static uint32_t br_ue_slow(br_t *b) {
    int z = 0;
    while (!br_get1(b)) { z++; if (z > 31 || b->err) { b->err = 1; return 0; } }
    return (1u << z) - 1 + br_get(b, z);
}

static inline uint32_t br_ue(br_t *b) {
    uint32_t v;
    int z;
    if (M264_UNLIKELY(br_bad(b))) return br_ue_slow(b);
    v = br_show32(b);
    if (M264_UNLIKELY(v < 0x10000u)) return br_ue_slow(b);
    z = clz32(v);
    b->pos += 2 * z + 1;
    if (b->pos > b->nbits + 8) b->err = 1;
    return (v >> (31 - 2 * z)) - 1;
}

static int32_t br_se(br_t *b) {
    uint32_t u = br_ue(b);
    return (u & 1) ? (int32_t)((u + 1) >> 1) : -(int32_t)(u >> 1);
}

static const uint8_t alpha_tab[52] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,4,4,5,6,7,8,9,10,12,13,15,17,20,22,25,28,32,36,40,45,50,56,63,71,80,90,101,113,127,144,162,182,203,226,255,255 };
static const uint8_t beta_tab[52] = { 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2,3,3,3,3,4,4,4,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15,16,16,17,17,18,18 };
static const uint8_t tc0_tab[52][3] = {
    {0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,0},{0,0,1},{0,0,1},{0,0,1},{0,0,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,2},{1,1,2},{1,1,2},{1,1,2},{1,2,3},{1,2,3},{2,2,3},{2,2,4},{2,3,4},{2,3,4},{3,3,5},{3,4,6},{3,4,6},{4,5,7},{4,5,8},{4,6,9},{5,7,10},{6,8,11},{6,8,13},{7,10,14},{8,11,16},{9,12,18},{10,13,20},{11,15,23},{13,17,25}
};
static const uint8_t qpc_tab[22] = { 29,30,31,32,32,33,34,34,35,35,36,36,37,37,37,38,38,38,39,39,39,39 };
static const uint8_t zz4[16] = { 0,1,4,8, 5,2,3,6, 9,12,13,10, 7,11,14,15 };
static const uint8_t blk_x[16] = {0,1,0,1, 2,3,2,3, 0,1,0,1, 2,3,2,3};
static const uint8_t blk_y[16] = {0,0,1,1, 0,0,1,1, 2,2,3,3, 2,2,3,3};
static const uint8_t cbp_intra[48] = { 47,31,15,0,23,27,29,30,7,11,13,14,39,43,45,46,16,3,5,10,12,19,21,26,28,35,37,42,44,1,2,4,8,17,18,20,24,6,9,22,25,32,33,34,36,40,38,41 };
static const uint8_t cbp_inter[48] = { 0,16,1,2,4,8,32,3,5,10,12,15,47,7,11,13,14,6,9,31,35,37,42,44,33,34,36,40,39,43,45,46,17,18,20,24,19,21,26,28,23,27,29,30,22,25,38,41 };
static const uint8_t chroma_dc_coeff_token_len[4*5]={
    2, 0, 0, 0,
    6, 1, 0, 0,
    6, 6, 3, 0,
    6, 7, 7, 6,
    6, 8, 8, 7,
};
static const uint8_t chroma_dc_coeff_token_bits[4*5]={
    1, 0, 0, 0,
    7, 1, 0, 0,
    4, 6, 1, 0,
    3, 3, 2, 5,
    2, 3, 2, 0,
};
static const uint8_t coeff_token_len[4][4*17]={
    {
        1, 0, 0, 0,
        6, 2, 0, 0,     8, 6, 3, 0,     9, 8, 7, 5,    10, 9, 8, 6,
        11,10, 9, 7,    13,11,10, 8,    13,13,11, 9,    13,13,13,10,
        14,14,13,11,    14,14,14,13,    15,15,14,14,    15,15,15,14,
        16,15,15,15,    16,16,16,15,    16,16,16,16,    16,16,16,16,
    },
    {
        2, 0, 0, 0,
        6, 2, 0, 0,     6, 5, 3, 0,     7, 6, 6, 4,     8, 6, 6, 4,
        8, 7, 7, 5,     9, 8, 8, 6,    11, 9, 9, 6,    11,11,11, 7,
        12,11,11, 9,    12,12,12,11,    12,12,12,11,    13,13,13,12,
        13,13,13,13,    13,14,13,13,    14,14,14,13,    14,14,14,14,
    },
    {
        4, 0, 0, 0,
        6, 4, 0, 0,     6, 5, 4, 0,     6, 5, 5, 4,     7, 5, 5, 4,
        7, 5, 5, 4,     7, 6, 6, 4,     7, 6, 6, 4,     8, 7, 7, 5,
        8, 8, 7, 6,     9, 8, 8, 7,     9, 9, 8, 8,     9, 9, 9, 8,
        10, 9, 9, 9,    10,10,10,10,    10,10,10,10,    10,10,10,10,
    },
    {
        6, 0, 0, 0,
        6, 6, 0, 0,     6, 6, 6, 0,     6, 6, 6, 6,     6, 6, 6, 6,
        6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
        6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
        6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,     6, 6, 6, 6,
    }
};
static const uint8_t coeff_token_bits[4][4*17]={
    {
        1, 0, 0, 0,
        5, 1, 0, 0,     7, 4, 1, 0,     7, 6, 5, 3,     7, 6, 5, 3,
        7, 6, 5, 4,    15, 6, 5, 4,    11,14, 5, 4,     8,10,13, 4,
        15,14, 9, 4,    11,10,13,12,    15,14, 9,12,    11,10,13, 8,
        15, 1, 9,12,    11,14,13, 8,     7,10, 9,12,     4, 6, 5, 8,
    },
    {
        3, 0, 0, 0,
        11, 2, 0, 0,     7, 7, 3, 0,     7,10, 9, 5,     7, 6, 5, 4,
        4, 6, 5, 6,     7, 6, 5, 8,    15, 6, 5, 4,    11,14,13, 4,
        15,10, 9, 4,    11,14,13,12,     8,10, 9, 8,    15,14,13,12,
        11,10, 9,12,     7,11, 6, 8,     9, 8,10, 1,     7, 6, 5, 4,
    },
    {
        15, 0, 0, 0,
        15,14, 0, 0,    11,15,13, 0,     8,12,14,12,    15,10,11,11,
        11, 8, 9,10,     9,14,13, 9,     8,10, 9, 8,    15,14,13,13,
        11,14,10,12,    15,10,13,12,    11,14, 9,12,     8,10,13, 8,
        13, 7, 9,12,     9,12,11,10,     5, 8, 7, 6,     1, 4, 3, 2,
    },
    {
        3, 0, 0, 0,
        0, 1, 0, 0,     4, 5, 6, 0,     8, 9,10,11,    12,13,14,15,
        16,17,18,19,    20,21,22,23,    24,25,26,27,    28,29,30,31,
        32,33,34,35,    36,37,38,39,    40,41,42,43,    44,45,46,47,
        48,49,50,51,    52,53,54,55,    56,57,58,59,    60,61,62,63,
    }
};
static const uint8_t total_zeros_len[16][16]= {
    {1,3,3,4,4,5,5,6,6,7,7,8,8,9,9,9},
    {3,3,3,3,3,4,4,4,4,5,5,6,6,6,6},
    {4,3,3,3,4,4,3,3,4,5,5,6,5,6},
    {5,3,4,4,3,3,3,4,3,4,5,5,5},
    {4,4,4,3,3,3,3,3,4,5,4,5},
    {6,5,3,3,3,3,3,3,4,3,6},
    {6,5,3,3,3,2,3,4,3,6},
    {6,4,5,3,2,2,3,3,6},
    {6,6,4,2,2,3,2,5},
    {5,5,3,2,2,2,4},
    {4,4,3,3,1,3},
    {4,4,2,1,3},
    {3,3,1,2},
    {2,2,1},
    {1,1},
};
static const uint8_t total_zeros_bits[16][16]= {
    {1,3,2,3,2,3,2,3,2,3,2,3,2,3,2,1},
    {7,6,5,4,3,5,4,3,2,3,2,3,2,1,0},
    {5,7,6,5,4,3,4,3,2,3,2,1,1,0},
    {3,7,5,4,6,5,4,3,3,2,2,1,0},
    {5,4,3,7,6,5,4,3,2,1,1,0},
    {1,1,7,6,5,4,3,2,1,1,0},
    {1,1,5,4,3,3,2,1,1,0},
    {1,1,1,3,3,2,2,1,0},
    {1,0,1,3,2,1,1,1},
    {1,0,1,3,2,1,1},
    {0,1,1,2,1,3},
    {0,1,1,1,1},
    {0,1,1,1},
    {0,1,1},
    {0,1},
};
static const uint8_t chroma_dc_total_zeros_len[3][4]= {
    { 1, 2, 3, 3,},
    { 1, 2, 2, 0,},
    { 1, 1, 0, 0,},
};
static const uint8_t chroma_dc_total_zeros_bits[3][4]= {
    { 1, 1, 1, 0,},
    { 1, 1, 0, 0,},
    { 1, 0, 0, 0,},
};
static const uint8_t run_len[7][16]={
    {1,1},
    {1,2,2},
    {2,2,2,2},
    {2,2,2,3,3},
    {2,2,3,3,3,3},
    {2,3,3,3,3,3,3},
    {3,3,3,3,3,3,3,4,5,6,7,8,9,10,11},
};
static const uint8_t run_bits[7][16]={
    {1,0},
    {1,1,0},
    {3,2,1,0},
    {3,2,1,1,0},
    {3,2,3,2,1,0},
    {3,0,1,3,2,5,4},
    {7,6,5,4,3,2,1,1,1,1,1,1,1,1,1},
};

static int more_data(const br_t *b) { return b->pos < b->nbits; }

static const uint8_t zz8[64] = {
    0, 1, 8,16, 9, 2, 3,10, 17,24,32,25,18,11, 4, 5, 12,19,26,33,40,48,41,34, 27,20,13, 6, 7,14,21,28,
    35,42,49,56,57,50,43,36, 29,22,15,23,30,37,44,51, 58,59,52,45,38,31,39,46, 53,60,61,54,47,55,62,63 };
    static const uint8_t nA4[6][3] = {{10,16,13},{11,18,14},{13,20,16},{14,23,18},{16,25,20},{18,29,23}};
    static const uint8_t nA8[6][6] = {{20,18,32,19,25,24},{22,19,35,21,28,26},{26,23,42,24,33,31},{28,25,45,26,35,33},{32,28,51,30,40,38},{36,32,58,34,46,43}};
    static const uint8_t def4[2][16] = { { 6,13,20,28,13,20,28,32,20,28,32,37,28,32,37,42 }, { 10,14,20,24,14,20,24,27,20,24,27,30,24,27,30,34 } };
    static const uint8_t def8[2][64] = {
        { 6,10,13,16,18,23,25,27, 10,11,16,18,23,25,27,29, 13,16,18,23,25,27,29,31, 16,18,23,25,27,29,31,33,
            18,23,25,27,29,31,33,36, 23,25,27,29,31,33,36,38, 25,27,29,31,33,36,38,40, 27,29,31,33,36,38,40,42 },
            { 9,13,15,17,19,21,22,24, 13,13,17,19,21,22,24,25, 15,17,19,21,22,24,25,27, 17,19,21,22,24,25,27,28,
                19,21,22,24,25,27,28,30, 21,22,24,25,27,28,30,32, 22,24,25,27,28,30,32,33, 24,25,27,28,30,32,33,35 } };

                static void scaling_list(br_t *b, uint8_t *list, int n, const uint8_t *zz, uint8_t *state) {
                    int last = 8, next = 8, j, use_def = 0;
                    for (j = 0; j < n; j++) {
                        if (next) { next = (last + br_se(b) + 256) & 255; use_def = (j == 0 && next == 0); }
                        list[zz[j]] = (uint8_t)(next ? next : last);
                        last = list[zz[j]];
                    }
                    *state = (uint8_t)(use_def ? 2 : 1);
                }

                static int cls8(int x, int y) {
                    if (!(x & 3) && !(y & 3)) return 0;
                    if ((x & 1) && (y & 1)) return 1;
                    if ((x & 3) == 2 && (y & 3) == 2) return 2;
                    if ((!(x & 3) && (y & 1)) || ((x & 1) && !(y & 3))) return 3;
                    if ((!(x & 3) && (y & 3) == 2) || ((x & 3) == 2 && !(y & 3))) return 4;
                    return 5;
                }

                static void build_dequant(m264 *d, const sps_t *s, const pps_t *p) {
                    uint8_t s4[6][16], s8[2][64], l4[6][16], l8[2][64]; int i, q, k;
                    for (i = 0; i < 6; i++) {
                        if (!s->sl_present) memset(s4[i], 16, 16);
                        else if (s->sl_state[i] == 1) memcpy(s4[i], s->sl4[i], 16);
                        else if (s->sl_state[i] == 2 || i == 0 || i == 3) memcpy(s4[i], def4[i >= 3], 16);
                        else memcpy(s4[i], s4[i - 1], 16);
                    }
                    for (i = 0; i < 2; i++) {
                        if (!s->sl_present) memset(s8[i], 16, 64);
                        else if (s->sl_state[6 + i] == 1) memcpy(s8[i], s->sl8[i], 64);
                        else memcpy(s8[i], def8[i], 64);
                    }
                    if (!p->sl_present) { memcpy(l4, s4, sizeof l4); memcpy(l8, s8, sizeof l8); }
                    else {
                        for (i = 0; i < 6; i++) {
                            if (p->sl_state[i] == 1) memcpy(l4[i], p->sl4[i], 16);
                            else if (p->sl_state[i] == 2) memcpy(l4[i], def4[i >= 3], 16);
                            else if (i == 0 || i == 3) memcpy(l4[i], s->sl_present ? s4[i] : def4[i >= 3], 16);
                            else memcpy(l4[i], l4[i - 1], 16);
                        }
                        for (i = 0; i < 2; i++) {
                            int st = p->t8x8 ? p->sl_state[6 + i] : 0;
                            if (st == 1) memcpy(l8[i], p->sl8[i], 64);
                            else if (st == 2) memcpy(l8[i], def8[i], 64);
                            else memcpy(l8[i], s->sl_present ? s8[i] : def8[i], 64);
                        }
                    }
                    for (i = 0; i < 6; i++) for (q = 0; q < 52; q++) for (k = 0; k < 16; k++) {
                        int x = k & 3, y = k >> 2, c = (!(x & 1) && !(y & 1)) ? 0 : ((x & 1) && (y & 1)) ? 1 : 2;
                        d->dq4[i][q][k] = (int32_t)(nA4[q % 6][c] * l4[i][k]) << (q / 6);
                    }
                    for (i = 0; i < 2; i++) for (q = 0; q < 52; q++) for (k = 0; k < 64; k++)
                        d->dq8[i][q][k] = (int32_t)(nA8[q % 6][cls8(k & 7, k >> 3)] * l8[i][k]) << (q / 6);
                }

                static void dc_add8(uint8_t *dst, int st, int dc) {
                    int v = (dc + 32) >> 6, y;
                    if (!v) return;
#if defined(__SSE2__)
                    if (v > 0) {
                        __m128i add = _mm_set1_epi8((char)(v > 255 ? 255 : v));
                        for (y = 0; y < 8; y++)
                            _mm_storel_epi64((__m128i *)(dst + (size_t)y * st),
                                             _mm_adds_epu8(_mm_loadl_epi64((const __m128i *)(dst + (size_t)y * st)), add));
                    } else {
                        __m128i sub = _mm_set1_epi8((char)(-v > 255 ? 255 : -v));
                        for (y = 0; y < 8; y++)
                            _mm_storel_epi64((__m128i *)(dst + (size_t)y * st),
                                             _mm_subs_epu8(_mm_loadl_epi64((const __m128i *)(dst + (size_t)y * st)), sub));
                    }
#else
                    for (y = 0; y < 8; y++) {
                        uint8_t *p = dst + (size_t)y * st;
                        p[0] = (uint8_t)clip_u8(p[0] + v); p[1] = (uint8_t)clip_u8(p[1] + v);
                        p[2] = (uint8_t)clip_u8(p[2] + v); p[3] = (uint8_t)clip_u8(p[3] + v);
                        p[4] = (uint8_t)clip_u8(p[4] + v); p[5] = (uint8_t)clip_u8(p[5] + v);
                        p[6] = (uint8_t)clip_u8(p[6] + v); p[7] = (uint8_t)clip_u8(p[7] + v);
                    }
#endif
                }

                static void idct8_add(uint8_t *dst, int st, const int *c) {
#if defined(__SSE2__)
                    int i, half;
                    int32_t t[64];
                    const __m128i c32 = _mm_set1_epi32(32), zero = _mm_setzero_si128();
                    for (i = 0; i < 8; i++) {
                        const int *r = c + i * 8; int *o = t + i * 8;
                        int a0 = r[0] + r[4], a1 = -r[3] + r[5] - r[7] - (r[7] >> 1), a2 = r[0] - r[4], a3 = r[1] + r[7] - r[3] - (r[3] >> 1);
                        int a4 = (r[2] >> 1) - r[6], a5 = -r[1] + r[7] + r[5] + (r[5] >> 1), a6 = r[2] + (r[6] >> 1), a7 = r[3] + r[5] + r[1] + (r[1] >> 1);
                        int b0 = a0 + a6, b1 = a1 + (a7 >> 2), b2 = a2 + a4, b3 = a3 + (a5 >> 2), b4 = a2 - a4, b5 = (a3 >> 2) - a5, b6 = a0 - a6, b7 = a7 - (a1 >> 2);
                        o[0] = b0 + b7; o[1] = b2 + b5; o[2] = b4 + b3; o[3] = b6 + b1; o[4] = b6 - b1; o[5] = b4 - b3; o[6] = b2 - b5; o[7] = b0 - b7;
                    }
                    for (half = 0; half < 8; half += 4) {
                        __m128i r0 = _mm_loadu_si128((const __m128i *)(t + half));
                        __m128i r1 = _mm_loadu_si128((const __m128i *)(t + 8 + half));
                        __m128i r2 = _mm_loadu_si128((const __m128i *)(t + 16 + half));
                        __m128i r3 = _mm_loadu_si128((const __m128i *)(t + 24 + half));
                        __m128i r4 = _mm_loadu_si128((const __m128i *)(t + 32 + half));
                        __m128i r5 = _mm_loadu_si128((const __m128i *)(t + 40 + half));
                        __m128i r6 = _mm_loadu_si128((const __m128i *)(t + 48 + half));
                        __m128i r7 = _mm_loadu_si128((const __m128i *)(t + 56 + half));
                        __m128i a0 = _mm_add_epi32(r0, r4), a2 = _mm_sub_epi32(r0, r4);
                        __m128i a1 = _mm_sub_epi32(_mm_sub_epi32(r5, r3), _mm_add_epi32(r7, _mm_srai_epi32(r7, 1)));
                        __m128i a3 = _mm_sub_epi32(_mm_add_epi32(r1, r7), _mm_add_epi32(r3, _mm_srai_epi32(r3, 1)));
                        __m128i a4 = _mm_sub_epi32(_mm_srai_epi32(r2, 1), r6);
                        __m128i a5 = _mm_add_epi32(_mm_sub_epi32(r7, r1), _mm_add_epi32(r5, _mm_srai_epi32(r5, 1)));
                        __m128i a6 = _mm_add_epi32(r2, _mm_srai_epi32(r6, 1));
                        __m128i a7 = _mm_add_epi32(_mm_add_epi32(r3, r5), _mm_add_epi32(r1, _mm_srai_epi32(r1, 1)));
                        __m128i b0 = _mm_add_epi32(a0, a6), b6 = _mm_sub_epi32(a0, a6);
                        __m128i b1 = _mm_add_epi32(a1, _mm_srai_epi32(a7, 2)), b7 = _mm_sub_epi32(a7, _mm_srai_epi32(a1, 2));
                        __m128i b2 = _mm_add_epi32(a2, a4), b4 = _mm_sub_epi32(a2, a4);
                        __m128i b3 = _mm_add_epi32(a3, _mm_srai_epi32(a5, 2)), b5 = _mm_sub_epi32(_mm_srai_epi32(a3, 2), a5);
                        __m128i out[8];
                        out[0] = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(b0, b7), c32), 6);
                        out[1] = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(b2, b5), c32), 6);
                        out[2] = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(b4, b3), c32), 6);
                        out[3] = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(b6, b1), c32), 6);
                        out[4] = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(b6, b1), c32), 6);
                        out[5] = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(b4, b3), c32), 6);
                        out[6] = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(b2, b5), c32), 6);
                        out[7] = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(b0, b7), c32), 6);
                        for (i = 0; i < 8; i++) {
                            uint8_t *p = dst + (size_t)i * st + half;
                            uint32_t cur;
                            __m128i px, sum;
                            memcpy(&cur, p, sizeof cur);
                            px = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int)cur), zero), zero);
                            sum = _mm_add_epi32(px, out[i]);
                            sum = _mm_packus_epi16(_mm_packs_epi32(sum, zero), zero);
                            cur = (uint32_t)_mm_cvtsi128_si32(sum);
                            memcpy(p, &cur, sizeof cur);
                        }
                    }
#else
                    int i, t[64];
                    for (i = 0; i < 8; i++) {
                        const int *r = c + i * 8; int *o = t + i * 8;
                        int a0 = r[0] + r[4], a1 = -r[3] + r[5] - r[7] - (r[7] >> 1), a2 = r[0] - r[4], a3 = r[1] + r[7] - r[3] - (r[3] >> 1);
                        int a4 = (r[2] >> 1) - r[6], a5 = -r[1] + r[7] + r[5] + (r[5] >> 1), a6 = r[2] + (r[6] >> 1), a7 = r[3] + r[5] + r[1] + (r[1] >> 1);
                        int b0 = a0 + a6, b1 = a1 + (a7 >> 2), b2 = a2 + a4, b3 = a3 + (a5 >> 2), b4 = a2 - a4, b5 = (a3 >> 2) - a5, b6 = a0 - a6, b7 = a7 - (a1 >> 2);
                        o[0] = b0 + b7; o[1] = b2 + b5; o[2] = b4 + b3; o[3] = b6 + b1; o[4] = b6 - b1; o[5] = b4 - b3; o[6] = b2 - b5; o[7] = b0 - b7;
                    }
                    for (i = 0; i < 8; i++) {
                        const int *r = t + i; uint8_t *p = dst + i;
                        int a0 = r[0] + r[32], a1 = -r[24] + r[40] - r[56] - (r[56] >> 1), a2 = r[0] - r[32], a3 = r[8] + r[56] - r[24] - (r[24] >> 1);
                        int a4 = (r[16] >> 1) - r[48], a5 = -r[8] + r[56] + r[40] + (r[40] >> 1), a6 = r[16] + (r[48] >> 1), a7 = r[24] + r[40] + r[8] + (r[8] >> 1);
                        int b0 = a0 + a6, b1 = a1 + (a7 >> 2), b2 = a2 + a4, b3 = a3 + (a5 >> 2), b4 = a2 - a4, b5 = (a3 >> 2) - a5, b6 = a0 - a6, b7 = a7 - (a1 >> 2);
                        p[0] = (uint8_t)clip_u8(p[0] + ((b0 + b7 + 32) >> 6));      p[st] = (uint8_t)clip_u8(p[st] + ((b2 + b5 + 32) >> 6));
                        p[2 * st] = (uint8_t)clip_u8(p[2 * st] + ((b4 + b3 + 32) >> 6)); p[3 * st] = (uint8_t)clip_u8(p[3 * st] + ((b6 + b1 + 32) >> 6));
                        p[4 * st] = (uint8_t)clip_u8(p[4 * st] + ((b6 - b1 + 32) >> 6)); p[5 * st] = (uint8_t)clip_u8(p[5 * st] + ((b4 - b3 + 32) >> 6));
                        p[6 * st] = (uint8_t)clip_u8(p[6 * st] + ((b2 - b5 + 32) >> 6)); p[7 * st] = (uint8_t)clip_u8(p[7 * st] + ((b0 - b7 + 32) >> 6));
                    }
#endif
                }

                static void ipred8(uint8_t *dst, int st, int mode, int aL, int aT, int aTL, int aTR) {
                    int lin[25], f[25], x, y, i;
                    memset(lin, 0, sizeof lin);
                    if (aL) for (y = 0; y < 8; y++) lin[7 - y] = dst[y * st - 1];
                    if (aTL) lin[8] = dst[-st - 1];
                    if (aT) {
                        for (x = 0; x < 8; x++) lin[9 + x] = dst[-st + x];
                        for (x = 8; x < 16; x++) lin[9 + x] = aTR ? dst[-st + x] : lin[16];
                    }
                    memcpy(f, lin, sizeof lin);
                    #define PT(i) f[9 + (i)]
                    #define PL(i) f[7 - (i)]
                    if (aT) {
                        f[9] = aTL ? (lin[8] + 2 * lin[9] + lin[10] + 2) >> 2 : (3 * lin[9] + lin[10] + 2) >> 2;
                        for (x = 1; x < 15; x++) f[9 + x] = (lin[8 + x] + 2 * lin[9 + x] + lin[10 + x] + 2) >> 2;
                        f[24] = (lin[23] + 3 * lin[24] + 2) >> 2;
                    }
                    if (aL) {
                        f[7] = aTL ? (lin[8] + 2 * lin[7] + lin[6] + 2) >> 2 : (3 * lin[7] + lin[6] + 2) >> 2;
                        for (y = 1; y < 7; y++) f[7 - y] = (lin[8 - y] + 2 * lin[7 - y] + lin[6 - y] + 2) >> 2;
                        f[0] = (lin[1] + 3 * lin[0] + 2) >> 2;
                    }
                    if (aTL) {
                        if (aT && aL) f[8] = (lin[9] + 2 * lin[8] + lin[7] + 2) >> 2;
                        else if (aT) f[8] = (3 * lin[8] + lin[9] + 2) >> 2;
                        else if (aL) f[8] = (3 * lin[8] + lin[7] + 2) >> 2;
                    }
                    switch (mode) {
                        case 0: {
                            uint8_t top[8];
                            for (x = 0; x < 8; x++) top[x] = (uint8_t)PT(x);
                            for (y = 0; y < 8; y++) memcpy(dst + (size_t)y * st, top, 8);
                            break;
                        }
                        case 1:
                            for (y = 0; y < 8; y++) memset(dst + (size_t)y * st, PL(y), 8);
                            break;
                        case 2: {
                            int sm = 0, v;
                            if (aL && aT) { for (i = 0; i < 8; i++) sm += PT(i) + PL(i); v = (sm + 8) >> 4; }
                            else if (aL) { for (i = 0; i < 8; i++) sm += PL(i); v = (sm + 4) >> 3; }
                            else if (aT) { for (i = 0; i < 8; i++) sm += PT(i); v = (sm + 4) >> 3; }
                            else v = 128;
                            for (y = 0; y < 8; y++) memset(dst + (size_t)y * st, v, 8);
                            break;
                        }
                        case 3:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++)
                                dst[y * st + x] = (uint8_t)((x == 7 && y == 7)
                                    ? (PT(14) + 3 * PT(15) + 2) >> 2
                                    : (PT(x + y) + 2 * PT(x + y + 1) + PT(x + y + 2) + 2) >> 2);
                            break;
                        case 4:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++) {
                                int v;
                                if (x > y) v = (PT(x - y - 2) + 2 * PT(x - y - 1) + PT(x - y) + 2) >> 2;
                                else if (x < y) v = (PL(y - x - 2) + 2 * PL(y - x - 1) + PL(y - x) + 2) >> 2;
                                else v = (PT(0) + 2 * f[8] + PL(0) + 2) >> 2;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                        case 5:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++) {
                                int z = 2 * x - y, h = y >> 1, v;
                                if (z >= 0) v = (z & 1) ? (PT(x - h - 2) + 2 * PT(x - h - 1) + PT(x - h) + 2) >> 2 : (PT(x - h - 1) + PT(x - h) + 1) >> 1;
                                else if (z == -1) v = (PL(0) + 2 * f[8] + PT(0) + 2) >> 2;
                                else v = (PL(y - 2 * x - 1) + 2 * PL(y - 2 * x - 2) + PL(y - 2 * x - 3) + 2) >> 2;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                        case 6:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++) {
                                int z = 2 * y - x, h = x >> 1, v;
                                if (z >= 0) v = (z & 1) ? (PL(y - h - 2) + 2 * PL(y - h - 1) + PL(y - h) + 2) >> 2 : (PL(y - h - 1) + PL(y - h) + 1) >> 1;
                                else if (z == -1) v = (PL(0) + 2 * f[8] + PT(0) + 2) >> 2;
                                else v = (PT(x - 2 * y - 1) + 2 * PT(x - 2 * y - 2) + PT(x - 2 * y - 3) + 2) >> 2;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                        case 7:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++) {
                                int h = y >> 1;
                                dst[y * st + x] = (uint8_t)((y & 1)
                                    ? (PT(x + h) + 2 * PT(x + h + 1) + PT(x + h + 2) + 2) >> 2
                                    : (PT(x + h) + PT(x + h + 1) + 1) >> 1);
                            }
                            break;
                        default:
                            for (y = 0; y < 8; y++) for (x = 0; x < 8; x++) {
                                int z = x + 2 * y, h = x >> 1, v;
                                if (z > 13) v = PL(7);
                                else if (z == 13) v = (PL(6) + 3 * PL(7) + 2) >> 2;
                                else if (z & 1) v = (PL(y + h) + 2 * PL(y + h + 1) + PL(y + h + 2) + 2) >> 2;
                                else v = (PL(y + h) + PL(y + h + 1) + 1) >> 1;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                    }
                    #undef PT
                    #undef PL
                }

static void parse_hrd(br_t *b) {
    uint32_t n = br_ue(b), i;
    br_get(b, 8);
    if (n > 31) { b->err = 1; return; }
    for (i = 0; i <= n; i++) { br_ue(b); br_ue(b); br_get1(b); }
    br_get(b, 20);
}

static void parse_vui(br_t *b, sps_t *s) {
    int nal_hrd, vcl_hrd;
    s->vui_reorder = s->vui_maxdec = -1;
    s->vui_matrix_coeffs = s->vui_full_range = -1;
    if (br_get1(b) && br_get(b, 8) == 255) br_get(b, 32);
    if (br_get1(b)) br_get1(b);
    if (br_get1(b)) {
        br_get(b, 3);
        s->vui_full_range = (int)br_get1(b);
        if (br_get1(b)) {
            br_get(b, 8);
            br_get(b, 8);
            s->vui_matrix_coeffs = (int)br_get(b, 8);
        }
    }
    if (br_get1(b)) { br_ue(b); br_ue(b); }
    if (br_get1(b)) { br_get(b, 32); br_get(b, 32); br_get1(b); }
    nal_hrd = (int)br_get1(b); if (nal_hrd) parse_hrd(b);
    vcl_hrd = (int)br_get1(b); if (vcl_hrd) parse_hrd(b);
    if (nal_hrd || vcl_hrd) br_get1(b);
    br_get1(b);
    if (br_get1(b)) {
        uint32_t reorder, maxdec;
        br_get1(b); br_ue(b); br_ue(b); br_ue(b); br_ue(b);
        reorder = br_ue(b); maxdec = br_ue(b);
        if (!b->err && reorder <= 16 && maxdec <= 16 && reorder <= maxdec) {
            s->vui_reorder = (int)reorder; s->vui_maxdec = (int)maxdec;
        }
    }
}

static int max_dpb_mbs(int level, int cset3, int profile) {
    switch (level) {
    case 9: case 10: return 396;
    case 11: return (cset3 && (profile == 66 || profile == 77 || profile == 88)) ? 396 : 900;
    case 12: case 13: case 20: return 2376;
    case 21: return 4752;
    case 22: case 30: return 8100;
    case 31: return 18000;
    case 32: return 20480;
    case 40: case 41: return 32768;
    case 42: return 34816;
    case 50: return 110400;
    case 51: case 52: return 184320;
    default: return level >= 60 ? 696320 : 184320;
    }
}

static int parse_sps(m264 *d, br_t *b) {
    sps_t s; int i, n, id, prof, cflags;
    memset(&s, 0, sizeof s);
    prof = (int)br_get(b, 8); cflags = (int)br_get(b, 8); s.level = (int)br_get(b, 8);
    s.cset3 = (cflags >> 4) & 1;
    id = (int)br_ue(b);
    if (id > 31 || b->err) return fail(d, "bad SPS id", M264_ERROR);
    s.profile = prof; s.id = id;
    if (prof == 100 || prof == 110 || prof == 122 || prof == 244 || prof == 44 || prof == 83 ||
        prof == 86 || prof == 118 || prof == 128 || prof == 138 || prof == 139 || prof == 134 || prof == 135) {
        int cf = (int)br_ue(b);
        if (cf == 3) br_get1(b);
        if (cf != 1) return fail(d, "only 4:2:0 supported", M264_UNSUPPORTED);
        if (br_ue(b) || br_ue(b)) return fail(d, "only 8 bit supported", M264_UNSUPPORTED);
        if (br_get1(b)) return fail(d, "lossless not supported", M264_UNSUPPORTED);
        s.sl_present = (int)br_get1(b);
        if (s.sl_present) for (i = 0; i < 8; i++) {
            if (br_get1(b)) { if (i < 6) scaling_list(b, s.sl4[i], 16, zz4, &s.sl_state[i]); else scaling_list(b, s.sl8[i - 6], 64, zz8, &s.sl_state[i]); }
        }
    }
    s.log2_max_fn = (int)br_ue(b) + 4;
    s.poc_type = (int)br_ue(b);
    if (s.poc_type == 0) s.log2_max_poc = (int)br_ue(b) + 4;
    else if (s.poc_type == 1) {
        s.delta_poc_always_zero = (int)br_get1(b);
        s.off_non_ref = br_se(b); s.off_top_bot = br_se(b);
        n = (int)br_ue(b); if (n > 255 || b->err) return fail(d, "bad SPS", M264_ERROR);
        s.n_cycle = n;
        for (i = 0; i < n; i++) s.off_ref[i] = br_se(b);
    } else if (s.poc_type != 2) return fail(d, "bad POC type", M264_ERROR);
    s.max_refs = (int)br_ue(b);
    s.gaps = (int)br_get1(b);
    s.mbw = (int)br_ue(b) + 1; s.mbh = (int)br_ue(b) + 1;
    if (!br_get1(b)) return fail(d, "interlaced unsupported", M264_UNSUPPORTED);
    s.direct8x8 = (int)br_get1(b);
    if (br_get1(b)) { for (i = 0; i < 4; i++) s.crop[i] = (int)br_ue(b) * 2; }
    if (b->err || s.mbw > 1024 || s.mbh > 1024 || s.max_refs > 16 || s.log2_max_fn > 16 || s.log2_max_poc > 16)
        return fail(d, "bad/unsupported SPS", M264_ERROR);
    if (s.crop[0] + s.crop[1] >= s.mbw * 16 || s.crop[2] + s.crop[3] >= s.mbh * 16) memset(s.crop, 0, sizeof s.crop);
    s.vui_reorder = s.vui_maxdec = -1;
    s.vui_matrix_coeffs = s.vui_full_range = -1;
    if (br_get1(b)) parse_vui(b, &s);
    b->err = 0;
    s.valid = 1; d->sps[id] = s; d->stamp++;
    return M264_NONE;
}

static int parse_pps(m264 *d, br_t *b) {
    pps_t p; int id;
    memset(&p, 0, sizeof p);
    id = (int)br_ue(b); p.id = id; p.sps_id = (int)br_ue(b);
    if (id > 255 || p.sps_id > 31 || b->err) return fail(d, "bad PPS id", M264_ERROR);
    p.entropy = (int)br_get1(b);
    p.bottom_poc_present = (int)br_get1(b);
    if (br_ue(b) > 0) return fail(d, "FMO unsupported", M264_UNSUPPORTED);
    p.nref_def[0] = (int)br_ue(b) + 1; p.nref_def[1] = (int)br_ue(b) + 1;
    p.weighted = (int)br_get1(b); p.bipred = (int)br_get(b, 2);
    p.init_qp = 26 + br_se(b); br_se(b);
    p.cqp_off[0] = p.cqp_off[1] = br_se(b);
    p.dbk_ctrl = (int)br_get1(b); p.constrained = (int)br_get1(b); p.redundant = (int)br_get1(b);
    if (more_data(b)) {
        int i;
        p.t8x8 = (int)br_get1(b);
        p.sl_present = (int)br_get1(b);
        if (p.sl_present) for (i = 0; i < 6 + 2 * p.t8x8; i++) {
            if (br_get1(b)) { if (i < 6) scaling_list(b, p.sl4[i], 16, zz4, &p.sl_state[i]); else scaling_list(b, p.sl8[i - 6], 64, zz8, &p.sl_state[i]); }
        }
        p.cqp_off[1] = br_se(b);
    }
    if (b->err || p.nref_def[0] > 32 || p.nref_def[1] > 32 || p.bipred > 2) return fail(d, "bad PPS", M264_ERROR);
    p.valid = 1; d->pps[id] = p; d->stamp++;
    return M264_NONE;
}

static void free_state(m264 *d) {
    int i, l;
    for (i = 0; i < 32; i++) {
        pic_t *p = &d->pool[i];
        free(p->buf);
        for (l = 0; l < 2; l++) { free(p->mv[l]); free(p->ref[l]); free(p->refid[l]); }
        memset(p, 0, sizeof *p);
    }
    for (l = 0; l < 2; l++) { free(d->mvd[l]); d->mvd[l] = 0; d->mv[l] = 0; d->ref[l] = 0; d->refid[l] = 0; }
    free(d->nzy); free(d->nzm); free(d->nzc[0]); free(d->nzc[1]);
    free(d->ipm); free(d->mbslice); free(d->mbintra); free(d->mbqp); free(d->mboa); free(d->mbob); free(d->mbdbk); free(d->mbt8);
    free(d->mbskip); free(d->mbdirect); free(d->mbcbp); free(d->mbdc); free(d->mbcmode); free(d->mbi16pcm);
    free(d->mbuni); free(d->mbqpc[0]); free(d->mbqpc[1]); d->mbuni = d->mbqpc[0] = d->mbqpc[1] = 0;
    d->nzy = 0; d->nzm = 0; d->nzc[0] = d->nzc[1] = 0; d->ipm = 0; d->mbt8 = 0;
    d->mbslice = 0; d->mbintra = 0; d->mbqp = d->mboa = d->mbob = 0; d->mbdbk = 0;
    d->mbskip = d->mbdirect = d->mbcbp = d->mbdc = d->mbcmode = d->mbi16pcm = 0;
    d->nrefs = d->nwait = d->nready = 0; d->cur = d->last_out = 0; d->act.valid = 0; d->key_valid = 0;
}

static int activate(m264 *d, const sps_t *s) {
    int i, l, n4, dpb, lim;
    if (d->act.valid && d->act.mbw == s->mbw && d->act.mbh == s->mbh && d->act.max_refs == s->max_refs &&
        d->act.level == s->level && d->act.vui_reorder == s->vui_reorder && d->act.vui_maxdec == s->vui_maxdec &&
        d->act.poc_type == s->poc_type && d->act.profile == s->profile) {
        d->act = *s; return M264_NONE;
    }
    free_state(d);
    d->act = *s;
    d->mbw = s->mbw; d->mbh = s->mbh; d->nmb = d->mbw * d->mbh;
    d->w = d->mbw * 16; d->h = d->mbh * 16; d->cw = d->w / 2; d->w4 = d->mbw * 4;
    n4 = d->nmb * 16;
    dpb = max_dpb_mbs(s->level, s->cset3, s->profile) / d->nmb;
    dpb = clip3(1, 16, dpb);
    if (s->vui_maxdec >= 0) dpb = s->vui_maxdec;
    dpb = imax(imax(dpb, s->max_refs), 1);
    d->dpb_size = dpb;
    if (s->vui_reorder >= 0) lim = imin(s->vui_reorder, dpb);
    else if (s->profile == 66 || s->poc_type == 2) lim = 0;
    else lim = -1;
    d->reorder_lim = lim;
    d->npool = imin(dpb + 4, 32);
    for (l = 0; l < 2; l++) d->mvd[l] = (uint8_t *)calloc((size_t)n4 * 2, 1);
    d->nzy = (uint8_t *)calloc((size_t)n4, 1);
    d->nzm = (uint16_t *)calloc((size_t)d->nmb, sizeof(uint16_t));
    d->nzc[0] = (uint8_t *)calloc((size_t)d->nmb * 4, 1);
    d->nzc[1] = (uint8_t *)calloc((size_t)d->nmb * 4, 1);
    d->ipm = (int8_t *)calloc((size_t)n4, 1);
    d->mbslice = (int *)calloc((size_t)d->nmb, sizeof(int));
    d->mbintra = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbqp = (int8_t *)calloc((size_t)d->nmb, 1);
    d->mboa = (int8_t *)calloc((size_t)d->nmb, 1);
    d->mbob = (int8_t *)calloc((size_t)d->nmb, 1);
    d->mbdbk = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbt8 = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbskip = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbdirect = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbcbp = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbdc = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbcmode = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbi16pcm = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbuni = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbqpc[0] = (uint8_t *)calloc((size_t)d->nmb, 1);
    d->mbqpc[1] = (uint8_t *)calloc((size_t)d->nmb, 1);
    for (i = 0; i < d->npool; i++) {
        pic_t *p = &d->pool[i];
        p->buf = (uint8_t *)calloc((size_t)d->w * d->h * 3 / 2, 1);
        p->p[0] = p->buf;
        p->p[1] = p->buf ? p->buf + (size_t)d->w * d->h : 0;
        p->p[2] = p->p[1] ? p->p[1] + (size_t)d->cw * (d->h / 2) : 0;
        for (l = 0; l < 2; l++) {
            p->mv[l] = (int16_t *)calloc((size_t)n4 * 2, sizeof(int16_t));
            p->ref[l] = (int8_t *)calloc((size_t)n4, 1);
            p->refid[l] = (int32_t *)calloc((size_t)n4, sizeof(int32_t));
            if (!p->mv[l] || !p->ref[l] || !p->refid[l]) { free_state(d); return fail(d, "out of memory", M264_ERROR); }
        }
        if (!p->buf) { free_state(d); return fail(d, "out of memory", M264_ERROR); }
    }
    if (!d->mvd[0] || !d->mvd[1] || !d->nzy || !d->nzm || !d->nzc[0] || !d->nzc[1] || !d->ipm || !d->mbslice ||
        !d->mbintra || !d->mbqp || !d->mboa || !d->mbob || !d->mbdbk || !d->mbt8 || !d->mbskip ||
        !d->mbdirect || !d->mbcbp || !d->mbdc || !d->mbcmode || !d->mbi16pcm || !d->mbuni || !d->mbqpc[0] || !d->mbqpc[1]) {
        free_state(d); return fail(d, "out of memory", M264_ERROR);
    }
    return M264_NONE;
}

static int parse_slice_header(m264 *d, br_t *b, int nal_type, int ref_idc, sl_t *s) {
    int pps_id, st, i, j, l, nl;
    const pps_t *p; const sps_t *sp;
    memset(s, 0, sizeof *s);
    s->first_mb = (int)br_ue(b);
    st = (int)br_ue(b);
    if (st > 9) return fail(d, "bad slice type", M264_ERROR);
    s->type = st % 5;
    pps_id = (int)br_ue(b);
    if (b->err || pps_id > 255 || !d->pps[pps_id].valid) return fail(d, "slice refers to missing PPS", M264_ERROR);
    p = &d->pps[pps_id]; s->pps = (pps_t *)p;
    if (!d->sps[p->sps_id].valid) return fail(d, "slice refers to missing SPS", M264_ERROR);
    sp = &d->sps[p->sps_id];
    s->idr = (nal_type == 5); s->ref_idc = ref_idc;
    if (s->type == 3 || s->type == 4) return fail(d, "SP/SI slices unsupported", M264_UNSUPPORTED);
    if (s->idr || !d->act.valid) {
        int r = activate(d, sp); if (r) return r;
    } else if (sp->mbw != d->mbw || sp->mbh != d->mbh) return fail(d, "SPS change without IDR", M264_ERROR);
    else d->act = *sp;
    s->frame_num = (int)br_get(b, sp->log2_max_fn);
    if (s->idr) s->idr_pic_id = (int)br_ue(b);
    if (sp->poc_type == 0) {
        s->poc_lsb = (int)br_get(b, sp->log2_max_poc);
        if (p->bottom_poc_present) s->delta_poc_bottom = br_se(b);
    } else if (sp->poc_type == 1 && !sp->delta_poc_always_zero) {
        s->delta_poc[0] = br_se(b); if (p->bottom_poc_present) s->delta_poc[1] = br_se(b);
    }
    if (p->redundant && br_ue(b) > 0) { s->skip = 1; return M264_NONE; }
    nl = s->type == SL_B ? 2 : 1;
    if (s->type == SL_B) s->direct_spatial = (int)br_get1(b);
    if (s->type != SL_I) {
        s->nref[0] = p->nref_def[0];
        if (s->type == SL_B) s->nref[1] = p->nref_def[1];
        if (br_get1(b)) {
            s->nref[0] = (int)br_ue(b) + 1;
            if (s->type == SL_B) s->nref[1] = (int)br_ue(b) + 1;
        }
        if (s->nref[0] > 16 || s->nref[1] > 16 || b->err) return fail(d, "bad num_ref_idx", M264_ERROR);
        for (l = 0; l < nl; l++) {
            if (br_get1(b)) {
                for (;;) {
                    int idc = (int)br_ue(b);
                    if (idc == 3 || b->err) break;
                    if (idc > 3 || s->n_reord[l] >= 33) return fail(d, "bad reordering", M264_ERROR);
                    s->reord_idc[l][s->n_reord[l]] = idc; s->reord_val[l][s->n_reord[l]++] = (int)br_ue(b);
                }
            }
        }
    }
    if ((s->type == SL_P && p->weighted) || (s->type == SL_B && p->bipred == 1)) {
        uint32_t denom;
        denom = br_ue(b);
        if (denom > 7) return fail(d, "bad prediction weight denominator", M264_ERROR);
        s->luma_denom = (int)denom;
        denom = br_ue(b);
        if (denom > 7) return fail(d, "bad prediction weight denominator", M264_ERROR);
        s->chroma_denom = (int)denom;
        for (l = 0; l < nl; l++) for (i = 0; i < s->nref[l]; i++) {
            for (j = 0; j < 3; j++) s->weight[l][i][j] = (int16_t)(1 << (j == 0 ? s->luma_denom : s->chroma_denom));
            if (br_get1(b)) {
                int weight = br_se(b), offset = br_se(b);
                if (weight < -128 || weight > 127 || offset < -128 || offset > 127)
                    return fail(d, "bad luma prediction weight", M264_ERROR);
                s->weight[l][i][0] = (int16_t)weight; s->offset[l][i][0] = (int16_t)offset;
            }
            if (br_get1(b)) for (j = 1; j < 3; j++) {
                int weight = br_se(b), offset = br_se(b);
                if (weight < -128 || weight > 127 || offset < -128 || offset > 127)
                    return fail(d, "bad chroma prediction weight", M264_ERROR);
                s->weight[l][i][j] = (int16_t)weight; s->offset[l][i][j] = (int16_t)offset;
            }
        }
        if (b->err) return fail(d, "bad prediction weight table", M264_ERROR);
    }
    if (ref_idc) {
        if (s->idr) { br_get1(b); if (br_get1(b)) return fail(d, "long-term refs unsupported", M264_UNSUPPORTED); }
        else if ((s->mmco_adaptive = (int)br_get1(b)) != 0) {
            for (;;) {
                int op = (int)br_ue(b);
                if (op == 0 || b->err) break;
                if (op > 6 || s->n_mmco >= 33) return fail(d, "bad MMCO", M264_ERROR);
                s->mmco_op[s->n_mmco] = op; s->mmco_val[s->n_mmco] = 0;
                if (op == 1) s->mmco_val[s->n_mmco] = (int)br_ue(b);
                else if (op == 4) br_ue(b);
                else if (op == 2 || op == 3 || op == 6) return fail(d, "long-term refs unsupported", M264_UNSUPPORTED);
                s->n_mmco++;
            }
        }
    }
    if (p->entropy && s->type != SL_I) {
        s->cabac_init_idc = (int)br_ue(b);
        if (s->cabac_init_idc > 2) return fail(d, "bad cabac_init_idc", M264_ERROR);
    }
    s->qp = p->init_qp + br_se(b);
    s->dbk_idc = 0;
    if (p->dbk_ctrl) {
        s->dbk_idc = (int)br_ue(b);
        if (s->dbk_idc != 1) { s->offa = br_se(b) * 2; s->offb = br_se(b) * 2; }
    }
    if (p->entropy) while (b->pos & 7) {
        if (!br_get1(b)) return fail(d, "bad CABAC alignment", M264_ERROR);
        if (b->err) break;
    }
    if (b->err || s->qp < 0 || s->qp > 51 || s->first_mb >= sp->mbw * sp->mbh || s->dbk_idc > 2 ||
        s->offa < -12 || s->offa > 12 || s->offb < -12 || s->offb > 12)
        return fail(d, "bad slice header", M264_ERROR);
    return M264_NONE;
}

static void compute_poc(m264 *d, const sl_t *s) {
    const sps_t *sp = &d->act;
    int maxfn = 1 << sp->log2_max_fn, top = 0, bot = 0;
    if (sp->poc_type == 0) {
        int maxlsb = 1 << sp->log2_max_poc, pmsb = s->idr ? 0 : d->prev_poc_msb, plsb = s->idr ? 0 : d->prev_poc_lsb, msb;
        if (s->poc_lsb < plsb && plsb - s->poc_lsb >= maxlsb / 2) msb = pmsb + maxlsb;
        else if (s->poc_lsb > plsb && s->poc_lsb - plsb > maxlsb / 2) msb = pmsb - maxlsb;
        else msb = pmsb;
        d->cur_poc_msb = msb; top = msb + s->poc_lsb; bot = top + s->delta_poc_bottom;
    } else {
        int fno = s->idr ? 0 : (d->prev_fn_num > s->frame_num ? d->prev_fn_offset + maxfn : d->prev_fn_offset);
        d->cur_fn_offset = fno;
        if (sp->poc_type == 1) {
            int abs_fn = sp->n_cycle ? fno + s->frame_num : 0, expected = 0;
            if (!s->ref_idc && abs_fn > 0) abs_fn--;
            if (abs_fn > 0) {
                int cyc = (abs_fn - 1) / sp->n_cycle, in_cyc = (abs_fn - 1) % sp->n_cycle, i, per_cycle = 0;
                for (i = 0; i < sp->n_cycle; i++) per_cycle += sp->off_ref[i];
                expected = cyc * per_cycle;
                for (i = 0; i <= in_cyc; i++) expected += sp->off_ref[i];
            }
            if (!s->ref_idc) expected += sp->off_non_ref;
            top = expected + s->delta_poc[0]; bot = top + sp->off_top_bot + s->delta_poc[1];
        } else {
            int t = s->idr ? 0 : (s->ref_idc ? 2 * (fno + s->frame_num) : 2 * (fno + s->frame_num) - 1);
            top = bot = t;
        }
    }
    d->cur_top = top; d->cur_bot = bot; d->cur_mmco5 = 0;
    d->cur->poc = imin(top, bot);
}

static int pic_is_ref(const m264 *d, const pic_t *p) {
    int i; for (i = 0; i < d->nrefs; i++) if (d->refs[i] == p) return 1;
    return 0;
}

static void bump_one(m264 *d) {
    int i, best = 0; pic_t *p;
    if (!d->nwait) return;
    for (i = 1; i < d->nwait; i++) if (d->waiting[i]->poc < d->waiting[best]->poc) best = i;
    p = d->waiting[best];
    for (i = best; i < d->nwait - 1; i++) d->waiting[i] = d->waiting[i + 1];
    d->nwait--; p->waiting = 0;
    if (d->nready >= 32) {
        d->ready[0]->ready = 0;
        for (i = 0; i < d->nready - 1; i++) d->ready[i] = d->ready[i + 1];
        d->nready--;
    }
    p->ready = 1; d->ready[d->nready++] = p;
}

static void flush_waiting(m264 *d) { while (d->nwait) bump_one(d); }

static void dpb_store(m264 *d, pic_t *p) {
    p->waiting = 1; d->waiting[d->nwait++] = p;
    if (d->reorder_lim >= 0) while (d->nwait > d->reorder_lim) bump_one(d);
    while (d->nwait) {
        int i, used = d->nrefs;
        for (i = 0; i < d->nwait; i++) if (!pic_is_ref(d, d->waiting[i])) used++;
        if (used <= d->dpb_size) break;
        bump_one(d);
    }
}

static int fn_wrap(const m264 *d, const pic_t *p, int cur_fn) {
    return p->fn > cur_fn ? p->fn - (1 << d->act.log2_max_fn) : p->fn;
}

static int build_reflists(m264 *d, sl_t *s) {
    pic_t *init[2][34]; int n = d->nrefs, i, j, k, l, nl, maxfn = 1 << d->act.log2_max_fn;
    if (s->type == SL_I) return M264_NONE;
    if (n == 0) return fail(d, "P/B slice without reference", M264_ERROR);
    nl = s->type == SL_B ? 2 : 1;
    if (s->type == SL_P) {
        for (i = 0; i < n; i++) init[0][i] = d->refs[i];
        for (i = 1; i < n; i++) {
            pic_t *t = init[0][i]; int w = fn_wrap(d, t, s->frame_num);
            for (j = i - 1; j >= 0 && fn_wrap(d, init[0][j], s->frame_num) < w; j--) init[0][j + 1] = init[0][j];
            init[0][j + 1] = t;
        }
    } else {
        pic_t *a[34], *c[34]; int na = 0, nc = 0, cur = d->cur->poc;
        for (i = 0; i < n; i++) { if (d->refs[i]->poc < cur) a[na++] = d->refs[i]; else c[nc++] = d->refs[i]; }
        for (i = 1; i < na; i++) { pic_t *t = a[i]; for (j = i - 1; j >= 0 && a[j]->poc < t->poc; j--) a[j + 1] = a[j]; a[j + 1] = t; }
        for (i = 1; i < nc; i++) { pic_t *t = c[i]; for (j = i - 1; j >= 0 && c[j]->poc > t->poc; j--) c[j + 1] = c[j]; c[j + 1] = t; }
        for (i = 0; i < na; i++) init[0][i] = a[i];
        for (i = 0; i < nc; i++) init[0][na + i] = c[i];
        for (i = 0; i < nc; i++) init[1][i] = c[i];
        for (i = 0; i < na; i++) init[1][nc + i] = a[i];
        if (n > 1) {
            for (i = 0; i < n && init[0][i] == init[1][i]; i++) {}
            if (i == n) { pic_t *t = init[1][0]; init[1][0] = init[1][1]; init[1][1] = t; }
        }
    }
    for (l = 0; l < nl; l++) {
        int pred = s->frame_num;
        for (i = 0; i < s->nref[l]; i++) s->list[l][i] = init[l][i < n ? i : n - 1];
        for (k = 0, i = 0; i < s->n_reord[l]; i++) {
            int idc = s->reord_idc[l][i], diff = s->reord_val[l][i] + 1, num;
            pic_t *found = 0;
            if (idc == 2) return fail(d, "long-term refs unsupported", M264_UNSUPPORTED);
            if (idc == 0) { pred -= diff; if (pred < 0) pred += maxfn; }
            else { pred += diff; if (pred >= maxfn) pred -= maxfn; }
            num = pred > s->frame_num ? pred - maxfn : pred;
            for (j = 0; j < n; j++) if (fn_wrap(d, d->refs[j], s->frame_num) == num) found = d->refs[j];
            if (!found || k >= s->nref[l]) return fail(d, "bad ref reordering", M264_ERROR);
            for (j = s->nref[l]; j > k; j--) s->list[l][j] = s->list[l][j - 1];
            s->list[l][k++] = found;
            for (j = k; j <= s->nref[l]; j++) {
                if (s->list[l][j] == found) { for (; j < s->nref[l]; j++) s->list[l][j] = s->list[l][j + 1]; break; }
            }
        }
    }
    if (s->type == SL_B) {
        int r0, r1;
        for (r0 = 0; r0 < s->nref[0]; r0++) {
            int poc0 = s->list[0][r0]->poc;
            int td = clip3(-128, 127, s->list[1][0]->poc - poc0);
            int tb = clip3(-128, 127, d->cur->poc - poc0);
            if (td == 0) { s->dsf_zero[r0] = 1; s->dsf[r0] = 0; }
            else {
                int tx = (16384 + iabs(td / 2)) / td;
                s->dsf_zero[r0] = 0;
                s->dsf[r0] = (int16_t)clip3(-1024, 1023, (tb * tx + 32) >> 6);
            }
            if (s->pps->bipred == 2) {
                for (r1 = 0; r1 < s->nref[1]; r1++) {
                    int poc1 = s->list[1][r1]->poc;
                    int tdw = clip3(-128, 127, poc1 - poc0);
                    int w0 = 32, w1 = 32;
                    if (tdw != 0) {
                        int tx = (16384 + iabs(tdw / 2)) / tdw;
                        int dsf = clip3(-1024, 1023, (tb * tx + 32) >> 6);
                        if ((dsf >> 2) >= -64 && (dsf >> 2) <= 128) {
                            w0 = 64 - (dsf >> 2);
                            w1 = dsf >> 2;
                        }
                    }
                    s->iw0[r0][r1] = (int16_t)w0;
                    s->iw1[r0][r1] = (int16_t)w1;
                }
            }
        }
    }
    return M264_NONE;
}

static void drop_ref(m264 *d, int idx) {
    int i; for (i = idx; i < d->nrefs - 1; i++) d->refs[i] = d->refs[i + 1];
    d->nrefs--;
}

static void mark_refs(m264 *d, const sl_t *s) {
    pic_t *c = d->cur; int i, maxr = imax(d->act.max_refs, 1);
    if (!s->ref_idc) return;
    if (s->idr) d->nrefs = 0;
    else if (s->mmco_adaptive) {
        for (i = 0; i < s->n_mmco; i++) {
            if (s->mmco_op[i] == 1) {
                int num = s->frame_num - (s->mmco_val[i] + 1), j;
                for (j = 0; j < d->nrefs; j++) if (fn_wrap(d, d->refs[j], s->frame_num) == num) { drop_ref(d, j); break; }
            } else if (s->mmco_op[i] == 5) {
                int t = imin(d->cur_top, d->cur_bot);
                d->nrefs = 0; c->fn = 0; d->cur_mmco5 = 1;
                flush_waiting(d);
                d->cur_top -= t; d->cur_bot -= t; c->poc = imin(d->cur_top, d->cur_bot);
            }
        }
    }
    while (d->nrefs >= maxr) {
        int oldest = 0, j;
        for (j = 1; j < d->nrefs; j++)
            if (fn_wrap(d, d->refs[j], s->frame_num) < fn_wrap(d, d->refs[oldest], s->frame_num)) oldest = j;
        drop_ref(d, oldest);
    }
    d->refs[d->nrefs++] = c;
}

                static void cavlc_lut_init(cavlc_luts *lut) {
                    int t, i, k;
                    memset(lut, 0, sizeof *lut);
                    for (t = 0; t < 4; t++) {
                        for (i = 0; i < 68; i++) {
                            int len = coeff_token_len[t][i];
                            if (len && len <= 9) {
                                int base = coeff_token_bits[t][i] << (9 - len), cnt = 1 << (9 - len);
                                for (k = 0; k < cnt; k++)
                                    lut->coeff_token[t][base + k] = (uint16_t)((len << 8) | i);
                            }
                        }
                    }
                    for (i = 0; i < 20; i++) {
                        int len = chroma_dc_coeff_token_len[i];
                        if (len && len <= 6) {
                            int base = chroma_dc_coeff_token_bits[i] << (6 - len), cnt = 1 << (6 - len);
                            for (k = 0; k < cnt; k++)
                                lut->chroma_dc_token[base + k] = (uint16_t)((len << 8) | i);
                        }
                    }
                    for (t = 0; t < 15; t++) {
                        for (i = 0; i < 16; i++) {
                            int len = total_zeros_len[t][i];
                            if (len && len <= 6) {
                                int base = total_zeros_bits[t][i] << (6 - len), cnt = 1 << (6 - len);
                                for (k = 0; k < cnt; k++)
                                    lut->total_zeros[t][base + k] = (uint16_t)((len << 8) | i);
                            }
                        }
                    }
                    for (t = 0; t < 7; t++) {
                        for (i = 0; i < 16; i++) {
                            int len = run_len[t][i];
                            if (len && len <= 4) {
                                int base = run_bits[t][i] << (4 - len), cnt = 1 << (4 - len);
                                for (k = 0; k < cnt; k++)
                                    lut->run[t][base + k] = (uint16_t)((len << 8) | i);
                            }
                        }
                    }
                }

                static int vlc_get(br_t *b, const uint8_t *len, const uint8_t *bits, int n) {
                    uint32_t v = br_peek(b, 16); int i;
                    for (i = 0; i < n; i++) {
                        if (len[i] && (v >> (16 - len[i])) == bits[i]) { br_skip(b, len[i]); return i; }
                    }
                    b->err = 1;
                    return -1;
                }

                static int cavlc_block_local(m264 *d, br_t *b, int nC, int maxn, int *lev_out, uint8_t *pos_out);

static int cavlc_block(m264 *d, br_t *b, int nC, int maxn, int *lev_out, uint8_t *pos_out) {
    br_t lb = *b;
    int r = cavlc_block_local(d, &lb, nC, maxn, lev_out, pos_out);
    *b = lb;
    return r;
}

M264_AINLINE int cavlc_block_local(m264 *d, br_t *b, int nC, int maxn, int *lev_out, uint8_t *pos_out) {
                    int idx, tc, t1, i, sl, tz = 0, zl, pos;
                    uint32_t v = br_peek(b, 16);
                    if (nC == -1) {
                        uint16_t e = d->cavlc_lut.chroma_dc_token[v >> 10];
                        if (e) { br_skip(b, e >> 8); idx = e & 0xff; }
                        else idx = vlc_get(b, chroma_dc_coeff_token_len, chroma_dc_coeff_token_bits, 20);
                    } else {
                        int ti = nC < 2 ? 0 : nC < 4 ? 1 : nC < 8 ? 2 : 3;
                        uint16_t e = d->cavlc_lut.coeff_token[ti][v >> 7];
                        if (e) { br_skip(b, e >> 8); idx = e & 0xff; }
                        else idx = vlc_get(b, coeff_token_len[ti], coeff_token_bits[ti], 68);
                    }
                    if (idx < 0) return -1;
                    tc = idx >> 2; t1 = idx & 3;
                    if (tc == 0) return 0;
                    if (tc > maxn) return -1;
                    if (t1) {
                        uint32_t ones = br_get(b, t1);
                        for (i = 0; i < t1; i++) lev_out[i] = 1 - 2 * (int)((ones >> (t1 - 1 - i)) & 1);
                    }
                    sl = (tc > 10 && t1 < 3) ? 1 : 0;
                    for (i = t1; i < tc; i++) {
                        int prefix, code, size;
                        uint32_t pv = br_bad(b) ? 0 : br_show32(b);
                        if (M264_UNLIKELY(!pv)) return -1;
                        prefix = clz32(pv);
                        if (prefix > 25) return -1;
                        br_skip(b, prefix + 1);
                        code = imin(15, prefix) << sl;
                        if (sl > 0 || prefix >= 14) {
                            size = (prefix == 14 && sl == 0) ? 4 : (prefix >= 15 ? prefix - 3 : sl);
                            if (size) code += (int)br_get(b, size);
                        }
                        if (prefix >= 15 && sl == 0) code += 15;
                        if (prefix >= 16) code += (1 << (prefix - 3)) - 4096;
                        if (i == t1 && t1 < 3) code += 2;
                        lev_out[i] = (code & 1) ? (-code - 1) >> 1 : (code + 2) >> 1;
                        if (sl == 0) sl = 1;
                        if (iabs(lev_out[i]) > (3 << (sl - 1)) && sl < 6) sl++;
                    }
                    if (tc < maxn) {
                        if (nC == -1) tz = vlc_get(b, chroma_dc_total_zeros_len[tc - 1], chroma_dc_total_zeros_bits[tc - 1], 4);
                        else {
                            uint32_t vz = br_peek(b, 16);
                            uint16_t e = d->cavlc_lut.total_zeros[tc - 1][vz >> 10];
                            if (e) { br_skip(b, e >> 8); tz = e & 0xff; }
                            else tz = vlc_get(b, total_zeros_len[tc - 1], total_zeros_bits[tc - 1], 16);
                        }
                        if (tz < 0) return -1;
                    }
                    if (tc + tz > maxn) return -1;
                    zl = tz; pos = tc + tz - 1;
                    for (i = 0; i < tc; i++) {
                        pos_out[i] = (uint8_t)pos;
                        if (i < tc - 1) {
                            int run = 0;
                            if (zl > 0) {
                                int r = imin(zl, 7) - 1;
                                uint32_t vr = br_peek(b, 16);
                                uint16_t e = d->cavlc_lut.run[r][vr >> 12];
                                if (e) { br_skip(b, e >> 8); run = e & 0xff; }
                                else run = vlc_get(b, run_len[r], run_bits[r], 16);
                                if (run < 0 || run > zl) return -1;
                            }
                            zl -= run; pos -= 1 + run;
                            if (pos < 0) return -1;
                        }
                    }
                    return tc;
                }

                static void dc_add4(uint8_t *dst, int st, int dc) {
                    int v = (dc + 32) >> 6, y;
                    if (!v) return;
#if defined(__SSE2__)
                    if (v > 0) {
                        __m128i add = _mm_set1_epi8((char)(v > 255 ? 255 : v));
                        for (y = 0; y < 4; y++) {
                            uint32_t cur;
                            memcpy(&cur, dst + (size_t)y * st, sizeof cur);
                            cur = (uint32_t)_mm_cvtsi128_si32(_mm_adds_epu8(_mm_cvtsi32_si128((int)cur), add));
                            memcpy(dst + (size_t)y * st, &cur, sizeof cur);
                        }
                    } else {
                        __m128i sub = _mm_set1_epi8((char)(-v > 255 ? 255 : -v));
                        for (y = 0; y < 4; y++) {
                            uint32_t cur;
                            memcpy(&cur, dst + (size_t)y * st, sizeof cur);
                            cur = (uint32_t)_mm_cvtsi128_si32(_mm_subs_epu8(_mm_cvtsi32_si128((int)cur), sub));
                            memcpy(dst + (size_t)y * st, &cur, sizeof cur);
                        }
                    }
#else
                    for (y = 0; y < 4; y++) {
                        uint8_t *p = dst + (size_t)y * st;
                        p[0] = (uint8_t)clip_u8(p[0] + v); p[1] = (uint8_t)clip_u8(p[1] + v);
                        p[2] = (uint8_t)clip_u8(p[2] + v); p[3] = (uint8_t)clip_u8(p[3] + v);
                    }
#endif
                }

                static void idct4_add(uint8_t *dst, int st, const int *c) {
                    int i, t[16];
                    for (i = 0; i < 4; i++) {
                        const int *r = c + i * 4;
                        int e0 = r[0] + r[2], e1 = r[0] - r[2], e2 = (r[1] >> 1) - r[3], e3 = r[1] + (r[3] >> 1);
                        t[i * 4 + 0] = e0 + e3; t[i * 4 + 1] = e1 + e2; t[i * 4 + 2] = e1 - e2; t[i * 4 + 3] = e0 - e3;
                    }
                    for (i = 0; i < 4; i++) {
                        int e0 = t[i] + t[8 + i], e1 = t[i] - t[8 + i], e2 = (t[4 + i] >> 1) - t[12 + i], e3 = t[4 + i] + (t[12 + i] >> 1);
                        uint8_t *p = dst + i;
                        p[0]      = (uint8_t)clip_u8(p[0]      + ((e0 + e3 + 32) >> 6));
                        p[st]     = (uint8_t)clip_u8(p[st]     + ((e1 + e2 + 32) >> 6));
                        p[2 * st] = (uint8_t)clip_u8(p[2 * st] + ((e1 - e2 + 32) >> 6));
                        p[3 * st] = (uint8_t)clip_u8(p[3 * st] + ((e0 - e3 + 32) >> 6));
                    }
                }

                static void luma_dc_inv(int *dc, int qp, int ls) {
                    int i, t[16];
                    for (i = 0; i < 4; i++) {
                        int *r = dc + i * 4, a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], e = r[2] - r[3];
                        t[i * 4 + 0] = a + c; t[i * 4 + 1] = a - c; t[i * 4 + 2] = b - e; t[i * 4 + 3] = b + e;
                    }

                    for (i = 0; i < 4; i++) {
                        int a = t[i] + t[4 + i], b = t[i] - t[4 + i], c = t[8 + i] + t[12 + i], e = t[8 + i] - t[12 + i];
                        int f[4]; int k;
                        f[0] = a + c; f[1] = a - c; f[2] = b - e; f[3] = b + e;
                        for (k = 0; k < 4; k++) {
                            int v;
                            if (qp >= 36) v = (int)(((int64_t)f[k] * ls * (1 << (qp / 6 - 6))));
                            else v = (f[k] * ls + (1 << (5 - qp / 6))) >> (6 - qp / 6);
                            dc[k * 4 + i] = v;
                        }
                    }
                }

                static void ipred4(uint8_t *dst, int st, int mode, int aL, int aT, int aTL, int aTR) {
                    int E[13], x, y;
                    memset(E, 0, sizeof E);
                    if (aL) for (y = 0; y < 4; y++) E[3 - y] = dst[y * st - 1];
                    if (aTL) E[4] = dst[-st - 1];
                    if (aT) {
                        for (x = 0; x < 4; x++) E[5 + x] = dst[-st + x];
                        for (x = 4; x < 8; x++) E[5 + x] = aTR ? dst[-st + x] : E[8];
                    }
                    #define PT(a) E[5 + (a)]
                    #define PL(b) E[3 - (b)]
                    switch (mode) {
                        case 0: {
                            uint8_t top[4];
                            for (x = 0; x < 4; x++) top[x] = (uint8_t)PT(x);
                            for (y = 0; y < 4; y++) memcpy(dst + (size_t)y * st, top, 4);
                            break;
                        }
                        case 1:
                            for (y = 0; y < 4; y++) memset(dst + (size_t)y * st, PL(y), 4);
                            break;
                        case 2: {
                            int s = 0, i, v;
                            if (aL && aT) { for (i = 0; i < 4; i++) s += PT(i) + PL(i); v = (s + 4) >> 3; }
                            else if (aL) { for (i = 0; i < 4; i++) s += PL(i); v = (s + 2) >> 2; }
                            else if (aT) { for (i = 0; i < 4; i++) s += PT(i); v = (s + 2) >> 2; }
                            else v = 128;
                            for (y = 0; y < 4; y++) memset(dst + (size_t)y * st, v, 4);
                            break;
                        }
                        case 3:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++)
                                dst[y * st + x] = (uint8_t)((x == 3 && y == 3)
                                    ? (PT(6) + 3 * PT(7) + 2) >> 2
                                    : (PT(x + y) + 2 * PT(x + y + 1) + PT(x + y + 2) + 2) >> 2);
                            break;
                        case 4:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) {
                                int k = 4 + x - y;
                                dst[y * st + x] = (uint8_t)((E[k - 1] + 2 * E[k] + E[k + 1] + 2) >> 2);
                            }
                            break;
                        case 5:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) {
                                int z = 2 * x - y, h = y >> 1, v;
                                if (z >= 0) v = (z & 1) ? (PT(x - h - 2) + 2 * PT(x - h - 1) + PT(x - h) + 2) >> 2
                                    : (PT(x - h - 1) + PT(x - h) + 1) >> 1;
                                else if (z == -1) v = (PL(0) + 2 * PL(-1) + PT(0) + 2) >> 2;
                                else v = (PL(y - 1) + 2 * PL(y - 2) + PL(y - 3) + 2) >> 2;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                        case 6:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) {
                                int z = 2 * y - x, h = x >> 1, v;
                                if (z >= 0) v = (z & 1) ? (PL(y - h - 2) + 2 * PL(y - h - 1) + PL(y - h) + 2) >> 2
                                    : (PL(y - h - 1) + PL(y - h) + 1) >> 1;
                                else if (z == -1) v = (PL(0) + 2 * PL(-1) + PT(0) + 2) >> 2;
                                else v = (PT(x - 1) + 2 * PT(x - 2) + PT(x - 3) + 2) >> 2;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                        case 7:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) {
                                int h = y >> 1;
                                dst[y * st + x] = (uint8_t)((y & 1)
                                    ? (PT(x + h) + 2 * PT(x + h + 1) + PT(x + h + 2) + 2) >> 2
                                    : (PT(x + h) + PT(x + h + 1) + 1) >> 1);
                            }
                            break;
                        default:
                            for (y = 0; y < 4; y++) for (x = 0; x < 4; x++) {
                                int z = x + 2 * y, h = x >> 1, v;
                                if (z > 5) v = PL(3);
                                else if (z == 5) v = (PL(2) + 3 * PL(3) + 2) >> 2;
                                else if (z & 1) v = (PL(y + h) + 2 * PL(y + h + 1) + PL(y + h + 2) + 2) >> 2;
                                else v = (PL(y + h) + PL(y + h + 1) + 1) >> 1;
                                dst[y * st + x] = (uint8_t)v;
                            }
                            break;
                    }
                    #undef PT
                    #undef PL
                }

                static void ipred_plane(uint8_t *dst, int st, int n) {
                    int hh = n / 2, x, y, H = 0, V = 0, a, b, c;
                    for (x = 0; x < hh; x++) {
                        H += (x + 1) * (dst[-st + hh + x] - dst[-st + hh - 2 - x]);
                        V += (x + 1) * (dst[(hh + x) * st - 1] - dst[(hh - 2 - x) * st - 1]);
                    }
                    a = 16 * (dst[(n - 1) * st - 1] + dst[-st + n - 1]);
                    if (n == 16) { b = (5 * H + 32) >> 6; c = (5 * V + 32) >> 6; }
                    else { b = (34 * H + 32) >> 6; c = (34 * V + 32) >> 6; }
                    for (y = 0; y < n; y++) for (x = 0; x < n; x++)
                        dst[y * st + x] = (uint8_t)clip1((a + b * (x - (hh - 1)) + c * (y - (hh - 1)) + 16) >> 5);
                }

                static void ipred16(uint8_t *dst, int st, int mode, int aL, int aT) {
                    int x, y, s = 0;
                    switch (mode) {
                        case 0: for (y = 0; y < 16; y++) memcpy(dst + y * st, dst - st, 16); break;
                        case 1: for (y = 0; y < 16; y++) memset(dst + y * st, dst[y * st - 1], 16); break;
                        case 2:
                            if (aL) for (y = 0; y < 16; y++) s += dst[y * st - 1];
                            if (aT) for (x = 0; x < 16; x++) s += dst[-st + x];
                            s = (aL && aT) ? (s + 16) >> 5 : (aL || aT) ? (s + 8) >> 4 : 128;
                        for (y = 0; y < 16; y++) memset(dst + y * st, s, 16);
                        break;
                        default: ipred_plane(dst, st, 16);
                    }
                }

                static void ipred_chroma(uint8_t *dst, int st, int mode, int aL, int aT) {
                    int x, y, bx, by;
                    switch (mode) {
                        case 0:
                            for (by = 0; by < 2; by++) for (bx = 0; bx < 2; bx++) {
                                int sT = 0, sL = 0, v;
                                for (x = 0; x < 4; x++) sT += dst[-st + bx * 4 + x];
                                for (y = 0; y < 4; y++) sL += dst[(by * 4 + y) * st - 1];
                                if (bx == by) v = (aL && aT) ? (sT + sL + 4) >> 3 : aL ? (sL + 2) >> 2 : aT ? (sT + 2) >> 2 : 128;
                                else if (bx > by) v = aT ? (sT + 2) >> 2 : aL ? (sL + 2) >> 2 : 128;
                                else v = aL ? (sL + 2) >> 2 : aT ? (sT + 2) >> 2 : 128;
                                for (y = 0; y < 4; y++) memset(dst + (by * 4 + y) * st + bx * 4, v, 4);
                            }
                            break;
                        case 1: for (y = 0; y < 8; y++) memset(dst + y * st, dst[y * st - 1], 8); break;
                        case 2: for (y = 0; y < 8; y++) memcpy(dst + y * st, dst - st, 8); break;
                        default: ipred_plane(dst, st, 8);
                    }
                }

                #define TS 24
M264_AINLINE int tap6s(int a, int b, int c, int d, int e, int f) { int t = (c + d) * 4 - (b + e); return a + f + t * 5; }
#define M264_TAP6(a, b, c, d, e, f) tap6s((a), (b), (c), (d), (e), (f))


static void luma_h6(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, int w, int h,
                    const uint8_t *a, int as, int avg) {
    int x, y;
    for (y = 0; y < h; y++, dst += ds, s += ss, a += as) {
        const uint8_t *p = s - 2;
        int p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], p4 = p[4];
        for (x = 0; x < w; x += 4) {
            int p5 = p[x + 5], p6 = p[x + 6], p7 = p[x + 7], p8 = p[x + 8];
            int v0 = clip_u8((M264_TAP6(p0, p1, p2, p3, p4, p5) + 16) >> 5);
            int v1 = clip_u8((M264_TAP6(p1, p2, p3, p4, p5, p6) + 16) >> 5);
            int v2 = clip_u8((M264_TAP6(p2, p3, p4, p5, p6, p7) + 16) >> 5);
            int v3 = clip_u8((M264_TAP6(p3, p4, p5, p6, p7, p8) + 16) >> 5);
            if (avg) {
                v0 = (v0 + a[x] + 1) >> 1; v1 = (v1 + a[x + 1] + 1) >> 1;
                v2 = (v2 + a[x + 2] + 1) >> 1; v3 = (v3 + a[x + 3] + 1) >> 1;
            }
            dst[x] = (uint8_t)v0; dst[x + 1] = (uint8_t)v1; dst[x + 2] = (uint8_t)v2; dst[x + 3] = (uint8_t)v3;
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
}

static void luma_v6(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, int w, int h,
                    const uint8_t *a, int as, int avg) {
    int x, y;
    for (x = 0; x < w; x++) {
        const uint8_t *p = s + x - 2 * ss, *q = a + x;
        uint8_t *o = dst + x;
        int p0 = p[0], p1 = p[ss], p2 = p[2 * ss], p3 = p[3 * ss], p4 = p[4 * ss];
        p += 5 * ss;
        for (y = 0; y < h; y += 4) {
            int p5 = p[0], p6 = p[ss], p7 = p[2 * ss], p8 = p[3 * ss];
            int v0 = clip_u8((M264_TAP6(p0, p1, p2, p3, p4, p5) + 16) >> 5);
            int v1 = clip_u8((M264_TAP6(p1, p2, p3, p4, p5, p6) + 16) >> 5);
            int v2 = clip_u8((M264_TAP6(p2, p3, p4, p5, p6, p7) + 16) >> 5);
            int v3 = clip_u8((M264_TAP6(p3, p4, p5, p6, p7, p8) + 16) >> 5);
            if (avg) {
                v0 = (v0 + q[0] + 1) >> 1; v1 = (v1 + q[as] + 1) >> 1;
                v2 = (v2 + q[2 * as] + 1) >> 1; v3 = (v3 + q[3 * as] + 1) >> 1;
                q += 4 * as;
            }
            o[0] = (uint8_t)v0; o[ds] = (uint8_t)v1; o[2 * ds] = (uint8_t)v2; o[3 * ds] = (uint8_t)v3;
            o += 4 * ds; p += 4 * ss;
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
}

static void luma_hv_rows(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, int w, int h,
                         int16_t *restrict t, int bsel) {
    int x, y;
    const uint8_t *sp = s - 2 * ss - 2;
    for (y = 0; y < h + 5; y++, sp += ss) {
        int16_t *o = t + y * 16;
        int p0 = sp[0], p1 = sp[1], p2 = sp[2], p3 = sp[3], p4 = sp[4];
        for (x = 0; x < w; x += 4) {
            int p5 = sp[x + 5], p6 = sp[x + 6], p7 = sp[x + 7], p8 = sp[x + 8];
            o[x] = (int16_t)M264_TAP6(p0, p1, p2, p3, p4, p5); o[x + 1] = (int16_t)M264_TAP6(p1, p2, p3, p4, p5, p6);
            o[x + 2] = (int16_t)M264_TAP6(p2, p3, p4, p5, p6, p7); o[x + 3] = (int16_t)M264_TAP6(p3, p4, p5, p6, p7, p8);
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
    for (x = 0; x < w; x++) {
        const int16_t *p = t + x;
        uint8_t *o = dst + x;
        int p0 = p[0], p1 = p[16], p2 = p[32], p3 = p[48], p4 = p[64];
        p += 80;
        for (y = 0; y < h; y += 4) {
            int p5 = p[0], p6 = p[16], p7 = p[32], p8 = p[48];
            int v0 = clip_u8((M264_TAP6(p0, p1, p2, p3, p4, p5) + 512) >> 10);
            int v1 = clip_u8((M264_TAP6(p1, p2, p3, p4, p5, p6) + 512) >> 10);
            int v2 = clip_u8((M264_TAP6(p2, p3, p4, p5, p6, p7) + 512) >> 10);
            int v3 = clip_u8((M264_TAP6(p3, p4, p5, p6, p7, p8) + 512) >> 10);
            if (bsel == 2) {
                v0 = (v0 + clip_u8((p2 + 16) >> 5) + 1) >> 1; v1 = (v1 + clip_u8((p3 + 16) >> 5) + 1) >> 1;
                v2 = (v2 + clip_u8((p4 + 16) >> 5) + 1) >> 1; v3 = (v3 + clip_u8((p5 + 16) >> 5) + 1) >> 1;
            } else if (bsel == 3) {
                v0 = (v0 + clip_u8((p3 + 16) >> 5) + 1) >> 1; v1 = (v1 + clip_u8((p4 + 16) >> 5) + 1) >> 1;
                v2 = (v2 + clip_u8((p5 + 16) >> 5) + 1) >> 1; v3 = (v3 + clip_u8((p6 + 16) >> 5) + 1) >> 1;
            }
            o[0] = (uint8_t)v0; o[ds] = (uint8_t)v1; o[2 * ds] = (uint8_t)v2; o[3 * ds] = (uint8_t)v3;
            o += 4 * ds; p += 64;
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
}

static void luma_hv_cols(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, int w, int h,
                         int16_t *restrict t, int hsel) {
    int x, y, n = w + 5;
    for (x = 0; x < n; x++) {
        const uint8_t *p = s + x - 2 - 2 * ss;
        int16_t *o = t + x;
        int p0 = p[0], p1 = p[ss], p2 = p[2 * ss], p3 = p[3 * ss], p4 = p[4 * ss];
        p += 5 * ss;
        for (y = 0; y < h; y += 4) {
            int p5 = p[0], p6 = p[ss], p7 = p[2 * ss], p8 = p[3 * ss];
            o[0] = (int16_t)M264_TAP6(p0, p1, p2, p3, p4, p5); o[24] = (int16_t)M264_TAP6(p1, p2, p3, p4, p5, p6);
            o[48] = (int16_t)M264_TAP6(p2, p3, p4, p5, p6, p7); o[72] = (int16_t)M264_TAP6(p3, p4, p5, p6, p7, p8);
            o += 96; p += 4 * ss;
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
    for (y = 0; y < h; y++, dst += ds) {
        const int16_t *p = t + y * 24;
        int p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], p4 = p[4];
        for (x = 0; x < w; x += 4) {
            int p5 = p[x + 5], p6 = p[x + 6], p7 = p[x + 7], p8 = p[x + 8];
            int v0 = clip_u8((M264_TAP6(p0, p1, p2, p3, p4, p5) + 512) >> 10);
            int v1 = clip_u8((M264_TAP6(p1, p2, p3, p4, p5, p6) + 512) >> 10);
            int v2 = clip_u8((M264_TAP6(p2, p3, p4, p5, p6, p7) + 512) >> 10);
            int v3 = clip_u8((M264_TAP6(p3, p4, p5, p6, p7, p8) + 512) >> 10);
            if (hsel == 2) {
                v0 = (v0 + clip_u8((p2 + 16) >> 5) + 1) >> 1; v1 = (v1 + clip_u8((p3 + 16) >> 5) + 1) >> 1;
                v2 = (v2 + clip_u8((p4 + 16) >> 5) + 1) >> 1; v3 = (v3 + clip_u8((p5 + 16) >> 5) + 1) >> 1;
            } else {
                v0 = (v0 + clip_u8((p3 + 16) >> 5) + 1) >> 1; v1 = (v1 + clip_u8((p4 + 16) >> 5) + 1) >> 1;
                v2 = (v2 + clip_u8((p5 + 16) >> 5) + 1) >> 1; v3 = (v3 + clip_u8((p6 + 16) >> 5) + 1) >> 1;
            }
            dst[x] = (uint8_t)v0; dst[x + 1] = (uint8_t)v1; dst[x + 2] = (uint8_t)v2; dst[x + 3] = (uint8_t)v3;
            p0 = p4; p1 = p5; p2 = p6; p3 = p7; p4 = p8;
        }
    }
}

#if defined(__SSE2__)
                static int tap6(int a, int b, int c, int d, int e, int f) {
                    return (a + f) - 5 * (b + e) + 20 * (c + d);
                }
                #define G(x, y) s[(y) * stride + (x)]
                static int hb1(const uint8_t *s, int stride, int x, int y) { return tap6(G(x-2,y), G(x-1,y), G(x,y), G(x+1,y), G(x+2,y), G(x+3,y)); }
                static int vh1(const uint8_t *s, int stride, int x, int y) { return tap6(G(x,y-2), G(x,y-1), G(x,y), G(x,y+1), G(x,y+2), G(x,y+3)); }
                static int bpx(const uint8_t *s, int stride, int x, int y) { return clip1((hb1(s, stride, x, y) + 16) >> 5); }
                static int hpx(const uint8_t *s, int stride, int x, int y) { return clip1((vh1(s, stride, x, y) + 16) >> 5); }

                static __m128i mc_load4(const uint8_t *p) {
                    uint32_t v;
                    memcpy(&v, p, sizeof v);
                    return _mm_cvtsi32_si128((int)v);
                }

                static __m128i mc_load8(const uint8_t *p) {
                    uint64_t v;
                    memcpy(&v, p, sizeof v);
                    return _mm_cvtsi64_si128((long long)v);
                }

                static __m128i mc_filter6_loaded4(__m128i a8, __m128i b8, __m128i c8,
                                                  __m128i d8, __m128i e8, __m128i f8) {
                    const __m128i zero = _mm_setzero_si128();
                    const __m128i c01 = _mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5);
                    const __m128i c23 = _mm_set1_epi16(20);
                    const __m128i c45 = _mm_setr_epi16(-5, 1, -5, 1, -5, 1, -5, 1);
                    __m128i a = _mm_unpacklo_epi8(a8, zero);
                    __m128i b = _mm_unpacklo_epi8(b8, zero);
                    __m128i c = _mm_unpacklo_epi8(c8, zero);
                    __m128i d = _mm_unpacklo_epi8(d8, zero);
                    __m128i e = _mm_unpacklo_epi8(e8, zero);
                    __m128i f = _mm_unpacklo_epi8(f8, zero);
                    __m128i ab = _mm_madd_epi16(_mm_unpacklo_epi16(a, b), c01);
                    __m128i cd = _mm_madd_epi16(_mm_unpacklo_epi16(c, d), c23);
                    __m128i ef = _mm_madd_epi16(_mm_unpacklo_epi16(e, f), c45);
                    __m128i v = _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(ab, cd), _mm_add_epi32(ef, _mm_set1_epi32(16))), 5);
                    v = _mm_packs_epi32(v, zero);
                    return _mm_packus_epi16(v, zero);
                }

                static __m128i mc_filter6_4(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2,
                                            const uint8_t *p3, const uint8_t *p4, const uint8_t *p5) {
                    return mc_filter6_loaded4(mc_load4(p0), mc_load4(p1), mc_load4(p2),
                                              mc_load4(p3), mc_load4(p4), mc_load4(p5));
                }

                static __m128i mc_filter6_loaded8(__m128i a8, __m128i b8, __m128i c8,
                                                  __m128i d8, __m128i e8, __m128i f8) {
                    const __m128i zero = _mm_setzero_si128();
                    __m128i a = _mm_unpacklo_epi8(a8, zero);
                    __m128i b = _mm_unpacklo_epi8(b8, zero);
                    __m128i c = _mm_unpacklo_epi8(c8, zero);
                    __m128i d = _mm_unpacklo_epi8(d8, zero);
                    __m128i e = _mm_unpacklo_epi8(e8, zero);
                    __m128i f = _mm_unpacklo_epi8(f8, zero);
                    __m128i outer = _mm_add_epi16(a, f);
                    __m128i inner = _mm_add_epi16(b, e);
                    __m128i center = _mm_add_epi16(c, d);
                    __m128i weighted_inner = _mm_add_epi16(_mm_slli_epi16(inner, 2), inner);
                    __m128i weighted_center = _mm_add_epi16(_mm_slli_epi16(center, 4),
                                                             _mm_slli_epi16(center, 2));
                    __m128i sum = _mm_add_epi16(_mm_sub_epi16(outer, weighted_inner), weighted_center);
                    sum = _mm_srai_epi16(_mm_add_epi16(sum, _mm_set1_epi16(16)), 5);
                    return _mm_packus_epi16(sum, zero);
                }

                static __m128i mc_filter6_8(const uint8_t *p) {
                    const __m128i v = _mm_loadu_si128((const __m128i *)p);
                    return mc_filter6_loaded8(v, _mm_srli_si128(v, 1), _mm_srli_si128(v, 2),
                                              _mm_srli_si128(v, 3), _mm_srli_si128(v, 4),
                                              _mm_srli_si128(v, 5));
                }

                static __m128i mc_hpel4(const uint8_t *s, int stride, int x, int y) {
                    const uint8_t *p = s + y * stride + x;
                    return mc_filter6_4(p - 2, p - 1, p, p + 1, p + 2, p + 3);
                }

                static __m128i mc_hpel8(const uint8_t *s, int stride, int x, int y) {
                    const uint8_t *p = s + y * stride + x;
                    return mc_filter6_8(p - 2);
                }

                static void mc_store4(uint8_t *dst, __m128i v) {
                    uint32_t pixels = (uint32_t)_mm_cvtsi128_si32(v);
                    memcpy(dst, &pixels, sizeof pixels);
                }

                static void mc_store8(uint8_t *dst, __m128i v) {
                    uint64_t pixels = (uint64_t)_mm_cvtsi128_si64(v);
                    memcpy(dst, &pixels, sizeof pixels);
                }

                static void mc_vpel_block(const uint8_t *s, int stride, int w, int h, int xoff,
                                          uint8_t *dst, int dst_st) {
                    int x = 0, y;
                    for (; x + 8 <= w; x += 8) {
                        const uint8_t *p = s + x + xoff;
                        __m128i a = mc_load8(p - 2 * stride), b = mc_load8(p - stride);
                        __m128i c = mc_load8(p), d = mc_load8(p + stride);
                        __m128i e = mc_load8(p + 2 * stride), f = mc_load8(p + 3 * stride);
                        for (y = 0; y < h; y++) {
                            mc_store8(dst + (size_t)y * dst_st + x, mc_filter6_loaded8(a, b, c, d, e, f));
                            if (y + 1 < h) {
                                a = b; b = c; c = d; d = e; e = f;
                                f = mc_load8(p + (size_t)(y + 4) * stride);
                            }
                        }
                    }
                    for (; x + 4 <= w; x += 4) {
                        const uint8_t *p = s + x + xoff;
                        __m128i a = mc_load4(p - 2 * stride), b = mc_load4(p - stride);
                        __m128i c = mc_load4(p), d = mc_load4(p + stride);
                        __m128i e = mc_load4(p + 2 * stride), f = mc_load4(p + 3 * stride);
                        for (y = 0; y < h; y++) {
                            mc_store4(dst + (size_t)y * dst_st + x, mc_filter6_loaded4(a, b, c, d, e, f));
                            if (y + 1 < h) {
                                a = b; b = c; c = d; d = e; e = f;
                                f = mc_load4(p + (size_t)(y + 4) * stride);
                            }
                        }
                    }
                    for (; x < w; x++)
                        for (y = 0; y < h; y++)
                            dst[(size_t)y * dst_st + x] = (uint8_t)hpx(s, stride, x + xoff, y);
                }

                static __m128i mc_tap6_raw(__m128i a8, __m128i b8, __m128i c8, __m128i d8, __m128i e8, __m128i f8) {
                    const __m128i zero = _mm_setzero_si128();
                    __m128i a = _mm_unpacklo_epi8(a8, zero), b = _mm_unpacklo_epi8(b8, zero), c = _mm_unpacklo_epi8(c8, zero);
                    __m128i d = _mm_unpacklo_epi8(d8, zero), e = _mm_unpacklo_epi8(e8, zero), f = _mm_unpacklo_epi8(f8, zero);
                    __m128i inner = _mm_add_epi16(b, e), center = _mm_add_epi16(c, d);
                    __m128i wi = _mm_add_epi16(_mm_slli_epi16(inner, 2), inner);
                    __m128i wc = _mm_add_epi16(_mm_slli_epi16(center, 4), _mm_slli_epi16(center, 2));
                    return _mm_add_epi16(_mm_sub_epi16(_mm_add_epi16(a, f), wi), wc);
                }

                static void mc_hint_rows(const uint8_t *s, int stride, int w, int h, int16_t *o) {
                    int x, y;
                    for (y = -2; y < h + 3; y++) {
                        const uint8_t *p = s + (ptrdiff_t)y * stride;
                        int16_t *r = o + (y + 2) * TS;
                        for (x = 0; x + 8 <= w; x += 8) {
                            const __m128i v = _mm_loadu_si128((const __m128i *)(p + x - 2));
                            _mm_storeu_si128((__m128i *)(r + x),
                                mc_tap6_raw(v, _mm_srli_si128(v, 1), _mm_srli_si128(v, 2), _mm_srli_si128(v, 3),
                                            _mm_srli_si128(v, 4), _mm_srli_si128(v, 5)));
                        }
                        if (x < w)
                            _mm_storeu_si128((__m128i *)(r + x),
                                mc_tap6_raw(mc_load4(p + x - 2), mc_load4(p + x - 1), mc_load4(p + x), mc_load4(p + x + 1),
                                            mc_load4(p + x + 2), mc_load4(p + x + 3)));
                    }
                }

                static __m128i mc_jrow(const int16_t *h16, int y, int x) {
                    const __m128i c01 = _mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5), c23 = _mm_set1_epi16(20);
                    const __m128i c45 = _mm_setr_epi16(-5, 1, -5, 1, -5, 1, -5, 1), rnd = _mm_set1_epi32(512);
                    const int16_t *p = h16 + y * TS + x;
                    __m128i r0 = _mm_loadu_si128((const __m128i *)(p)), r1 = _mm_loadu_si128((const __m128i *)(p + TS));
                    __m128i r2 = _mm_loadu_si128((const __m128i *)(p + 2 * TS)), r3 = _mm_loadu_si128((const __m128i *)(p + 3 * TS));
                    __m128i r4 = _mm_loadu_si128((const __m128i *)(p + 4 * TS)), r5 = _mm_loadu_si128((const __m128i *)(p + 5 * TS));
                    __m128i lo = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), c01), _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), c23)),
                                               _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), c45), rnd));
                    __m128i hi = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), c01), _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), c23)),
                                               _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), c45), rnd));
                    __m128i j16 = _mm_packs_epi32(_mm_srai_epi32(lo, 10), _mm_srai_epi32(hi, 10));
                    return _mm_packus_epi16(j16, j16);
                }

                static __m128i mc_brow(const int16_t *h16, int row, int x) {
                    __m128i v = _mm_loadu_si128((const __m128i *)(h16 + row * TS + x));
                    v = _mm_srai_epi16(_mm_add_epi16(v, _mm_set1_epi16(16)), 5);
                    return _mm_packus_epi16(v, v);
                }

#endif

                static void mc_luma(const pic_t *rp, int W, int H, int px, int py, int mvx, int mvy, int w, int h, uint8_t *dst, int dst_st) {
                    int fx = mvx & 3, fy = mvy & 3, x0 = px + (mvx >> 2) - 2, y0 = py + (mvy >> 2) - 2, x, y;
                    int mode = fx + 4 * fy, need_j = mode == 6 || mode == 9 || mode == 10 || mode == 11 || mode == 14;
                    uint8_t tmp[TS * TS];
                    const uint8_t *s;
                    int stride;
                    if (fx == 0 && fy == 0) {
                        x0 += 2; y0 += 2;
                        if (x0 >= 0 && y0 >= 0 && x0 + w <= W && y0 + h <= H) {
                            copy_block(dst, dst_st, rp->p[0] + (size_t)y0 * W + x0, W, w, h);
                        } else {
                            for (y = 0; y < h; y++) {
                                int sy = y0 + y;
                                const uint8_t *row;
                                if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
                                row = rp->p[0] + (size_t)sy * W;
                                if (x0 >= 0 && x0 + w <= W) memcpy(dst + (size_t)y * dst_st, row + x0, (size_t)w);
                                else for (x = 0; x < w; x++) {
                                    int sx = x0 + x;
                                    if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
                                    dst[y * dst_st + x] = row[sx];
                                }
                            }
                        }
                        return;
                    }
                    if (x0 >= 0 && y0 >= 0 && x0 + w + 6 <= W && y0 + h + 5 <= H) {
                        s = rp->p[0] + (size_t)(y0 + 2) * W + x0 + 2;
                        stride = W;
                    } else {
                        for (y = 0; y < h + 5; y++) {
                            int yy = y0 + y;
                            const uint8_t *row;
                            if (yy < 0) yy = 0; else if (yy >= H) yy = H - 1;
                            row = rp->p[0] + (size_t)yy * W;
                            if (x0 >= 0 && x0 + w + 6 <= W) memcpy(tmp + y * TS, row + x0, (size_t)(w + 6));
                            else for (x = 0; x < w + 6; x++) {
                                int sx = x0 + x;
                                if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
                                tmp[y * TS + x] = row[sx];
                            }
                        }
                        s = tmp + 2 * TS + 2;
                        stride = TS;
                    }
#if defined(__SSE2__)
                    if (mode == 1 || mode == 2 || mode == 3 || mode == 4 || mode == 5 ||
                        mode == 7 || mode == 8 || mode == 12 || mode == 13 || mode == 15) {
                        uint8_t vpel[TS * TS];
                        if (mode == 4 || mode == 5 || mode == 7 || mode == 8 ||
                            mode == 12 || mode == 13 || mode == 15)
                            mc_vpel_block(s, stride, w, h, mode == 7 || mode == 15, vpel, TS);
                        #define SIMD_LOOP(HOP, VOP, RESULT) do { \
                            for (y = 0; y < h; y++) { \
                                uint8_t *out = dst + (size_t)y * dst_st; \
                                for (x = 0; x + 4 <= w; x += 4) { \
                                    __m128i hp = (HOP), vp = (VOP), v = (RESULT); \
                                    (void)hp; (void)vp; \
                                    mc_store4(out + x, v); \
                                } \
                            } \
                        } while (0)
                        #define SIMD_LOOP8(HOP, VOP, RESULT) do { \
                            for (y = 0; y < h; y++) { \
                                uint8_t *out = dst + (size_t)y * dst_st; \
                                for (x = 0; x + 8 <= w; x += 8) { \
                                    __m128i hp = (HOP), vp = (VOP), v = (RESULT); \
                                    (void)hp; (void)vp; \
                                    mc_store8(out + x, v); \
                                } \
                            } \
                        } while (0)
                        switch (mode) {
                            case 1:
                                if (w >= 8) SIMD_LOOP8(mc_hpel8(s, stride, x, y), _mm_setzero_si128(),
                                                       _mm_avg_epu8(hp, mc_load8(s + y * stride + x)));
                                else SIMD_LOOP(mc_hpel4(s, stride, x, y), _mm_setzero_si128(),
                                               _mm_avg_epu8(hp, mc_load4(s + y * stride + x)));
                                break;
                            case 2:
                                if (w >= 8) SIMD_LOOP8(mc_hpel8(s, stride, x, y), _mm_setzero_si128(), hp);
                                else SIMD_LOOP(mc_hpel4(s, stride, x, y), _mm_setzero_si128(), hp);
                                break;
                            case 3:
                                if (w >= 8) SIMD_LOOP8(mc_hpel8(s, stride, x, y), _mm_setzero_si128(),
                                                       _mm_avg_epu8(hp, mc_load8(s + y * stride + x + 1)));
                                else SIMD_LOOP(mc_hpel4(s, stride, x, y), _mm_setzero_si128(),
                                               _mm_avg_epu8(hp, mc_load4(s + y * stride + x + 1)));
                                break;
                            case 4:
                                if (w >= 8) SIMD_LOOP8(_mm_setzero_si128(), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(vp, mc_load8(s + y * stride + x)));
                                else SIMD_LOOP(_mm_setzero_si128(), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(vp, mc_load4(s + y * stride + x)));
                                break;
                            case 5:
                                if (w >= 8) SIMD_LOOP8(mc_hpel8(s, stride, x, y), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(hp, vp));
                                else SIMD_LOOP(mc_hpel4(s, stride, x, y), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(hp, vp));
                                break;
                            case 7:
                                if (w >= 8) SIMD_LOOP8(mc_hpel8(s, stride, x, y), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(hp, vp));
                                else SIMD_LOOP(mc_hpel4(s, stride, x, y), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(hp, vp));
                                break;
                            case 8:
                                if (w >= 8) SIMD_LOOP8(_mm_setzero_si128(), mc_load8(vpel + y * TS + x), vp);
                                else SIMD_LOOP(_mm_setzero_si128(), mc_load4(vpel + y * TS + x), vp);
                                break;
                            case 12:
                                if (w >= 8) SIMD_LOOP8(_mm_setzero_si128(), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(vp, mc_load8(s + (y + 1) * stride + x)));
                                else SIMD_LOOP(_mm_setzero_si128(), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(vp, mc_load4(s + (y + 1) * stride + x)));
                                break;
                            case 13:
                                if (w >= 8) SIMD_LOOP8(_mm_setzero_si128(), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(vp, mc_hpel8(s, stride, x, y + 1)));
                                else SIMD_LOOP(_mm_setzero_si128(), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(vp, mc_hpel4(s, stride, x, y + 1)));
                                break;
                            default:
                                if (w >= 8) SIMD_LOOP8(_mm_setzero_si128(), mc_load8(vpel + y * TS + x),
                                                       _mm_avg_epu8(vp, mc_hpel8(s, stride, x, y + 1)));
                                else SIMD_LOOP(_mm_setzero_si128(), mc_load4(vpel + y * TS + x),
                                               _mm_avg_epu8(vp, mc_hpel4(s, stride, x, y + 1)));
                                break;
                        }
                        #undef SIMD_LOOP8
                        #undef SIMD_LOOP
                        for (y = 0; y < h; y++) {
                            uint8_t *out = dst + (size_t)y * dst_st;
                            for (x = (w >= 8 ? (w & ~7) : (w & ~3)); x < w; x++) {
                                switch (mode) {
                                    case 1: out[x] = (uint8_t)((G(x,y) + bpx(s,stride,x,y) + 1) >> 1); break;
                                    case 2: out[x] = (uint8_t)bpx(s,stride,x,y); break;
                                    case 3: out[x] = (uint8_t)((bpx(s,stride,x,y) + G(x+1,y) + 1) >> 1); break;
                                    case 4: out[x] = (uint8_t)((G(x,y) + hpx(s,stride,x,y) + 1) >> 1); break;
                                    case 5: out[x] = (uint8_t)((bpx(s,stride,x,y) + hpx(s,stride,x,y) + 1) >> 1); break;
                                    case 7: out[x] = (uint8_t)((bpx(s,stride,x,y) + hpx(s,stride,x+1,y) + 1) >> 1); break;
                                    case 8: out[x] = (uint8_t)hpx(s,stride,x,y); break;
                                    case 12: out[x] = (uint8_t)((hpx(s,stride,x,y) + G(x,y+1) + 1) >> 1); break;
                                    case 13: out[x] = (uint8_t)((hpx(s,stride,x,y) + bpx(s,stride,x,y+1) + 1) >> 1); break;
                                    default: out[x] = (uint8_t)((hpx(s,stride,x+1,y) + bpx(s,stride,x,y+1) + 1) >> 1); break;
                                }
                            }
                        }
                        return;
                    }
#endif
#if defined(__SSE2__)
                    if (need_j) {
                        int16_t h16[21 * TS];
                        uint8_t vpel[TS * TS];
                        mc_hint_rows(s, stride, w, h, h16);
                        if (mode == 9 || mode == 11) mc_vpel_block(s, stride, w, h, mode == 11, vpel, TS);
                        for (y = 0; y < h; y++) {
                            uint8_t *out = dst + (size_t)y * dst_st;
                            for (x = 0; x < w; x += (w >= 8 ? 8 : 4)) {
                                __m128i j = mc_jrow(h16, y, x), v;
                                switch (mode) {
                                    case 6: v = _mm_avg_epu8(mc_brow(h16, y + 2, x), j); break;
                                    case 14: v = _mm_avg_epu8(j, mc_brow(h16, y + 3, x)); break;
                                    case 9: case 11: v = _mm_avg_epu8(j, w >= 8 ? mc_load8(vpel + y * TS + x) : mc_load4(vpel + y * TS + x)); break;
                                    default: v = j; break;
                                }
                                if (w >= 8) mc_store8(out + x, v); else mc_store4(out + x, v);
                            }
                        }
                        return;
                    }
#endif
                    (void)need_j;
                    {
                        M264_ALIGN(16) uint8_t tb[16 * 16];
                        M264_ALIGN(16) int16_t t16[21 * 21];
                        switch (mode) {
                            case 1: luma_h6(dst, dst_st, s, stride, w, h, s, stride, 1); break;
                            case 2: luma_h6(dst, dst_st, s, stride, w, h, s, stride, 0); break;
                            case 3: luma_h6(dst, dst_st, s, stride, w, h, s + 1, stride, 1); break;
                            case 4: luma_v6(dst, dst_st, s, stride, w, h, s, stride, 1); break;
                            case 8: luma_v6(dst, dst_st, s, stride, w, h, s, stride, 0); break;
                            case 12: luma_v6(dst, dst_st, s, stride, w, h, s + stride, stride, 1); break;
                            case 5: case 7: case 13: case 15:
                                luma_h6(tb, 16, s + (mode >= 13 ? stride : 0), stride, w, h, s, stride, 0);
                                luma_v6(dst, dst_st, s + (mode == 7 || mode == 15), stride, w, h, tb, 16, 1);
                                break;
                            case 6: case 10: case 14:
                                luma_hv_rows(dst, dst_st, s, stride, w, h, t16, mode == 6 ? 2 : mode == 14 ? 3 : 0);
                                break;
                            default:
                                luma_hv_cols(dst, dst_st, s, stride, w, h, t16, mode == 9 ? 2 : 3);
                                break;
                        }
                    }
                }
                #undef G

M264_AINLINE void chroma_bilinear_w(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, const int w, int h, int fx, int fy) {
    int x, y;
    if (!fy) {
        for (y = 0; y < h; y++, dst += ds, s += ss) {
            int a = s[0];
            for (x = 0; x < w; x++) { int b = s[x + 1]; dst[x] = (uint8_t)((8 * a + fx * (b - a) + 4) >> 3); a = b; }
        }
    } else if (!fx) {
        int prev[8];
        for (x = 0; x < w; x++) prev[x] = s[x];
        for (y = 0; y < h; y++, dst += ds) {
            s += ss;
            for (x = 0; x < w; x++) { int c = s[x]; dst[x] = (uint8_t)((8 * prev[x] + fy * (c - prev[x]) + 4) >> 3); prev[x] = c; }
        }
    } else {
        int hp[8], a;
        a = s[0];
        for (x = 0; x < w; x++) { int b = s[x + 1]; hp[x] = 8 * a + fx * (b - a); a = b; }
        for (y = 0; y < h; y++, dst += ds) {
            s += ss; a = s[0];
            for (x = 0; x < w; x++) {
                int b = s[x + 1], hc = 8 * a + fx * (b - a);
                dst[x] = (uint8_t)((8 * hp[x] + fy * (hc - hp[x]) + 32) >> 6);
                hp[x] = hc; a = b;
            }
        }
    }
}

M264_NOINLINE static void chroma_bilinear(uint8_t *restrict dst, int ds, const uint8_t *s, int ss, int w, int h, int fx, int fy) {
    switch (w) {
    case 8: chroma_bilinear_w(dst, ds, s, ss, 8, h, fx, fy); break;
    case 4: chroma_bilinear_w(dst, ds, s, ss, 4, h, fx, fy); break;
    default: chroma_bilinear_w(dst, ds, s, ss, 2, h, fx, fy); break;
    }
}

                static void mc_chroma(const uint8_t *rp, int W, int H, int px, int py, int mvx, int mvy, int w, int h, uint8_t *dst, int dst_st) {
                    int fx = mvx & 7, fy = mvy & 7, x0 = px + (mvx >> 3), y0 = py + (mvy >> 3), x, y;
                    if (fx == 0 && fy == 0) {
                        if (x0 >= 0 && y0 >= 0 && x0 + w <= W && y0 + h <= H) {
                            copy_block(dst, dst_st, rp + (size_t)y0 * W + x0, W, w, h);
                            return;
                        }
                        for (y = 0; y < h; y++) {
                            int sy = y0 + y;
                            const uint8_t *row;
                            if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
                            row = rp + (size_t)sy * W;
                            if (x0 >= 0 && x0 + w <= W) memcpy(dst + (size_t)y * dst_st, row + x0, (size_t)w);
                            else for (x = 0; x < w; x++) {
                                int sx = x0 + x;
                                if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
                                dst[y * dst_st + x] = row[sx];
                            }
                        }
                        return;
                    }
                    {
                        M264_ALIGN(16) uint8_t tmp[16 * 9];
                        const uint8_t *s;
                        int ss;
                        if (x0 >= 0 && x0 + w < W && y0 >= 0 && y0 + h < H) {
                            s = rp + (size_t)y0 * W + x0; ss = W;
                        } else {
                            memset(tmp, 0, sizeof tmp);
                            for (y = 0; y <= h; y++) {
                                int sy = y0 + y;
                                const uint8_t *row;
                                if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
                                row = rp + (size_t)sy * W;
                                for (x = 0; x <= w; x++) {
                                    int sx = x0 + x;
                                    if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
                                    tmp[y * 16 + x] = row[sx];
                                }
                            }
                            s = tmp; ss = 16;
                        }
#if defined(__SSE2__)
                        if (w >= 4) {
                            const __m128i zero = _mm_setzero_si128(), rnd = _mm_set1_epi16(32);
                            const __m128i cA = _mm_set1_epi16((short)((8 - fx) * (8 - fy))), cB = _mm_set1_epi16((short)(fx * (8 - fy)));
                            const __m128i cC = _mm_set1_epi16((short)((8 - fx) * fy)), cD = _mm_set1_epi16((short)(fx * fy));
                            for (y = 0; y < h; y++) {
                                const uint8_t *r0 = s + (size_t)y * ss, *r1 = r0 + ss;
                                uint8_t *out = dst + (size_t)y * dst_st;
                                for (x = 0; x < w; x += (w >= 8 ? 8 : 4)) {
                                    __m128i A, B, C, D, v;
                                    if (w >= 8) { A = mc_load8(r0 + x); B = mc_load8(r0 + x + 1); C = mc_load8(r1 + x); D = mc_load8(r1 + x + 1); }
                                    else { A = mc_load4(r0 + x); B = mc_load4(r0 + x + 1); C = mc_load4(r1 + x); D = mc_load4(r1 + x + 1); }
                                    v = _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(A, zero), cA), _mm_mullo_epi16(_mm_unpacklo_epi8(B, zero), cB));
                                    v = _mm_add_epi16(v, _mm_add_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(C, zero), cC), _mm_mullo_epi16(_mm_unpacklo_epi8(D, zero), cD)));
                                    v = _mm_packus_epi16(_mm_srli_epi16(_mm_add_epi16(v, rnd), 6), zero);
                                    if (w >= 8) mc_store8(out + x, v); else mc_store4(out + x, v);
                                }
                            }
                            return;
                        }
#endif
                        chroma_bilinear(dst, dst_st, s, ss, w, h, fx, fy);
                    }
                }

typedef struct { int avail, ref, mx, my; } nb_t;

static nb_t get_nb(const m264 *d, int l, int ax, int ay) {
    nb_t n; int mbn, i;
    n.avail = 0; n.ref = -1; n.mx = n.my = 0;
    if (ax < 0 || ay < 0 || ax >= d->w4 || ay >= d->mbh * 4) return n;
    mbn = (ay >> 2) * d->mbw + (ax >> 2);
    if (d->mbslice[mbn] != d->sl.slice_id) return n;
    i = ay * d->w4 + ax;
    if (d->ref[l][i] == -2) return n;
    n.avail = 1; n.ref = d->ref[l][i]; n.mx = d->mv[l][i * 2]; n.my = d->mv[l][i * 2 + 1];
    return n;
}

static void mv_pred(const m264 *d, int l, int mbx, int mby, int x, int y, int w, int ref, int shape, int part, int *px, int *py) {
    int ax = mbx * 4 + x, ay = mby * 4 + y, cnt;
    nb_t A = get_nb(d, l, ax - 1, ay), B = get_nb(d, l, ax, ay - 1), C = get_nb(d, l, ax + w, ay - 1);
    if (!C.avail) C = get_nb(d, l, ax - 1, ay - 1);
    if (shape == 1) {
        if (part == 0 && B.ref == ref) { *px = B.mx; *py = B.my; return; }
        if (part == 1 && A.ref == ref) { *px = A.mx; *py = A.my; return; }
    } else if (shape == 2) {
        if (part == 0 && A.ref == ref) { *px = A.mx; *py = A.my; return; }
        if (part == 1 && C.ref == ref) { *px = C.mx; *py = C.my; return; }
    }
    if (!B.avail && !C.avail && A.avail) { *px = A.mx; *py = A.my; return; }
    cnt = (A.ref == ref) + (B.ref == ref) + (C.ref == ref);
    if (cnt == 1) {
        const nb_t *n = A.ref == ref ? &A : B.ref == ref ? &B : &C;
        *px = n->mx; *py = n->my; return;
    }
    *px = median3(A.mx, B.mx, C.mx); *py = median3(A.my, B.my, C.my);
}

static void fill_grid(m264 *d, int l, int mbx, int mby, int x, int y, int w, int h, int ref, int32_t refid, int mx, int my) {
    const int w4 = d->w4, k = (mby * 4 + y) * w4 + mbx * 4 + x;
    int8_t *rp = d->ref[l] + k;
    int32_t *ip = d->refid[l] + k;
    int16_t *mp = d->mv[l] + 2 * k;
    int16_t pair[2];
    uint32_t mv;
    int i, j;
    pair[0] = (int16_t)mx; pair[1] = (int16_t)my;
    memcpy(&mv, pair, sizeof mv);
    for (j = 0; j < h; j++, rp += w4, ip += w4, mp += 2 * w4)
        for (i = 0; i < w; i++) { rp[i] = (int8_t)ref; ip[i] = refid; memcpy(mp + 2 * i, &mv, sizeof mv); }
}

static void fill_mvd(m264 *d, int l, int mbx, int mby, int x, int y, int w, int h, int ax, int ay) {
    const int w4 = d->w4;
    uint8_t *mp = d->mvd[l] + 2 * ((mby * 4 + y) * w4 + mbx * 4 + x);
    int i, j;
    for (j = 0; j < h; j++, mp += 2 * w4)
        for (i = 0; i < w; i++) { mp[2 * i] = (uint8_t)ax; mp[2 * i + 1] = (uint8_t)ay; }
}

static void clear_mvd(m264 *d, int mbx, int mby) {
    int l, j;
    for (l = 0; l < 2; l++) for (j = 0; j < 4; j++)
        memset(d->mvd[l] + ((size_t)(mby * 4 + j) * d->w4 + mbx * 4) * 2, 0, 8);
}

static void fill_noref(m264 *d, int mbx, int mby, int l) {
    fill_grid(d, l, mbx, mby, 0, 0, 4, 4, -1, -1, 0, 0);
}

static void implicit_weights(const m264 *d, int r0, int r1, int *w0, int *w1) {
    const sl_t *s = &d->sl;
    *w0 = s->iw0[r0][r1];
    *w1 = s->iw1[r0][r1];
}

static void mc_one(m264 *d, const pic_t *rp, int px, int py, int mvx, int mvy, int bw, int bh,
                   uint8_t *dl, int dls, uint8_t *dc0, uint8_t *dc1, int dcs) {
    mc_luma(rp, d->w, d->h, px, py, mvx, mvy, bw, bh, dl, dls);
    mc_chroma(rp->p[1], d->cw, d->h / 2, px / 2, py / 2, mvx, mvy, bw / 2, bh / 2, dc0, dcs);
    mc_chroma(rp->p[2], d->cw, d->h / 2, px / 2, py / 2, mvx, mvy, bw / 2, bh / 2, dc1, dcs);
}

static void bipred_avg(uint8_t *dst, int ds, const uint8_t *a, const uint8_t *b, int sw, int sh) {
    int x, y;
    for (y = 0; y < sh; y++, dst += ds, a += 16, b += 16) {
#if defined(__SSE2__)
        if (sw == 16) { _mm_storeu_si128((__m128i *)dst, _mm_avg_epu8(_mm_loadu_si128((const __m128i *)a), _mm_loadu_si128((const __m128i *)b))); continue; }
        if (sw == 8) { mc_store8(dst, _mm_avg_epu8(mc_load8(a), mc_load8(b))); continue; }
        if (sw == 4) { mc_store4(dst, _mm_avg_epu8(mc_load4(a), mc_load4(b))); continue; }
#endif
        for (x = 0; x + 4 <= sw; x += 4) {
            uint32_t av, bv, diff;
            memcpy(&av, a + x, sizeof av);
            memcpy(&bv, b + x, sizeof bv);
            diff = av ^ bv;
            av = (av & bv) + ((diff & 0xfefefefeu) >> 1);
            av += diff & 0x01010101u;
            memcpy(dst + x, &av, sizeof av);
        }
        for (; x < sw; x++) dst[x] = (uint8_t)((a[x] + b[x] + 1) >> 1);
    }
}

static void weighted_pred(uint8_t *dst, int ds, const uint8_t *a, int as, const uint8_t *b, int bs,
                          int sw, int sh, int wa, int wb, int rnd, int shift) {
    int x, y;
#if defined(__SSE2__)
    if (sw >= 4) {
        const __m128i z = _mm_setzero_si128(), wv = _mm_set1_epi32((int)(((uint32_t)(uint16_t)wb << 16) | (uint16_t)wa));
        const __m128i rv = _mm_set1_epi32(rnd), sv = _mm_cvtsi32_si128(shift);
        for (y = 0; y < sh; y++, dst += ds, a += as, b += bs) {
            for (x = 0; x < sw; x += 8) {
                __m128i va = sw >= 8 ? mc_load8(a + x) : mc_load4(a + x), vb = sw >= 8 ? mc_load8(b + x) : mc_load4(b + x);
                __m128i pa = _mm_unpacklo_epi8(va, z), pb = _mm_unpacklo_epi8(vb, z);
                __m128i lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(pa, pb), wv), rv), sv);
                __m128i hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(pa, pb), wv), rv), sv);
                __m128i v = _mm_packus_epi16(_mm_packs_epi32(lo, hi), z);
                if (sw >= 8) mc_store8(dst + x, v); else mc_store4(dst + x, v);
            }
        }
        return;
    }
#endif
    for (y = 0; y < sh; y++, dst += ds, a += as, b += bs)
        for (x = 0; x < sw; x++) {
            int v = (a[x] * wa + b[x] * wb + rnd) >> shift;
            dst[x] = (uint8_t)((unsigned)v > 255 ? (~v >> 31) & 255 : v);
        }
}

static void mc_block(m264 *d, int mbx, int mby, int x, int y, int w, int h) {
    sl_t *s = &d->sl;
    int k = (mby * 4 + y) * d->w4 + mbx * 4 + x;
    int r0 = d->ref[0][k], r1 = d->ref[1][k];
    int px = mbx * 16 + x * 4, py = mby * 16 + y * 4, bw = w * 4, bh = h * 4, pl;
    int wmode = s->type == SL_P ? (s->pps->weighted ? 1 : 0) : s->pps->bipred;
    uint8_t *dst[3]; int dstr[3];
    dst[0] = d->cur->p[0] + (size_t)py * d->w + px;
    dst[1] = d->cur->p[1] + (size_t)(py / 2) * d->cw + px / 2;
    dst[2] = d->cur->p[2] + (size_t)(py / 2) * d->cw + px / 2;
    dstr[0] = d->w; dstr[1] = dstr[2] = d->cw;
    if (r0 >= 0 && r1 >= 0) {
        M264_ALIGN(16) uint8_t t0[3][256];
        M264_ALIGN(16) uint8_t t1[3][256];
        int w0 = 32, w1 = 32;
        mc_one(d, s->list[0][r0], px, py, d->mv[0][k * 2], d->mv[0][k * 2 + 1], bw, bh, t0[0], 16, t0[1], t0[2], 16);
        mc_one(d, s->list[1][r1], px, py, d->mv[1][k * 2], d->mv[1][k * 2 + 1], bw, bh, t1[0], 16, t1[1], t1[2], 16);
        if (wmode == 2) { implicit_weights(d, r0, r1, &w0, &w1); if (w0 == 32 && w1 == 32) wmode = 0; }
        for (pl = 0; pl < 3; pl++) {
            int sw = pl ? bw / 2 : bw, sh = pl ? bh / 2 : bh;
            if (wmode == 1) {
                int lwd = pl ? s->chroma_denom : s->luma_denom;
                int wa = s->weight[0][r0][pl], wb = s->weight[1][r1][pl];
                int off = (s->offset[0][r0][pl] + s->offset[1][r1][pl] + 1) >> 1;
                if (wa != 1 << lwd || wb != 1 << lwd || off) {
                    weighted_pred(dst[pl], dstr[pl], t0[pl], 16, t1[pl], 16, sw, sh, wa, wb,
                                  (1 << lwd) + off * (1 << (lwd + 1)), lwd + 1);
                    continue;
                }
            } else if (wmode == 2) {
                weighted_pred(dst[pl], dstr[pl], t0[pl], 16, t1[pl], 16, sw, sh, w0, w1, 32, 6);
                continue;
            }
            bipred_avg(dst[pl], dstr[pl], t0[pl], t1[pl], sw, sh);
        }
    } else if (r0 >= 0 || r1 >= 0) {
        int l = r0 >= 0 ? 0 : 1, ri = r0 >= 0 ? r0 : r1;
        mc_one(d, s->list[l][ri], px, py, d->mv[l][k * 2], d->mv[l][k * 2 + 1], bw, bh, dst[0], dstr[0], dst[1], dst[2], dstr[1]);
        if (wmode == 1) {
            for (pl = 0; pl < 3; pl++) {
                int sw = pl ? bw / 2 : bw, sh = pl ? bh / 2 : bh;
                int denom = pl ? s->chroma_denom : s->luma_denom;
                int weight = s->weight[l][ri][pl], offset = s->offset[l][ri][pl];
                if (weight == 1 << denom && !offset) continue;
                weighted_pred(dst[pl], dstr[pl], dst[pl], dstr[pl], dst[pl], dstr[pl], sw, sh, weight, 0,
                              (denom ? 1 << (denom - 1) : 0) + offset * (1 << denom), denom);
            }
        }
    }
}

static int min_positive(int a, int b) { return (a >= 0 && b >= 0) ? imin(a, b) : imax(a, b); }

static void direct_pred(m264 *d, int mbx, int mby, int qmask) {
    sl_t *s = &d->sl; const pic_t *col = s->list[1][0]; int inf = d->act.direct8x8;
    int q, i, l, ref[2] = { -1, -1 }, pmv[2][2] = { { 0, 0 }, { 0, 0 } }, zero_pred = 0;
    int first_set = 0, mb_same = (qmask == 15);
    int mr0 = 0, mr1 = 0, mm0x = 0, mm0y = 0, mm1x = 0, mm1y = 0;
    uint8_t dsame = 0;
    if (s->direct_spatial) {
        for (l = 0; l < 2; l++) {
            nb_t A = get_nb(d, l, mbx * 4 - 1, mby * 4), B = get_nb(d, l, mbx * 4, mby * 4 - 1), C = get_nb(d, l, mbx * 4 + 4, mby * 4 - 1);
            if (!C.avail) C = get_nb(d, l, mbx * 4 - 1, mby * 4 - 1);
            ref[l] = min_positive(A.ref, min_positive(B.ref, C.ref));
        }
        if (ref[0] < 0 && ref[1] < 0) { ref[0] = ref[1] = 0; zero_pred = 1; }
        else for (l = 0; l < 2; l++)
            if (ref[l] >= 0) mv_pred(d, l, mbx, mby, 0, 0, 4, ref[l], 0, 0, &pmv[l][0], &pmv[l][1]);
    }
    for (q = 0; q < 4; q++) {
        int qx = (q & 1) * 2, qy = (q >> 1) * 2;
        int q_same = 1, qr0 = 0, qr1 = 0, qm0x = 0, qm0y = 0, qm1x = 0, qm1y = 0;
        if (!(qmask & (1 << q))) continue;
        for (i = 0; i < (inf ? 1 : 4); i++) {
            int bx = inf ? qx : qx + (i & 1), by = inf ? qy : qy + (i >> 1), bsz = inf ? 2 : 1;
            int cx = inf ? (q & 1) * 3 : bx, cy = inf ? (q >> 1) * 3 : by;
            int ci = (mby * 4 + cy) * d->w4 + mbx * 4 + cx;
            int cref = -1, cmx = 0, cmy = 0, r[2], m[2][2];
            int32_t crefid = -1;
            if (col->ref[0][ci] >= 0) {
                cref = col->ref[0][ci]; cmx = col->mv[0][ci * 2]; cmy = col->mv[0][ci * 2 + 1]; crefid = col->refid[0][ci];
            } else if (col->ref[1][ci] >= 0) {
                cref = col->ref[1][ci]; cmx = col->mv[1][ci * 2]; cmy = col->mv[1][ci * 2 + 1]; crefid = col->refid[1][ci];
            }
            if (s->direct_spatial) {
                int colzero = cref == 0 && iabs(cmx) <= 1 && iabs(cmy) <= 1;
                for (l = 0; l < 2; l++) {
                    r[l] = ref[l];
                    if (r[l] < 0 || zero_pred || (r[l] == 0 && colzero)) m[l][0] = m[l][1] = 0;
                    else { m[l][0] = pmv[l][0]; m[l][1] = pmv[l][1]; }
                }
            } else {
                int r0 = 0, j;
                if (cref >= 0) for (j = 0; j < s->nref[0]; j++) if (s->list[0][j]->serial == crefid) { r0 = j; break; }
                r[0] = r0; r[1] = 0;
                if (s->dsf_zero[r0]) { m[0][0] = cmx; m[0][1] = cmy; m[1][0] = m[1][1] = 0; }
                else {
                    int dsf = s->dsf[r0];
                    m[0][0] = (dsf * cmx + 128) >> 8; m[0][1] = (dsf * cmy + 128) >> 8;
                    m[1][0] = m[0][0] - cmx; m[1][1] = m[0][1] - cmy;
                }
            }
            if (i == 0) {
                qr0 = r[0]; qr1 = r[1]; qm0x = m[0][0]; qm0y = m[0][1]; qm1x = m[1][0]; qm1y = m[1][1];
                if (!first_set) {
                    mr0 = qr0; mr1 = qr1; mm0x = qm0x; mm0y = qm0y; mm1x = qm1x; mm1y = qm1y; first_set = 1;
                } else if (qr0 != mr0 || qr1 != mr1 || qm0x != mm0x || qm0y != mm0y || qm1x != mm1x || qm1y != mm1y) {
                    mb_same = 0;
                }
            } else if (r[0] != qr0 || r[1] != qr1 || m[0][0] != qm0x || m[0][1] != qm0y || m[1][0] != qm1x || m[1][1] != qm1y) {
                q_same = 0; mb_same = 0;
            }
            for (l = 0; l < 2; l++)
                fill_grid(d, l, mbx, mby, bx, by, bsz, bsz, r[l], r[l] >= 0 ? s->list[l][r[l]]->serial : -1, m[l][0], m[l][1]);
        }
        if (q_same) dsame |= (uint8_t)(1 << q);
    }
    if (mb_same) dsame |= 16;
    d->direct_same = dsame;
}

static void mc_direct(m264 *d, int mbx, int mby, int qmask) {
    int q, i;
    if (qmask == 15 && (d->direct_same & 16)) {
        mc_block(d, mbx, mby, 0, 0, 4, 4);
        return;
    }
    for (q = 0; q < 4; q++) {
        int qx = (q & 1) * 2, qy = (q >> 1) * 2;
        if (!(qmask & (1 << q))) continue;
        if (d->act.direct8x8 || (d->direct_same & (1 << q))) mc_block(d, mbx, mby, qx, qy, 2, 2);
        else for (i = 0; i < 4; i++) mc_block(d, mbx, mby, qx + (i & 1), qy + (i >> 1), 1, 1);
    }
}

static int cbin(m264 *d, unsigned ctx) { return m264_cabac_bin(&d->cabac, ctx); }
static int cbyp(m264 *d) { return m264_cabac_bypass(&d->cabac); }

static int mb_av(const m264 *d, int mbn) { return d->mbslice[mbn] == d->sl.slice_id; }

static int cabac_skip_flag(m264 *d, int mbx, int mby) {
    int mbn = mby * d->mbw + mbx, ctx = 0;
    if (mbx > 0 && mb_av(d, mbn - 1) && !d->mbskip[mbn - 1]) ctx++;
    if (mby > 0 && mb_av(d, mbn - d->mbw) && !d->mbskip[mbn - d->mbw]) ctx++;
    return cbin(d, (d->sl.type == SL_B ? 24u : 11u) + (unsigned)ctx);
}

static int cabac_intra_type(m264 *d, int base, int islice, int mbx, int mby) {
    int st = base, t, mbn = mby * d->mbw + mbx;
    if (islice) {
        int ctx = 0;
        if (mbx > 0 && mb_av(d, mbn - 1) && d->mbi16pcm[mbn - 1]) ctx++;
        if (mby > 0 && mb_av(d, mbn - d->mbw) && d->mbi16pcm[mbn - d->mbw]) ctx++;
        if (!cbin(d, (unsigned)(st + ctx))) return 0;
        st += 2;
    } else if (!cbin(d, (unsigned)st)) return 0;
    if (m264_cabac_terminate(&d->cabac) > 0) return 25;
    t = 1 + 12 * cbin(d, (unsigned)(st + 1));
    if (cbin(d, (unsigned)(st + 2))) t += 4 + 4 * cbin(d, (unsigned)(st + 2 + islice));
    t += 2 * cbin(d, (unsigned)(st + 3 + islice));
    t += cbin(d, (unsigned)(st + 3 + 2 * islice));
    return t;
}

static int cabac_mb_type(m264 *d, int mbx, int mby) {
    int mbn = mby * d->mbw + mbx;
    if (d->sl.type == SL_I) return cabac_intra_type(d, 3, 1, mbx, mby);
    if (d->sl.type == SL_P) {
        if (!cbin(d, 14)) {
            if (!cbin(d, 15)) return 3 * cbin(d, 16);
            return 2 - cbin(d, 17);
        }
        return 5 + cabac_intra_type(d, 17, 0, mbx, mby);
    } else {
        int ctx = 0, bits;
        if (mbx > 0 && mb_av(d, mbn - 1) && !(d->mbdirect[mbn - 1] & 0x10)) ctx++;
        if (mby > 0 && mb_av(d, mbn - d->mbw) && !(d->mbdirect[mbn - d->mbw] & 0x10)) ctx++;
        if (!cbin(d, 27u + (unsigned)ctx)) return 0;
        if (!cbin(d, 27 + 3)) return 1 + cbin(d, 27 + 5);
        bits = cbin(d, 27 + 4) << 3;
        bits |= cbin(d, 27 + 5) << 2;
        bits |= cbin(d, 27 + 5) << 1;
        bits |= cbin(d, 27 + 5);
        if (bits < 8) return bits + 3;
        if (bits == 13) return 23 + cabac_intra_type(d, 32, 0, mbx, mby);
        if (bits == 14) return 11;
        if (bits == 15) return 22;
        bits = (bits << 1) | cbin(d, 27 + 5);
        return bits - 4;
    }
}

static int cabac_sub_type(m264 *d) {
    if (d->sl.type == SL_P) {
        if (cbin(d, 21)) return 0;
        if (!cbin(d, 22)) return 1;
        if (cbin(d, 23)) return 2;
        return 3;
    } else {
        int t;
        if (!cbin(d, 36)) return 0;
        if (!cbin(d, 37)) return 1 + cbin(d, 39);
        t = 3;
        if (cbin(d, 38)) {
            if (cbin(d, 39)) return 11 + cbin(d, 39);
            t += 4;
        }
        t += 2 * cbin(d, 39);
        t += cbin(d, 39);
        return t;
    }
}

static int cabac_ref_idx(m264 *d, int l, int mbx, int mby, int x, int y, const int8_t qref[2][4], int qdir) {
    int mbn = mby * d->mbw + mbx, ra = -1, rb = -1, da = 0, db = 0, ctx, ref = 0;
    if (x > 0) { int q = (y >> 1) * 2 + ((x - 1) >> 1); ra = qref[l][q]; da = (qdir >> q) & 1; }
    else if (mbx > 0 && mb_av(d, mbn - 1)) {
        ra = d->ref[l][(mby * 4 + y) * d->w4 + mbx * 4 - 1]; da = (d->mbdirect[mbn - 1] >> ((y >> 1) * 2 + 1)) & 1;
    }
    if (y > 0) { int q = ((y - 1) >> 1) * 2 + (x >> 1); rb = qref[l][q]; db = (qdir >> q) & 1; }
    else if (mby > 0 && mb_av(d, mbn - d->mbw)) {
        rb = d->ref[l][(mby * 4 - 1) * d->w4 + mbx * 4 + x]; db = (d->mbdirect[mbn - d->mbw] >> (2 + (x >> 1))) & 1;
    }
    ctx = (ra > 0 && !da) + 2 * (rb > 0 && !db);
    while (cbin(d, 54u + (unsigned)ctx)) {
        ref++; ctx = (ctx >> 2) + 4;
        if (ref >= 32) { d->cabac.error = 1; break; }
    }
    return ref;
}

static int mvd_nb(const m264 *d, int l, int mbx, int mby, int x, int y, int comp) {
    int ax = mbx * 4 + x, ay = mby * 4 + y;
    if (ax < 0 || ay < 0) return 0;
    if (d->mbslice[(ay >> 2) * d->mbw + (ax >> 2)] != d->sl.slice_id) return 0;
    return d->mvd[l][((size_t)ay * d->w4 + ax) * 2 + comp];
}

static int cabac_mvd_comp(m264 *d, int ctxbase, int sum, int *absout) {
    int mvd, ctx = sum < 3 ? 0 : sum > 32 ? 2 : 1;
    if (!cbin(d, (unsigned)(ctxbase + ctx))) { *absout = 0; return 0; }
    mvd = 1; ctxbase += 3;
    while (mvd < 9 && cbin(d, (unsigned)ctxbase)) {
        if (mvd < 4) ctxbase++;
        mvd++;
    }
    if (mvd >= 9) {
        int k = 3;
        while (cbyp(d)) {
            mvd += 1 << k; k++;
            if (k > 24) { d->cabac.error = 1; break; }
        }
        while (k--) mvd += cbyp(d) << k;
    }
    *absout = mvd < 255 ? mvd : 255;
    return cbyp(d) ? -mvd : mvd;
}

static void rd_mvd(m264 *d, br_t *b, int l, int mbx, int mby, int x, int y, int *dx, int *dy, int *ax, int *ay) {
    if (!d->use_cabac) { *dx = br_se(b); *dy = br_se(b); *ax = *ay = 0; return; }
    *dx = cabac_mvd_comp(d, 40, mvd_nb(d, l, mbx, mby, x - 1, y, 0) + mvd_nb(d, l, mbx, mby, x, y - 1, 0), ax);
    *dy = cabac_mvd_comp(d, 47, mvd_nb(d, l, mbx, mby, x - 1, y, 1) + mvd_nb(d, l, mbx, mby, x, y - 1, 1), ay);
}

static int rd_ref(m264 *d, br_t *b, int l, int mbx, int mby, int x, int y, const int8_t qref[2][4], int qdir) {
    int nref = d->sl.nref[l];
    if (nref == 1) return 0;
    if (d->use_cabac) return cabac_ref_idx(d, l, mbx, mby, x, y, qref, qdir);
    if (nref == 2) return !br_get1(b);
    return (int)br_ue(b);
}

static int rd_t8flag(m264 *d, br_t *b, int mbx, int mby) {
    int mbn = mby * d->mbw + mbx, ctx = 0;
    if (!d->use_cabac) return (int)br_get1(b);
    if (mbx > 0 && mb_av(d, mbn - 1) && d->mbt8[mbn - 1]) ctx++;
    if (mby > 0 && mb_av(d, mbn - d->mbw) && d->mbt8[mbn - d->mbw]) ctx++;
    return cbin(d, 399u + (unsigned)ctx);
}

static int rd_ipm(m264 *d, br_t *b, int pm) {
    int mode;
    if (!d->use_cabac) {
        if (br_get1(b)) return pm;
        mode = (int)br_get(b, 3);
    } else {
        if (cbin(d, 68)) return pm;
        mode = cbin(d, 69);
        mode |= cbin(d, 69) << 1;
        mode |= cbin(d, 69) << 2;
    }
    return mode < pm ? mode : mode + 1;
}

static int rd_cmode(m264 *d, br_t *b, int mbx, int mby) {
    int mbn = mby * d->mbw + mbx, ctx = 0;
    if (!d->use_cabac) return (int)br_ue(b);
    if (mbx > 0 && mb_av(d, mbn - 1) && d->mbcmode[mbn - 1]) ctx++;
    if (mby > 0 && mb_av(d, mbn - d->mbw) && d->mbcmode[mbn - d->mbw]) ctx++;
    if (!cbin(d, 64u + (unsigned)ctx)) return 0;
    if (!cbin(d, 64 + 3)) return 1;
    if (!cbin(d, 64 + 3)) return 2;
    return 3;
}

static int rd_cbp(m264 *d, br_t *b, int mbx, int mby, int intra) {
    int mbn = mby * d->mbw + mbx, a, t, cbp, ctx;
    if (!d->use_cabac) {
        uint32_t c = br_ue(b);
        if (c > 47) return -1;
        return intra ? cbp_intra[c] : cbp_inter[c];
    }
    a = (mbx > 0 && mb_av(d, mbn - 1)) ? d->mbcbp[mbn - 1] : 0x0f;
    t = (mby > 0 && mb_av(d, mbn - d->mbw)) ? d->mbcbp[mbn - d->mbw] : 0x0f;
    ctx = !(a & 2) + 2 * !(t & 4);
    cbp = cbin(d, 73u + (unsigned)ctx);
    ctx = !(cbp & 1) + 2 * !(t & 8);
    cbp |= cbin(d, 73u + (unsigned)ctx) << 1;
    ctx = !(a & 8) + 2 * !(cbp & 1);
    cbp |= cbin(d, 73u + (unsigned)ctx) << 2;
    ctx = !(cbp & 4) + 2 * !(cbp & 2);
    cbp |= cbin(d, 73u + (unsigned)ctx) << 3;
    ctx = ((a >> 4) & 3 ? 1 : 0) + 2 * ((t >> 4) & 3 ? 1 : 0);
    if (cbin(d, 77u + (unsigned)ctx)) {
        ctx = 4 + (((a >> 4) & 3) == 2) + 2 * (((t >> 4) & 3) == 2);
        cbp |= (1 + cbin(d, 77u + (unsigned)ctx)) << 4;
    }
    return cbp;
}

static int rd_dqp(m264 *d, br_t *b) {
    int val, ctx;
    if (!d->use_cabac) return br_se(b);
    if (!cbin(d, 60u + (d->last_dqp != 0))) return 0;
    val = 1; ctx = 2;
    while (cbin(d, 60u + (unsigned)ctx)) {
        ctx = 3; val++;
        if (val > 104) { d->cabac.error = 1; break; }
    }
    return (val & 1) ? (val + 1) >> 1 : -((val + 1) >> 1);
}

static const uint8_t sig8[63] = {
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5,
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9,10, 9, 8, 7,
    7, 6,11,12,13,11, 6, 7, 8, 9,14,10, 9, 8, 6,11,
   12,13,11, 6, 9,14,10, 9,11,12,13,11,14,10,12 };
static const uint8_t last8[63] = {
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8 };
static const uint16_t cat_cbf[5] = { 85, 89, 93, 97, 101 };
static const uint16_t cat_sig[6] = { 105, 120, 134, 149, 152, 402 };
static const uint16_t cat_last[6] = { 166, 181, 195, 210, 213, 417 };
static const uint16_t cat_abs[6] = { 227, 237, 247, 257, 266, 426 };

static int cabac_residual_raw(m264 *d, int cat, int cbf_inc, int maxn, uint8_t *pos_out, int *lev_out) {
    int n = 0, i, maxsig = maxn - 1, eq1 = 0, gt1 = 0;
    unsigned sigb = cat_sig[cat], lastb = cat_last[cat], absb = cat_abs[cat];
    unsigned gt1max = 4u - (cat == 3), ctx1 = absb + 5u;
    m264_cabac *c = &d->cabac;
    uint32_t range = c->range, val = c->val;
    int bits = c->bits;
    size_t pos = c->pos, size = c->size;
    const uint8_t *data = c->data;
    uint8_t *state = c->state;

#define CR_REFILL() do { \
    uint32_t _v; \
    if (pos + 2 <= size) _v = ((uint32_t)data[pos] << 8) | data[pos + 1]; \
    else { uint32_t _hi = pos < size ? data[pos] : 0, _lo = pos + 1 < size ? data[pos + 1] : 0; _v = (_hi << 8) | _lo; } \
    val = (val << 16) | _v; bits += 16; pos += 2; \
} while (0)

#define CR_BIN(ctx, out) do { \
    uint8_t *_sp = &state[(ctx) & (M264_CABAC_CONTEXTS - 1)]; \
    unsigned _s = *_sp; \
    uint32_t _lps = m264_cabac_lps[((_s >> 1) << 2) | ((range >> 6) & 3)]; \
    uint32_t _r = range - _lps, _sc = _r << bits; \
    if (val < _sc) { \
        (out) = (int)(_s & 1); \
        *_sp = m264_cabac_next_mps[_s]; \
        if (_r >= 256) range = _r; \
        else { unsigned _n = m264_cabac_norm[_r]; range = _r << _n; bits -= (int)_n; if (bits < 8) CR_REFILL(); } \
    } else { \
        (out) = (int)((_s & 1) ^ 1); \
        val -= _sc; \
        *_sp = m264_cabac_next_lps[_s]; \
        { unsigned _n = m264_cabac_norm[_lps]; range = _lps << _n; bits -= (int)_n; if (bits < 8) CR_REFILL(); } \
    } \
} while (0)

#define CR_BYP(out) do { \
    uint32_t _sc; (out) = 0; \
    bits--; _sc = range << bits; \
    if (val >= _sc) { val -= _sc; (out) = 1; } \
    if (bits < 8) CR_REFILL(); \
} while (0)

    if (cbf_inc >= 0) {
        int cbf;
        CR_BIN(cat_cbf[cat] + (unsigned)cbf_inc, cbf);
        if (!cbf) {
            c->range = range; c->val = val; c->bits = bits; c->pos = pos;
            return 0;
        }
    }
    if (cat == 5) {
        for (i = 0; i < maxsig; i++) {
            int sig, last;
            CR_BIN(sigb + sig8[i], sig);
            if (sig) {
                pos_out[n++] = (uint8_t)i;
                CR_BIN(lastb + last8[i], last);
                if (last) break;
            }
        }
    } else if (cat == 3) {
        for (i = 0; i < maxsig; i++) {
            unsigned si = (unsigned)imin(i, 2);
            int sig, last;
            CR_BIN(sigb + si, sig);
            if (sig) {
                pos_out[n++] = (uint8_t)i;
                CR_BIN(lastb + si, last);
                if (last) break;
            }
        }
    } else {
        for (i = 0; i < maxsig; i++) {
            int sig, last;
            CR_BIN(sigb + (unsigned)i, sig);
            if (sig) {
                pos_out[n++] = (uint8_t)i;
                CR_BIN(lastb + (unsigned)i, last);
                if (last) break;
            }
        }
    }
    if (i == maxsig) pos_out[n++] = (uint8_t)maxsig;
    for (i = n - 1; i >= 0; i--) {
        int level, b0, sign;
        CR_BIN(absb + (unsigned)(gt1 ? 0 : imin(4, 1 + eq1)), b0);
        if (!b0) { level = 1; eq1++; }
        else {
            unsigned ctx = ctx1 + (gt1 < (int)gt1max ? (unsigned)gt1 : gt1max);
            int b1;
            level = 2;
            while (level < 15) {
                CR_BIN(ctx, b1);
                if (!b1) break;
                level++;
            }
            if (level >= 15) {
                int k = 0, suf = 0, by;
                for (;;) {
                    CR_BYP(by);
                    if (!by) break;
                    suf += 1 << k; k++;
                    if (k > 24) { c->error = 1; break; }
                }
                while (k--) { CR_BYP(by); suf += by << k; }
                level = 15 + suf;
            }
            gt1++;
        }
        CR_BYP(sign);
        lev_out[i] = sign ? -level : level;
    }
    c->range = range; c->val = val; c->bits = bits; c->pos = pos;
#undef CR_REFILL
#undef CR_BIN
#undef CR_BYP
    return m264_cabac_err(c) ? 0 : n;
}

static int cbf_y(const m264 *d, int xa, int ya, int intra) {
    int mbn;
    if (xa < 0 || ya < 0) return intra;
    mbn = (ya >> 2) * d->mbw + (xa >> 2);
    if (d->mbslice[mbn] != d->sl.slice_id) return intra;
    return d->nzy[(size_t)ya * d->w4 + xa] != 0;
}

static int cbf_c(const m264 *d, int pl, int xa, int ya, int intra) {
    int mbn;
    if (xa < 0 || ya < 0) return intra;
    mbn = (ya >> 1) * d->mbw + (xa >> 1);
    if (d->mbslice[mbn] != d->sl.slice_id) return intra;
    return d->nzc[pl][(size_t)ya * d->mbw * 2 + xa] != 0;
}

static int cbf_dc(const m264 *d, int mbx, int mby, int bit, int intra) {
    int mbn = mby * d->mbw + mbx, a = intra, t = intra;
    if (mbx > 0 && mb_av(d, mbn - 1)) a = (d->mbdc[mbn - 1] >> bit) & 1;
    if (mby > 0 && mb_av(d, mbn - d->mbw)) t = (d->mbdc[mbn - d->mbw] >> bit) & 1;
    return a + 2 * t;
}

static int nc_y(const m264 *d, int xa, int ya) {
    int nA = -1, nB = -1, sid = d->sl.slice_id;
    if (xa > 0 && d->mbslice[(ya >> 2) * d->mbw + ((xa - 1) >> 2)] == sid) nA = d->nzy[ya * d->w4 + xa - 1];
    if (ya > 0 && d->mbslice[((ya - 1) >> 2) * d->mbw + (xa >> 2)] == sid) nB = d->nzy[(ya - 1) * d->w4 + xa];
    return (nA >= 0 && nB >= 0) ? (nA + nB + 1) >> 1 : nA >= 0 ? nA : nB >= 0 ? nB : 0;
}
static int nc_c(const m264 *d, int pl, int xa, int ya) {
    int nA = -1, nB = -1, sid = d->sl.slice_id, cw2 = d->mbw * 2;
    if (xa > 0 && d->mbslice[(ya >> 1) * d->mbw + ((xa - 1) >> 1)] == sid) nA = d->nzc[pl][ya * cw2 + xa - 1];
    if (ya > 0 && d->mbslice[((ya - 1) >> 1) * d->mbw + (xa >> 1)] == sid) nB = d->nzc[pl][(ya - 1) * cw2 + xa];
    return (nA >= 0 && nB >= 0) ? (nA + nB + 1) >> 1 : nA >= 0 ? nA : nB >= 0 ? nB : 0;
}

static int pred_ipm(const m264 *d, int xa, int ya) {
    int sid = d->sl.slice_id, cons = d->sl.pps->constrained, a, b;
    int mbA, mbB;
    if (xa <= 0 || ya <= 0) return 2;
    mbA = (ya >> 2) * d->mbw + ((xa - 1) >> 2); mbB = ((ya - 1) >> 2) * d->mbw + (xa >> 2);
    if (d->mbslice[mbA] != sid || d->mbslice[mbB] != sid) return 2;
    if (cons && (!d->mbintra[mbA] || !d->mbintra[mbB])) return 2;
    a = d->ipm[ya * d->w4 + xa - 1]; b = d->ipm[(ya - 1) * d->w4 + xa];
    return imin(a, b);
}

static void set_nz_zero(m264 *d, int mbx, int mby) {
    int j, pl;
    for (j = 0; j < 4; j++) memset(d->nzy + (size_t)(mby * 4 + j) * d->w4 + mbx * 4, 0, 4);
    for (pl = 0; pl < 2; pl++) for (j = 0; j < 2; j++) memset(d->nzc[pl] + (size_t)(mby * 2 + j) * d->mbw * 2 + mbx * 2, 0, 2);
}

static void set_ipm(m264 *d, int mbx, int mby, int v) {
    int j; for (j = 0; j < 4; j++) memset(d->ipm + (size_t)(mby * 4 + j) * d->w4 + mbx * 4, v, 4);
}

static void common_mb_init(m264 *d, int mbx, int mby, int intra) {
    int mbn = mby * d->mbw + mbx;
    d->mbt8[mbn] = 0;
    d->mbslice[mbn] = d->sl.slice_id;
    d->mbintra[mbn] = (uint8_t)intra;
    d->mbdbk[mbn] = (uint8_t)d->sl.dbk_idc;
    d->mboa[mbn] = (int8_t)d->sl.offa; d->mbob[mbn] = (int8_t)d->sl.offb;
    d->mbskip[mbn] = 0; d->mbdirect[mbn] = 0; d->mbcbp[mbn] = 0; d->mbdc[mbn] = 0; d->mbcmode[mbn] = 0; d->mbi16pcm[mbn] = 0;
    d->mbuni[mbn] = 0;
    if (d->use_cabac) clear_mvd(d, mbx, mby);
}

static int skip_mb(m264 *d, int mbx, int mby) {
    sl_t *s = &d->sl; int mbn = mby * d->mbw + mbx, ax = mbx * 4, ay = mby * 4;
    common_mb_init(d, mbx, mby, 0);
    d->mbskip[mbn] = 1;
    set_mbqp(d, mbn, d->qp); d->last_dqp = 0; d->nzm[mbn] = 0;
    set_nz_zero(d, mbx, mby); set_ipm(d, mbx, mby, 2);
    if (s->type == SL_P) {
        int px, py;
        nb_t A = get_nb(d, 0, ax - 1, ay), B = get_nb(d, 0, ax, ay - 1);
        if (!A.avail || !B.avail || (A.ref == 0 && !A.mx && !A.my) || (B.ref == 0 && !B.mx && !B.my)) px = py = 0;
        else mv_pred(d, 0, mbx, mby, 0, 0, 4, 0, 0, 0, &px, &py);
        fill_grid(d, 0, mbx, mby, 0, 0, 4, 4, 0, s->list[0][0]->serial, px, py);
        fill_noref(d, mbx, mby, 1);
        d->mbuni[mbn] = 1;
        mc_block(d, mbx, mby, 0, 0, 4, 4);
    } else {
        d->mbdirect[mbn] = 0x1f;
        direct_pred(d, mbx, mby, 15);
        d->mbuni[mbn] = (d->direct_same & 16) ? 1 : 0;
        mc_direct(d, mbx, mby, 15);
    }
    return M264_NONE;
}

typedef struct {
    int lc[16][16], dcy[16], ccdc[2][4], cac[2][4][16], l8[4][64];
    uint8_t has[16], has8[4], chas[2][4];
} mbres_t;

static int parse_residual(m264 *d, br_t *b, int mbx, int mby, int intra, int i16, int t8, int cbp, int qp, mbres_t *r) {
    int mbn = mby * d->mbw + mbx, pl, blk, k, i, tc, lev[64], qpc[2], cab = d->use_cabac;
    uint8_t pos[64];
    const int32_t *dqY = d->dq4[intra ? 0 : 3][qp], *dqC[2], *dq8 = d->dq8[intra ? 0 : 1][qp];
    memset(r->has, 0, sizeof r->has);
    memset(r->has8, 0, sizeof r->has8);
    memset(r->chas, 0, sizeof r->chas);
    for (pl = 0; pl < 2; pl++) {
        int qi = clip3(0, 51, qp + d->sl.pps->cqp_off[pl]);
        qpc[pl] = qi < 30 ? qi : qpc_tab[qi - 30];
        dqC[pl] = d->dq4[(intra ? 1 : 4) + pl][qpc[pl]];
    }
    if (i16) {
        if (cab) {
            tc = cabac_residual_raw(d, 0, cbf_dc(d, mbx, mby, 0, intra), 16, pos, lev);
            if (tc) d->mbdc[mbn] |= 1;
        } else {
            tc = cavlc_block(d, b, nc_y(d, mbx * 4, mby * 4), 16, lev, pos);
            if (tc < 0) return fail(d, "CAVLC error (luma DC)", M264_ERROR);
        }
        memset(r->dcy, 0, sizeof r->dcy);
        for (k = 0; k < tc; k++) r->dcy[zz4[pos[k]]] = lev[k];
    }
    if (t8) {
        int k8;
        for (k8 = 0; k8 < 4; k8++) {
            int xb = mbx * 4 + (k8 & 1) * 2, yb = mby * 4 + (k8 >> 1) * 2;
            if (cab) {
                tc = 0;
                if (cbp & (1 << k8)) {
                    tc = cabac_residual_raw(d, 5, -1, 64, pos, lev);
                    if (tc == 1 && pos[0] == 0) {
                        int val = (lev[0] * dq8[0] + 32) >> 6;
                        r->l8[k8][0] = val;
                        if (val) r->has8[k8] = 2;
                    } else if (tc > 0) {
                        int has = 0;
                        memset(r->l8[k8], 0, sizeof r->l8[k8]);
                        for (k = 0; k < tc; k++) {
                            int rr = zz8[pos[k]];
                            int val = (lev[k] * dq8[rr] + 32) >> 6;
                            r->l8[k8][rr] = val;
                            has |= val;
                        }
                        if (has) r->has8[k8] = 1;
                    }
                }
                for (i = 0; i < 4; i++) d->nzy[(size_t)(yb + (i >> 1)) * d->w4 + xb + (i & 1)] = (uint8_t)tc;
            } else {
                if (cbp & (1 << k8)) {
                    int has = 0;
                    memset(r->l8[k8], 0, sizeof r->l8[k8]);
                    for (i = 0; i < 4; i++) {
                        int xa = xb + (i & 1), ya = yb + (i >> 1);
                        tc = cavlc_block(d, b, nc_y(d, xa, ya), 16, lev, pos);
                        if (tc < 0) return fail(d, "CAVLC error (luma 8x8)", M264_ERROR);
                        for (k = 0; k < tc; k++) {
                            int rr = zz8[4 * pos[k] + i];
                            int val = (lev[k] * dq8[rr] + 32) >> 6;
                            r->l8[k8][rr] = val;
                            has |= val;
                        }
                        d->nzy[ya * d->w4 + xa] = (uint8_t)tc;
                    }
                    if (has) r->has8[k8] = 1;
                } else {
                    for (i = 0; i < 4; i++) d->nzy[(size_t)(yb + (i >> 1)) * d->w4 + xb + (i & 1)] = 0;
                }
            }
        }
    } else if (cbp & 15) {
        for (blk = 0; blk < 16; blk++) {
            int bx = blk_x[blk], by = blk_y[blk], xa = mbx * 4 + bx, ya = mby * 4 + by;
            tc = 0;
            if (cbp & (1 << (blk >> 2))) {
                int maxn = i16 ? 15 : 16, off = i16 ? 1 : 0;
                if (cab) tc = cabac_residual_raw(d, i16 ? 1 : 2, cbf_y(d, xa - 1, ya, intra) + 2 * cbf_y(d, xa, ya - 1, intra), maxn, pos, lev);
                else {
                    tc = cavlc_block(d, b, nc_y(d, xa, ya), maxn, lev, pos);
                    if (tc < 0) return fail(d, "CAVLC error (luma)", M264_ERROR);
                }
                if (tc == 1 && pos[0] == 0 && !i16) {
                    int val = (lev[0] * dqY[0] + 8) >> 4;
                    r->lc[by * 4 + bx][0] = val;
                    if (val) r->has[by * 4 + bx] = 2;
                } else if (tc > 0) {
                    int *dst = r->lc[by * 4 + bx], has = 0;
                    memset(dst, 0, 16 * sizeof(int));
                    for (k = 0; k < tc; k++) {
                        int rr = zz4[pos[k] + off];
                        int val = (lev[k] * dqY[rr] + 8) >> 4;
                        dst[rr] = val;
                        has |= val;
                    }
                    if (has) r->has[by * 4 + bx] = 1;
                }
            }
            d->nzy[ya * d->w4 + xa] = (uint8_t)tc;
        }
    } else {
        for (i = 0; i < 4; i++) memset(d->nzy + (size_t)(mby * 4 + i) * d->w4 + mbx * 4, 0, 4);
    }
    if (cbp >> 4) {
        for (pl = 0; pl < 2; pl++) {
            if (cab) {
                tc = cabac_residual_raw(d, 3, cbf_dc(d, mbx, mby, 1 + pl, intra), 4, pos, lev);
                if (tc) d->mbdc[mbn] |= (uint8_t)(2 << pl);
            } else {
                tc = cavlc_block(d, b, -1, 4, lev, pos);
                if (tc < 0) return fail(d, "CAVLC error (chroma DC)", M264_ERROR);
            }
            memset(r->ccdc[pl], 0, sizeof r->ccdc[pl]);
            for (k = 0; k < tc; k++) r->ccdc[pl][pos[k]] = lev[k];
        }
    }
    if ((cbp >> 4) == 2) {
        for (pl = 0; pl < 2; pl++) for (blk = 0; blk < 4; blk++) {
            int xa = mbx * 2 + (blk & 1), ya = mby * 2 + (blk >> 1);
            if (cab) tc = cabac_residual_raw(d, 4, cbf_c(d, pl, xa - 1, ya, intra) + 2 * cbf_c(d, pl, xa, ya - 1, intra), 15, pos, lev);
            else {
                tc = cavlc_block(d, b, nc_c(d, pl, xa, ya), 15, lev, pos);
                if (tc < 0) return fail(d, "CAVLC error (chroma AC)", M264_ERROR);
            }
            if (tc > 0) {
                int *dst = r->cac[pl][blk], has = 0;
                memset(dst, 0, 16 * sizeof(int));
                for (k = 0; k < tc; k++) {
                    int rr = zz4[pos[k] + 1];
                    int val = (lev[k] * dqC[pl][rr] + 8) >> 4;
                    dst[rr] = val;
                    has |= val;
                }
                if (has) r->chas[pl][blk] = 1;
            }
            d->nzc[pl][ya * d->mbw * 2 + xa] = (uint8_t)tc;
        }
    } else {
        for (pl = 0; pl < 2; pl++) for (i = 0; i < 2; i++)
            memset(d->nzc[pl] + (size_t)(mby * 2 + i) * d->mbw * 2 + mbx * 2, 0, 2);
    }
    if (cab && m264_cabac_err(&d->cabac)) return fail(d, "CABAC error (residual)", M264_ERROR);
    if (i16) {
        luma_dc_inv(r->dcy, qp, dqY[0] >> (qp / 6));
        for (k = 0; k < 16; k++) {
            if (r->dcy[k]) {
                r->lc[k][0] = r->dcy[k];
                if (!r->has[k]) r->has[k] = 2;
            }
        }
    }
    if (cbp >> 4) for (pl = 0; pl < 2; pl++) {
        int *c = r->ccdc[pl], f0 = c[0] + c[1] + c[2] + c[3], f1 = c[0] - c[1] + c[2] - c[3];
        int f2 = c[0] + c[1] - c[2] - c[3], f3 = c[0] - c[1] - c[2] + c[3];
        int qs = qpc[pl] / 6, ls = dqC[pl][0] >> qs;
        int g[4], q; g[0] = f0; g[1] = f1; g[2] = f2; g[3] = f3;
        for (q = 0; q < 4; q++) {
            int dc = (int)(((int64_t)g[q] * ls * (1 << qs)) >> 5);
            if (dc) {
                r->cac[pl][q][0] = dc;
                if (!r->chas[pl][q]) r->chas[pl][q] = 2;
            }
        }
    }
    return M264_NONE;
}

static const uint8_t b_pair_pm[9][2] = { {1,1}, {2,2}, {1,2}, {2,1}, {1,3}, {2,3}, {3,1}, {3,2}, {3,3} };
static const uint8_t b_sub_pm[13] = { 0, 1, 2, 3, 1, 1, 2, 2, 3, 3, 1, 2, 3 };
static const int8_t b_sub_shape[13] = { -1, 0, 0, 0, 1, 2, 1, 2, 1, 2, 3, 3, 3 };

static int decode_mb(m264 *d, br_t *b, int mbx, int mby, int mbt) {
    sl_t *s = &d->sl;
    int mbn = mby * d->mbw + mbx, W = d->w, CW = d->cw, i, j, pl, blk;
    int intra, i16 = 0, i16mode = 0, cmode = 0, cbp = 0, qp, nI4 = 0, t8 = 0, ipmode[16];
    mbres_t r;
    uint8_t *Y, *C[2];
    int avL, avT, avTL, avTR, cons = s->pps->constrained;

    if (s->type == SL_I) intra = 1;
    else if (s->type == SL_P) { intra = mbt >= 5; if (intra) mbt -= 5; }
    else { intra = mbt >= 23; if (intra) mbt -= 23; }
    if (mbt < 0 || (intra && mbt > 25)) return fail(d, "bad mb_type", M264_ERROR);
    common_mb_init(d, mbx, mby, intra);
    Y = d->cur->p[0] + (size_t)mby * 16 * W + mbx * 16;
    C[0] = d->cur->p[1] + (size_t)mby * 8 * CW + mbx * 8;
    C[1] = d->cur->p[2] + (size_t)mby * 8 * CW + mbx * 8;
    avL = mbx > 0 && d->mbslice[mbn - 1] == s->slice_id && (!cons || d->mbintra[mbn - 1]);
    avT = mby > 0 && d->mbslice[mbn - d->mbw] == s->slice_id && (!cons || d->mbintra[mbn - d->mbw]);
    avTL = mbx > 0 && mby > 0 && d->mbslice[mbn - d->mbw - 1] == s->slice_id && (!cons || d->mbintra[mbn - d->mbw - 1]);
    avTR = mby > 0 && mbx < d->mbw - 1 && d->mbslice[mbn - d->mbw + 1] == s->slice_id && (!cons || d->mbintra[mbn - d->mbw + 1]);

    if (intra) {
        fill_noref(d, mbx, mby, 0); fill_noref(d, mbx, mby, 1);
        if (mbt == 25) {
            size_t bytepos;
            if (d->use_cabac) {
                size_t al = (m264_cabac_pos(&d->cabac) + 7) & ~(size_t)7, pos;
                if (al > d->cabac.bit_count) return fail(d, "truncated CABAC PCM alignment", M264_ERROR);
                for (pos = m264_cabac_pos(&d->cabac); pos < al; pos++)
                    if ((d->cabac.data[pos >> 3] >> (7 - (pos & 7))) & 1) return fail(d, "invalid CABAC PCM alignment", M264_ERROR);
                b->pos = al;
            } else b->pos = (b->pos + 7) & ~(size_t)7;
            bytepos = b->pos >> 3;
            if (b->pos + 384 * 8 > b->nbits + 8) return fail(d, "truncated PCM", M264_ERROR);
            for (j = 0; j < 16; j++) memcpy(Y + (size_t)j * W, b->d + bytepos + j * 16, 16);
            for (pl = 0; pl < 2; pl++) for (j = 0; j < 8; j++) memcpy(C[pl] + (size_t)j * CW, b->d + bytepos + 256 + pl * 64 + j * 8, 8);
            b->pos += 384 * 8;
            for (j = 0; j < 4; j++) memset(d->nzy + (size_t)(mby * 4 + j) * d->w4 + mbx * 4, 16, 4);
            for (pl = 0; pl < 2; pl++) for (j = 0; j < 2; j++) memset(d->nzc[pl] + (size_t)(mby * 2 + j) * d->mbw * 2 + mbx * 2, 16, 2);
            set_ipm(d, mbx, mby, 2);
            set_mbqp(d, mbn, 0); d->nzm[mbn] = 0xffff; d->mbcbp[mbn] = 0x2f; d->mbdc[mbn] = 7; d->mbi16pcm[mbn] = 1; d->last_dqp = 0;
            if (d->use_cabac && m264_cabac_restart(&d->cabac, b->pos)) return fail(d, "invalid CABAC restart after PCM", M264_ERROR);
            return M264_NONE;
        }
        if (mbt == 0) {
            nI4 = 1;
            if (s->pps->t8x8) t8 = rd_t8flag(d, b, mbx, mby);
            if (t8) {
                for (blk = 0; blk < 4; blk++) {
                    int xa = mbx * 4 + (blk & 1) * 2, ya = mby * 4 + (blk >> 1) * 2, mode, q;
                    mode = rd_ipm(d, b, pred_ipm(d, xa, ya));
                    ipmode[blk] = mode;
                    for (q = 0; q < 4; q++) d->ipm[(ya + (q >> 1)) * d->w4 + xa + (q & 1)] = (int8_t)mode;
                }
            } else
                for (blk = 0; blk < 16; blk++) {
                    int xa = mbx * 4 + blk_x[blk], ya = mby * 4 + blk_y[blk], mode;
                    mode = rd_ipm(d, b, pred_ipm(d, xa, ya));
                    ipmode[blk] = mode; d->ipm[ya * d->w4 + xa] = (int8_t)mode;
                }
        } else {
            i16 = 1; mbt -= 1; i16mode = mbt & 3; cbp = ((mbt >> 2) % 3) << 4; if (mbt >= 12) cbp |= 15;
            set_ipm(d, mbx, mby, 2); d->mbi16pcm[mbn] = 1;
        }
        cmode = rd_cmode(d, b, mbx, mby);
        if (cmode > 3) return fail(d, "bad chroma pred mode", M264_ERROR);
        d->mbcmode[mbn] = (uint8_t)cmode;
        if (!i16) {
            cbp = rd_cbp(d, b, mbx, mby, 1);
            if (cbp < 0) return fail(d, "bad cbp", M264_ERROR);
        }
    } else {

        int shape = 0, pm[2] = { 1, 1 }, sub[4] = { 0, 0, 0, 0 }, dmask = 0, nl = s->type == SL_B ? 2 : 1, l, p;
        int np = 0, px[16], py[16], pw[16], ph[16], pq[16], pmk[16], psh[16], pidx[16], no_sub8 = 1;
        int8_t qref[2][4]; int qdir;
        int32_t saved[4]; int saved_n = 0, saved_at[4];
        memset(qref, -1, sizeof qref);
        set_ipm(d, mbx, mby, 2);
        if (s->type == SL_P) {
            if (mbt == 0) shape = 0; else if (mbt == 1) shape = 1; else if (mbt == 2) shape = 2;
            else if (mbt == 3 || mbt == 4) shape = 3; else return fail(d, "bad P mb_type", M264_ERROR);
            fill_noref(d, mbx, mby, 1);
        } else {
            if (mbt == 0) { dmask = 15; shape = 4; }
            else if (mbt <= 3) { shape = 0; pm[0] = mbt; }
            else if (mbt <= 21) { int k = mbt - 4; shape = (k & 1) ? 2 : 1; pm[0] = b_pair_pm[k >> 1][0]; pm[1] = b_pair_pm[k >> 1][1]; }
            else if (mbt == 22) shape = 3;
            else return fail(d, "bad B mb_type", M264_ERROR);
        }
        if (shape == 3) {
            for (i = 0; i < 4; i++) {
                sub[i] = d->use_cabac ? cabac_sub_type(d) : (int)br_ue(b);
                if (sub[i] > (s->type == SL_B ? 12 : 3)) return fail(d, "bad sub_mb_type", M264_ERROR);
                if (s->type == SL_B && sub[i] == 0) dmask |= 1 << i;
            }
        }
        if (b->err) return fail(d, "bitstream error", M264_ERROR);
        d->mbdirect[mbn] = (uint8_t)(dmask | (shape == 4 ? 0x10 : 0));
        qdir = dmask;
        if (dmask) {
            direct_pred(d, mbx, mby, dmask);
            for (l = 0; l < 2; l++) {
                if (dmask & 2) { saved_at[saved_n] = (mby * 4) * d->w4 + mbx * 4 + 2 + (l ? 0x40000000 : 0); saved[saved_n++] = d->ref[l][(mby * 4) * d->w4 + mbx * 4 + 2]; d->ref[l][(mby * 4) * d->w4 + mbx * 4 + 2] = -2; }
                if (dmask & 8) { saved_at[saved_n] = (mby * 4 + 2) * d->w4 + mbx * 4 + 2 + (l ? 0x40000000 : 0); saved[saved_n++] = d->ref[l][(mby * 4 + 2) * d->w4 + mbx * 4 + 2]; d->ref[l][(mby * 4 + 2) * d->w4 + mbx * 4 + 2] = -2; }
            }
        }

        if (shape == 0) { np = 1; px[0] = 0; py[0] = 0; pw[0] = 4; ph[0] = 4; pq[0] = 0; pmk[0] = pm[0]; psh[0] = 0; pidx[0] = 0; }
        else if (shape == 1) {
            for (i = 0; i < 2; i++) { px[i] = 0; py[i] = i * 2; pw[i] = 4; ph[i] = 2; pq[i] = i * 2; pmk[i] = pm[i]; psh[i] = 1; pidx[i] = i; }
            np = 2;
        } else if (shape == 2) {
            for (i = 0; i < 2; i++) { px[i] = i * 2; py[i] = 0; pw[i] = 2; ph[i] = 4; pq[i] = i; pmk[i] = pm[i]; psh[i] = 2; pidx[i] = i; }
            np = 2;
        } else if (shape == 3) {
            static const uint8_t cnt[4] = { 1, 2, 2, 4 };
            for (i = 0; i < 4; i++) {
                int sx = (i & 1) * 2, sy = (i >> 1) * 2, ss, mk;
                if (s->type == SL_B) { if (sub[i] == 0) { if (!d->act.direct8x8) no_sub8 = 0; continue; } ss = b_sub_shape[sub[i]]; mk = b_sub_pm[sub[i]]; }
                else { ss = sub[i]; mk = 1; }
                if (ss != 0) no_sub8 = 0;
                for (j = 0; j < cnt[ss]; j++) {
                    switch (ss) {
                    case 0: px[np] = sx; py[np] = sy; pw[np] = 2; ph[np] = 2; break;
                    case 1: px[np] = sx; py[np] = sy + j; pw[np] = 2; ph[np] = 1; break;
                    case 2: px[np] = sx + j; py[np] = sy; pw[np] = 1; ph[np] = 2; break;
                    default: px[np] = sx + (j & 1); py[np] = sy + (j >> 1); pw[np] = 1; ph[np] = 1; break;
                    }
                    pq[np] = i; pmk[np] = mk; psh[np] = 0; pidx[np] = 0; np++;
                }
            }
        } else if (!d->act.direct8x8) no_sub8 = 0;

        for (l = 0; l < nl; l++) {
            int nr = s->nref[l];
            if (shape == 0) {
                if (pm[0] & (1 << l)) { int rr = rd_ref(d, b, l, mbx, mby, 0, 0, qref, qdir); if (rr >= nr) return fail(d, "bad ref_idx", M264_ERROR); qref[l][0] = qref[l][1] = qref[l][2] = qref[l][3] = (int8_t)rr; }
            } else if (shape == 1) {
                for (i = 0; i < 2; i++) if (pm[i] & (1 << l)) { int rr = rd_ref(d, b, l, mbx, mby, 0, i * 2, qref, qdir); if (rr >= nr) return fail(d, "bad ref_idx", M264_ERROR); qref[l][i * 2] = qref[l][i * 2 + 1] = (int8_t)rr; }
            } else if (shape == 2) {
                for (i = 0; i < 2; i++) if (pm[i] & (1 << l)) { int rr = rd_ref(d, b, l, mbx, mby, i * 2, 0, qref, qdir); if (rr >= nr) return fail(d, "bad ref_idx", M264_ERROR); qref[l][i] = qref[l][i + 2] = (int8_t)rr; }
            } else if (shape == 3) {
                for (i = 0; i < 4; i++) {
                    int mk = s->type == SL_B ? b_sub_pm[sub[i]] : 1, rr;
                    if (!(mk & (1 << l))) continue;
                    rr = (s->type == SL_P && mbt == 4) ? 0 : rd_ref(d, b, l, mbx, mby, (i & 1) * 2, (i >> 1) * 2, qref, qdir);
                    if (rr >= nr) return fail(d, "bad ref_idx", M264_ERROR);
                    qref[l][i] = (int8_t)rr;
                }
            }
            if (d->use_cabac && m264_cabac_err(&d->cabac)) return fail(d, "CABAC error (ref_idx)", M264_ERROR);
        }
        if (b->err) return fail(d, "bitstream error", M264_ERROR);

        for (l = 0; l < nl; l++) for (p = 0; p < np; p++) {
            if (pmk[p] & (1 << l)) {
                int rr = qref[l][pq[p]], mx, my, dx, dy, ax, ay;
                mv_pred(d, l, mbx, mby, px[p], py[p], pw[p], rr, psh[p], pidx[p], &mx, &my);
                rd_mvd(d, b, l, mbx, mby, px[p], py[p], &dx, &dy, &ax, &ay);
                mx += dx; my += dy;
                fill_grid(d, l, mbx, mby, px[p], py[p], pw[p], ph[p], rr, s->list[l][rr]->serial, mx, my);
                if (d->use_cabac) fill_mvd(d, l, mbx, mby, px[p], py[p], pw[p], ph[p], ax, ay);
            } else fill_grid(d, l, mbx, mby, px[p], py[p], pw[p], ph[p], -1, -1, 0, 0);
            if (d->use_cabac && m264_cabac_err(&d->cabac)) return fail(d, "CABAC error (mvd)", M264_ERROR);
        }
        if (b->err) return fail(d, "bitstream error", M264_ERROR);
        for (i = saved_n - 1; i >= 0; i--) d->ref[saved_at[i] >> 30][saved_at[i] & 0x3fffffff] = (int8_t)saved[i];
        d->mbuni[mbn] = (uint8_t)(shape == 0 || (shape == 4 && (d->direct_same & 16)));
        for (p = 0; p < np; p++) mc_block(d, mbx, mby, px[p], py[p], pw[p], ph[p]);
        if (dmask) mc_direct(d, mbx, mby, dmask);
        cbp = rd_cbp(d, b, mbx, mby, 0);
        if (cbp < 0) return fail(d, "bad cbp", M264_ERROR);
        if (s->pps->t8x8 && (cbp & 15) && no_sub8) t8 = rd_t8flag(d, b, mbx, mby);
    }
    if (b->err) return fail(d, "bitstream error", M264_ERROR);
    if (d->use_cabac && m264_cabac_err(&d->cabac)) return fail(d, "CABAC error", M264_ERROR);
    d->mbcbp[mbn] = (uint8_t)cbp;

    qp = d->qp;
    if (cbp || i16) {
        int dq = rd_dqp(d, b);
        if (dq < -26 || dq > 25) return fail(d, "bad mb_qp_delta", M264_ERROR);
        qp = (qp + dq + 52) % 52; d->qp = qp; d->last_dqp = dq;
    } else d->last_dqp = 0;
    set_mbqp(d, mbn, qp);
    d->mbt8[mbn] = (uint8_t)t8;

    i = parse_residual(d, b, mbx, mby, intra, i16, t8, cbp, qp, &r);
    if (i) return i;
    set_nzmask(d, mbx, mby);

    if (intra && nI4 && t8) {
        for (blk = 0; blk < 4; blk++) {
            int bx = blk & 1, by = blk >> 1;
            int aL = bx ? 1 : avL, aT = by ? 1 : avT, aTL = (bx && by) ? 1 : bx ? avT : by ? avL : avTL;
            int aTR = by == 0 ? (bx ? avTR : avT) : (bx ? 0 : 1);
            uint8_t *dst = Y + (size_t)by * 8 * W + bx * 8;
            ipred8(dst, W, ipmode[blk], aL, aT, aTL, aTR);
            if (r.has8[blk] == 2) dc_add8(dst, W, r.l8[blk][0]);
            else if (r.has8[blk]) idct8_add(dst, W, r.l8[blk]);
        }
    } else if (intra && nI4) {
        int pos[4][4];
        for (blk = 0; blk < 16; blk++) pos[blk_y[blk]][blk_x[blk]] = blk;
        for (blk = 0; blk < 16; blk++) {
            int bx = blk_x[blk], by = blk_y[blk];
            int aL = bx ? 1 : avL, aT = by ? 1 : avT;
            int aTL = (bx && by) ? 1 : bx ? avT : by ? avL : avTL, aTR;
            uint8_t *dst = Y + (size_t)by * 4 * W + bx * 4;
            if (by == 0) aTR = bx < 3 ? avT : avTR;
            else if (bx == 3) aTR = 0;
            else aTR = pos[by - 1][bx + 1] < blk;
            ipred4(dst, W, ipmode[blk], aL, aT, aTL, aTR);
            if (r.has[by * 4 + bx] == 2)
                dc_add4(dst, W, r.lc[by * 4 + bx][0]);
            else if (r.has[by * 4 + bx])
                idct4_add(dst, W, r.lc[by * 4 + bx]);
        }
    } else {
        if (intra) {
            ipred16(Y, W, i16mode, avL, avT);
            for (blk = 0; blk < 16; blk++) r.lc[blk][0] = r.dcy[blk];
        }
        if (t8) {
            for (blk = 0; blk < 4; blk++) {
                uint8_t *dst = Y + (size_t)(blk >> 1) * 8 * W + (blk & 1) * 8;
                if (r.has8[blk] == 2) dc_add8(dst, W, r.l8[blk][0]);
                else if (r.has8[blk]) idct8_add(dst, W, r.l8[blk]);
            }
        } else
            for (blk = 0; blk < 16; blk++) {
                int bx = blk_x[blk], by = blk_y[blk];
                uint8_t *dst = Y + (size_t)by * 4 * W + bx * 4;
                if (r.has[by * 4 + bx] == 2)
                    dc_add4(dst, W, r.lc[by * 4 + bx][0]);
                else if (r.has[by * 4 + bx])
                    idct4_add(dst, W, r.lc[by * 4 + bx]);
            }
    }
    for (pl = 0; pl < 2; pl++) {
        if (intra) ipred_chroma(C[pl], CW, cmode, avL, avT);
        if (cbp >> 4) for (blk = 0; blk < 4; blk++) if (r.chas[pl][blk]) {
            uint8_t *dst = C[pl] + (size_t)(blk >> 1) * 4 * CW + (blk & 1) * 4;
            if (r.chas[pl][blk] == 2) dc_add4(dst, CW, r.cac[pl][blk][0]);
            else idct4_add(dst, CW, r.cac[pl][blk]);
        }
    }
    return M264_NONE;
}

#define LF_LT(x, lim) ((unsigned)((x) + (lim) - 1) < (unsigned)(2 * (lim) - 1))
#define LF_ON(p1, p0, q0, q1, alpha, beta) (LF_LT((p0) - (q0), alpha) & LF_LT((p1) - (p0), beta) & LF_LT((q1) - (q0), beta))

M264_AINLINE int lf_clip(int lo, int hi, int x) { return x < lo ? lo : x > hi ? hi : x; }

M264_AINLINE void lf_luma_lt4(uint8_t *q, int xs, int ys, int tc0, int alpha, int beta) {
    int i;
    for (i = 0; i < 4; i++, q += ys) {
        int p0 = q[-xs], p1 = q[-2 * xs], q0 = q[0], q1 = q[xs];
        int p2, q2, ap, aq, tc, delta, avg;
        if (!LF_ON(p1, p0, q0, q1, alpha, beta)) continue;
        p2 = q[-3 * xs]; q2 = q[2 * xs];
        ap = LF_LT(p2 - p0, beta); aq = LF_LT(q2 - q0, beta);
        tc = tc0 + ap + aq;
        delta = lf_clip(-tc, tc, (((q0 - p0) * 4) + (p1 - q1) + 4) >> 3);
        avg = (p0 + q0 + 1) >> 1;
        q[-xs] = (uint8_t)clip_u8(p0 + delta); q[0] = (uint8_t)clip_u8(q0 - delta);
        if (ap) q[-2 * xs] = (uint8_t)(p1 + lf_clip(-tc0, tc0, (p2 + avg - (p1 * 2)) >> 1));
        if (aq) q[xs] = (uint8_t)(q1 + lf_clip(-tc0, tc0, (q2 + avg - (q1 * 2)) >> 1));
    }
}

M264_AINLINE void lf_luma_eq4(uint8_t *q, int xs, int ys, int alpha, int beta) {
    int i;
    const int salpha = (alpha >> 2) + 2;
    for (i = 0; i < 4; i++, q += ys) {
        int p0 = q[-xs], p1 = q[-2 * xs], q0 = q[0], q1 = q[xs];
        int p2, q2, small;
        if (!LF_ON(p1, p0, q0, q1, alpha, beta)) continue;
        p2 = q[-3 * xs]; q2 = q[2 * xs];
        small = LF_LT(p0 - q0, salpha);
        if (small && LF_LT(p2 - p0, beta)) {
            int p3 = q[-4 * xs];
            q[-xs] = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            q[-2 * xs] = (uint8_t)((p2 + p1 + p0 + q0 + 2) >> 2);
            q[-3 * xs] = (uint8_t)((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else q[-xs] = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
        if (small && LF_LT(q2 - q0, beta)) {
            int q3 = q[3 * xs];
            q[0] = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            q[xs] = (uint8_t)((p0 + q0 + q1 + q2 + 2) >> 2);
            q[2 * xs] = (uint8_t)((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else q[0] = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

M264_AINLINE void lf_chroma_lt4(uint8_t *q, int xs, int ys, int tc, int alpha, int beta) {
    int i;
    for (i = 0; i < 2; i++, q += ys) {
        int p0 = q[-xs], p1 = q[-2 * xs], q0 = q[0], q1 = q[xs], delta;
        if (!LF_ON(p1, p0, q0, q1, alpha, beta)) continue;
        delta = lf_clip(-tc, tc, (((q0 - p0) * 4) + (p1 - q1) + 4) >> 3);
        q[-xs] = (uint8_t)clip_u8(p0 + delta); q[0] = (uint8_t)clip_u8(q0 - delta);
    }
}

M264_AINLINE void lf_chroma_eq4(uint8_t *q, int xs, int ys, int alpha, int beta) {
    int i;
    for (i = 0; i < 2; i++, q += ys) {
        int p0 = q[-xs], p1 = q[-2 * xs], q0 = q[0], q1 = q[xs];
        if (!LF_ON(p1, p0, q0, q1, alpha, beta)) continue;
        q[-xs] = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
        q[0] = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
    }
}

M264_AINLINE void lf_luma_edge(uint8_t *q, int xs, int ys, const uint8_t *bsv, int alpha, int beta, int ia) {
    int seg;
    for (seg = 0; seg < 4; seg++) {
        int bs = bsv[seg];
        if (!bs) continue;
        if (bs < 4) lf_luma_lt4(q + seg * 4 * ys, xs, ys, tc0_tab[ia][bs - 1], alpha, beta);
        else lf_luma_eq4(q + seg * 4 * ys, xs, ys, alpha, beta);
    }
}

M264_AINLINE void lf_chroma_edge(uint8_t *q, int xs, int ys, const uint8_t *bsv, int alpha, int beta, int ia) {
    int seg;
    for (seg = 0; seg < 4; seg++) {
        int bs = bsv[seg];
        if (!bs) continue;
        if (bs < 4) lf_chroma_lt4(q + seg * 2 * ys, xs, ys, tc0_tab[ia][bs - 1] + 1, alpha, beta);
        else lf_chroma_eq4(q + seg * 2 * ys, xs, ys, alpha, beta);
    }
}

#if defined(__SSE2__)
static inline __m128i lf_lt(__m128i a, __m128i b, __m128i lim1) {
    __m128i ad = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
    return _mm_cmpeq_epi8(_mm_subs_epu8(ad, lim1), _mm_setzero_si128());
}

static inline void lf_lt4_half(__m128i p2, __m128i p1, __m128i p0, __m128i q0, __m128i q1, __m128i q2,
                               __m128i tc, __m128i tc0, __m128i m, __m128i ap, __m128i aq,
                               __m128i *op1, __m128i *op0, __m128i *oq0, __m128i *oq1) {
    __m128i d = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(_mm_sub_epi16(q0, p0), 2), _mm_sub_epi16(p1, q1)), _mm_set1_epi16(4)), 3);
    __m128i avg = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(p0, q0), _mm_set1_epi16(1)), 1);
    __m128i ntc0 = _mm_sub_epi16(_mm_setzero_si128(), tc0), a, b;
    d = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(d, _mm_sub_epi16(_mm_setzero_si128(), tc)), tc), m);
    *op0 = _mm_add_epi16(p0, d); *oq0 = _mm_sub_epi16(q0, d);
    a = _mm_srai_epi16(_mm_sub_epi16(_mm_add_epi16(p2, avg), _mm_slli_epi16(p1, 1)), 1);
    a = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(a, ntc0), tc0), _mm_and_si128(ap, m));
    *op1 = _mm_add_epi16(p1, a);
    b = _mm_srai_epi16(_mm_sub_epi16(_mm_add_epi16(q2, avg), _mm_slli_epi16(q1, 1)), 1);
    b = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(b, ntc0), tc0), _mm_and_si128(aq, m));
    *oq1 = _mm_add_epi16(q1, b);
}

static inline __m128i lf_sel(__m128i m, __m128i a, __m128i b) { return _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)); }

static inline void lf_eq4_half(__m128i p3, __m128i p2, __m128i p1, __m128i p0, __m128i q0, __m128i q1, __m128i q2, __m128i q3,
                               __m128i m, __m128i apc, __m128i aqc,
                               __m128i *op2, __m128i *op1, __m128i *op0, __m128i *oq0, __m128i *oq1, __m128i *oq2) {
    const __m128i two = _mm_set1_epi16(2), four = _mm_set1_epi16(4);
    __m128i pq = _mm_add_epi16(p0, q0), sp, sq, t;
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(p1, p0), q0), 1), p2), q1), four), 3);
    sp = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(p1, 1), p0), q1), two), 2);
    *op0 = lf_sel(_mm_and_si128(apc, m), t, lf_sel(m, sp, p0));
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(p2, p1), pq), two), 2);
    *op1 = lf_sel(_mm_and_si128(apc, m), t, p1);
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(p3, 1), _mm_add_epi16(_mm_slli_epi16(p2, 1), p2)), p1), pq), four), 3);
    *op2 = lf_sel(_mm_and_si128(apc, m), t, p2);
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(q1, q0), p0), 1), q2), p1), four), 3);
    sq = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(q1, 1), q0), p1), two), 2);
    *oq0 = lf_sel(_mm_and_si128(aqc, m), t, lf_sel(m, sq, q0));
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(q2, q1), pq), two), 2);
    *oq1 = lf_sel(_mm_and_si128(aqc, m), t, q1);
    t = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(q3, 1), _mm_add_epi16(_mm_slli_epi16(q2, 1), q2)), q1), pq), four), 3);
    *oq2 = lf_sel(_mm_and_si128(aqc, m), t, q2);
}

#define LF_LO(x) _mm_unpacklo_epi8((x), z)
#define LF_HI(x) _mm_unpackhi_epi8((x), z)

static int lf_luma16(__m128i *v, int alpha, int beta, const uint8_t *bsv, int ia, int strong) {
    const __m128i z = _mm_setzero_si128();
    __m128i a1 = _mm_set1_epi8((char)(alpha - 1)), b1 = _mm_set1_epi8((char)(beta - 1));
    __m128i p3 = v[0], p2 = v[1], p1 = v[2], p0 = v[3], q0 = v[4], q1 = v[5], q2 = v[6], q3 = v[7];
    __m128i seg = _mm_setr_epi32(bsv[0] ? -1 : 0, bsv[1] ? -1 : 0, bsv[2] ? -1 : 0, bsv[3] ? -1 : 0);
    __m128i m = _mm_and_si128(_mm_and_si128(lf_lt(p0, q0, a1), lf_lt(p1, p0, b1)), _mm_and_si128(lf_lt(q1, q0, b1), seg));
    __m128i ap = lf_lt(p2, p0, b1), aq = lf_lt(q2, q0, b1);
    if (!_mm_movemask_epi8(m)) return 0;
    if (!strong) {
        __m128i tc0 = _mm_setr_epi32((int)(bsv[0] ? tc0_tab[ia][bsv[0] - 1] * 0x01010101u : 0), (int)(bsv[1] ? tc0_tab[ia][bsv[1] - 1] * 0x01010101u : 0),
                                     (int)(bsv[2] ? tc0_tab[ia][bsv[2] - 1] * 0x01010101u : 0), (int)(bsv[3] ? tc0_tab[ia][bsv[3] - 1] * 0x01010101u : 0));
        __m128i tc = _mm_sub_epi8(_mm_sub_epi8(tc0, ap), aq);
        __m128i l1, l0, k0, k1, h1, h0, j0, j1;
        lf_lt4_half(LF_LO(p2), LF_LO(p1), LF_LO(p0), LF_LO(q0), LF_LO(q1), LF_LO(q2), LF_LO(tc), LF_LO(tc0),
                    _mm_unpacklo_epi8(m, m), _mm_unpacklo_epi8(ap, ap), _mm_unpacklo_epi8(aq, aq), &l1, &l0, &k0, &k1);
        lf_lt4_half(LF_HI(p2), LF_HI(p1), LF_HI(p0), LF_HI(q0), LF_HI(q1), LF_HI(q2), LF_HI(tc), LF_HI(tc0),
                    _mm_unpackhi_epi8(m, m), _mm_unpackhi_epi8(ap, ap), _mm_unpackhi_epi8(aq, aq), &h1, &h0, &j0, &j1);
        v[2] = _mm_packus_epi16(l1, h1); v[3] = _mm_packus_epi16(l0, h0);
        v[4] = _mm_packus_epi16(k0, j0); v[5] = _mm_packus_epi16(k1, j1);
    } else {
        __m128i small = lf_lt(p0, q0, _mm_set1_epi8((char)((alpha >> 2) + 1)));
        __m128i apc = _mm_and_si128(ap, small), aqc = _mm_and_si128(aq, small);
        __m128i lp2, lp1, lp0, lq0, lq1, lq2, hp2, hp1, hp0, hq0, hq1, hq2;
        lf_eq4_half(LF_LO(p3), LF_LO(p2), LF_LO(p1), LF_LO(p0), LF_LO(q0), LF_LO(q1), LF_LO(q2), LF_LO(q3),
                    _mm_unpacklo_epi8(m, m), _mm_unpacklo_epi8(apc, apc), _mm_unpacklo_epi8(aqc, aqc), &lp2, &lp1, &lp0, &lq0, &lq1, &lq2);
        lf_eq4_half(LF_HI(p3), LF_HI(p2), LF_HI(p1), LF_HI(p0), LF_HI(q0), LF_HI(q1), LF_HI(q2), LF_HI(q3),
                    _mm_unpackhi_epi8(m, m), _mm_unpackhi_epi8(apc, apc), _mm_unpackhi_epi8(aqc, aqc), &hp2, &hp1, &hp0, &hq0, &hq1, &hq2);
        v[1] = _mm_packus_epi16(lp2, hp2); v[2] = _mm_packus_epi16(lp1, hp1); v[3] = _mm_packus_epi16(lp0, hp0);
        v[4] = _mm_packus_epi16(lq0, hq0); v[5] = _mm_packus_epi16(lq1, hq1); v[6] = _mm_packus_epi16(lq2, hq2);
    }
    return 1;
}
#undef LF_LO
#undef LF_HI

static int lf_simd_ok(const uint8_t *bsv, int *strong) {
    int n4 = (bsv[0] == 4) + (bsv[1] == 4) + (bsv[2] == 4) + (bsv[3] == 4);
    *strong = n4 == 4;
    return n4 == 0 || n4 == 4;
}

static void lf_luma_h_simd(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia, int strong) {
    __m128i v[8]; int i;
    for (i = 0; i < 8; i++) v[i] = _mm_loadu_si128((const __m128i *)(q + (i - 4) * st));
    if (!lf_luma16(v, alpha, beta, bsv, ia, strong)) return;
    for (i = 1; i < 7; i++) _mm_storeu_si128((__m128i *)(q + (i - 4) * st), v[i]);
}

static void lf_luma_v_simd(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia, int strong) {
    __m128i r[16], a[8], L[4], H[4], M[4], N[4], v[8];
    int i;
    for (i = 0; i < 16; i++) r[i] = _mm_loadl_epi64((const __m128i *)(q - 4 + (size_t)i * st));
    for (i = 0; i < 8; i++) a[i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
    for (i = 0; i < 4; i++) { L[i] = _mm_unpacklo_epi16(a[2 * i], a[2 * i + 1]); H[i] = _mm_unpackhi_epi16(a[2 * i], a[2 * i + 1]); }
    M[0] = _mm_unpacklo_epi32(L[0], L[1]); M[1] = _mm_unpackhi_epi32(L[0], L[1]);
    N[0] = _mm_unpacklo_epi32(L[2], L[3]); N[1] = _mm_unpackhi_epi32(L[2], L[3]);
    M[2] = _mm_unpacklo_epi32(H[0], H[1]); M[3] = _mm_unpackhi_epi32(H[0], H[1]);
    N[2] = _mm_unpacklo_epi32(H[2], H[3]); N[3] = _mm_unpackhi_epi32(H[2], H[3]);
    for (i = 0; i < 4; i++) { v[2 * i] = _mm_unpacklo_epi64(M[i], N[i]); v[2 * i + 1] = _mm_unpackhi_epi64(M[i], N[i]); }
    if (!lf_luma16(v, alpha, beta, bsv, ia, strong)) return;
    {
        __m128i e[8], f[4], g[4], o[8];
        for (i = 0; i < 4; i++) { e[2 * i] = _mm_unpacklo_epi8(v[2 * i], v[2 * i + 1]); e[2 * i + 1] = _mm_unpackhi_epi8(v[2 * i], v[2 * i + 1]); }
        f[0] = _mm_unpacklo_epi16(e[0], e[2]); f[1] = _mm_unpackhi_epi16(e[0], e[2]);
        f[2] = _mm_unpacklo_epi16(e[1], e[3]); f[3] = _mm_unpackhi_epi16(e[1], e[3]);
        g[0] = _mm_unpacklo_epi16(e[4], e[6]); g[1] = _mm_unpackhi_epi16(e[4], e[6]);
        g[2] = _mm_unpacklo_epi16(e[5], e[7]); g[3] = _mm_unpackhi_epi16(e[5], e[7]);
        for (i = 0; i < 4; i++) { o[2 * i] = _mm_unpacklo_epi32(f[i], g[i]); o[2 * i + 1] = _mm_unpackhi_epi32(f[i], g[i]); }
        for (i = 0; i < 8; i++) {
            _mm_storel_epi64((__m128i *)(q - 4 + (size_t)(2 * i) * st), o[i]);
            _mm_storel_epi64((__m128i *)(q - 4 + (size_t)(2 * i + 1) * st), _mm_srli_si128(o[i], 8));
        }
    }
}
#endif

static void lf_luma_v(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia) {
#if defined(__SSE2__)
    int strong;
    if (lf_simd_ok(bsv, &strong)) { lf_luma_v_simd(q, st, bsv, alpha, beta, ia, strong); return; }
#endif
    lf_luma_edge(q, 1, st, bsv, alpha, beta, ia);
}
static void lf_luma_h(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia) {
#if defined(__SSE2__)
    int strong;
    if (lf_simd_ok(bsv, &strong)) { lf_luma_h_simd(q, st, bsv, alpha, beta, ia, strong); return; }
#endif
    lf_luma_edge(q, st, 1, bsv, alpha, beta, ia);
}
#if defined(__SSE2__)
static int lf_chroma8(__m128i *v, int alpha, int beta, const uint8_t *bsv, int ia, int strong) {
    const __m128i z = _mm_setzero_si128();
    __m128i a1 = _mm_set1_epi8((char)(alpha - 1)), b1 = _mm_set1_epi8((char)(beta - 1));
    __m128i p1 = v[0], p0 = v[1], q0 = v[2], q1 = v[3];
    __m128i seg = _mm_setr_epi8(bsv[0] ? -1 : 0, bsv[0] ? -1 : 0, bsv[1] ? -1 : 0, bsv[1] ? -1 : 0,
                                bsv[2] ? -1 : 0, bsv[2] ? -1 : 0, bsv[3] ? -1 : 0, bsv[3] ? -1 : 0, 0, 0, 0, 0, 0, 0, 0, 0);
    __m128i m = _mm_and_si128(_mm_and_si128(lf_lt(p0, q0, a1), lf_lt(p1, p0, b1)), _mm_and_si128(lf_lt(q1, q0, b1), seg));
    __m128i P1, P0, Q0, Q1, m16;
    if (!_mm_movemask_epi8(m)) return 0;
    P1 = _mm_unpacklo_epi8(p1, z); P0 = _mm_unpacklo_epi8(p0, z); Q0 = _mm_unpacklo_epi8(q0, z); Q1 = _mm_unpacklo_epi8(q1, z);
    m16 = _mm_unpacklo_epi8(m, m);
    if (!strong) {
        __m128i tc8 = _mm_setr_epi8(
            (char)(bsv[0] ? tc0_tab[ia][bsv[0] - 1] + 1 : 0), (char)(bsv[0] ? tc0_tab[ia][bsv[0] - 1] + 1 : 0),
            (char)(bsv[1] ? tc0_tab[ia][bsv[1] - 1] + 1 : 0), (char)(bsv[1] ? tc0_tab[ia][bsv[1] - 1] + 1 : 0),
            (char)(bsv[2] ? tc0_tab[ia][bsv[2] - 1] + 1 : 0), (char)(bsv[2] ? tc0_tab[ia][bsv[2] - 1] + 1 : 0),
            (char)(bsv[3] ? tc0_tab[ia][bsv[3] - 1] + 1 : 0), (char)(bsv[3] ? tc0_tab[ia][bsv[3] - 1] + 1 : 0), 0, 0, 0, 0, 0, 0, 0, 0);
        __m128i tc = _mm_unpacklo_epi8(tc8, z);
        __m128i dl = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(_mm_sub_epi16(Q0, P0), 2), _mm_sub_epi16(P1, Q1)), _mm_set1_epi16(4)), 3);
        dl = _mm_and_si128(_mm_min_epi16(_mm_max_epi16(dl, _mm_sub_epi16(z, tc)), tc), m16);
        v[1] = _mm_packus_epi16(_mm_add_epi16(P0, dl), z);
        v[2] = _mm_packus_epi16(_mm_sub_epi16(Q0, dl), z);
    } else {
        const __m128i two = _mm_set1_epi16(2);
        __m128i np = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(P1, 1), P0), Q1), two), 2);
        __m128i nq = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(Q1, 1), Q0), P1), two), 2);
        v[1] = _mm_packus_epi16(lf_sel(m16, np, P0), z);
        v[2] = _mm_packus_epi16(lf_sel(m16, nq, Q0), z);
    }
    return 1;
}

static void lf_chroma_h_simd(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia, int strong) {
    __m128i v[4];
    v[0] = mc_load8(q - 2 * (ptrdiff_t)st); v[1] = mc_load8(q - st); v[2] = mc_load8(q); v[3] = mc_load8(q + st);
    if (!lf_chroma8(v, alpha, beta, bsv, ia, strong)) return;
    mc_store8(q - st, v[1]); mc_store8(q, v[2]);
}

static void lf_chroma_v_simd(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia, int strong) {
    __m128i r[8], t[4], X, Y, Z0, Z1, v[4], e01, e23, flo, fhi;
    int i;
    for (i = 0; i < 8; i++) r[i] = mc_load4(q - 2 + (ptrdiff_t)i * st);
    for (i = 0; i < 4; i++) t[i] = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
    X = _mm_unpacklo_epi16(t[0], t[1]); Y = _mm_unpacklo_epi16(t[2], t[3]);
    Z0 = _mm_unpacklo_epi32(X, Y); Z1 = _mm_unpackhi_epi32(X, Y);
    v[0] = Z0; v[1] = _mm_srli_si128(Z0, 8); v[2] = Z1; v[3] = _mm_srli_si128(Z1, 8);
    if (!lf_chroma8(v, alpha, beta, bsv, ia, strong)) return;
    e01 = _mm_unpacklo_epi8(v[0], v[1]); e23 = _mm_unpacklo_epi8(v[2], v[3]);
    flo = _mm_unpacklo_epi16(e01, e23); fhi = _mm_unpackhi_epi16(e01, e23);
    mc_store4(q - 2, flo);
    mc_store4(q - 2 + (ptrdiff_t)st, _mm_srli_si128(flo, 4));
    mc_store4(q - 2 + 2 * (ptrdiff_t)st, _mm_srli_si128(flo, 8));
    mc_store4(q - 2 + 3 * (ptrdiff_t)st, _mm_srli_si128(flo, 12));
    mc_store4(q - 2 + 4 * (ptrdiff_t)st, fhi);
    mc_store4(q - 2 + 5 * (ptrdiff_t)st, _mm_srli_si128(fhi, 4));
    mc_store4(q - 2 + 6 * (ptrdiff_t)st, _mm_srli_si128(fhi, 8));
    mc_store4(q - 2 + 7 * (ptrdiff_t)st, _mm_srli_si128(fhi, 12));
}
#endif

static void lf_chroma_v(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia) {
#if defined(__SSE2__)
    int strong;
    if (lf_simd_ok(bsv, &strong)) { lf_chroma_v_simd(q, st, bsv, alpha, beta, ia, strong); return; }
#endif
    lf_chroma_edge(q, 1, st, bsv, alpha, beta, ia);
}
static void lf_chroma_h(uint8_t *q, int st, const uint8_t *bsv, int alpha, int beta, int ia) {
#if defined(__SSE2__)
    int strong;
    if (lf_simd_ok(bsv, &strong)) { lf_chroma_h_simd(q, st, bsv, alpha, beta, ia, strong); return; }
#endif
    lf_chroma_edge(q, st, 1, bsv, alpha, beta, ia);
}

static int mvdiff(const int16_t *a, const int16_t *b) { return iabs(a[0] - b[0]) >= 4 || iabs(a[1] - b[1]) >= 4; }

static int bs_motion(const m264 *d, int ip, int iq) {
    int p0 = d->refid[0][ip], p1 = d->refid[1][ip], q0 = d->refid[0][iq], q1 = d->refid[1][iq];
    const int16_t *mp0 = &d->mv[0][ip * 2], *mp1 = &d->mv[1][ip * 2], *mq0 = &d->mv[0][iq * 2], *mq1 = &d->mv[1][iq * 2];
    int np, nq;
    if (p0 == q0 && p1 == q1 && (p0 < 0 || !memcmp(mp0, mq0, 4)) && (p1 < 0 || !memcmp(mp1, mq1, 4))) return 0;
    np = (p0 >= 0) + (p1 >= 0); nq = (q0 >= 0) + (q1 >= 0);
    if (np != nq) return 1;
    if (np == 0) return 0;
    if (np == 1) {
        int pr = p0 >= 0 ? p0 : p1, qr = q0 >= 0 ? q0 : q1;
        if (pr != qr) return 1;
        return mvdiff(p0 >= 0 ? mp0 : mp1, q0 >= 0 ? mq0 : mq1);
    }
    if (!((p0 == q0 && p1 == q1) || (p0 == q1 && p1 == q0))) return 1;
    if (p0 != p1) {
        if (p0 == q0) return mvdiff(mp0, mq0) || mvdiff(mp1, mq1);
        return mvdiff(mp0, mq1) || mvdiff(mp1, mq0);
    }
    return (mvdiff(mp0, mq0) || mvdiff(mp1, mq1)) && (mvdiff(mp0, mq1) || mvdiff(mp1, mq0));
}

static unsigned same_motion4(const m264 *d, int ip, int iq) {
#if defined(__SSE2__)
    const __m128i z = _mm_setzero_si128();
    __m128i pA = _mm_loadu_si128((const __m128i *)(d->refid[0] + ip)), qA = _mm_loadu_si128((const __m128i *)(d->refid[0] + iq));
    __m128i pB = _mm_loadu_si128((const __m128i *)(d->refid[1] + ip)), qB = _mm_loadu_si128((const __m128i *)(d->refid[1] + iq));
    __m128i pC = _mm_loadu_si128((const __m128i *)(d->mv[0] + ip * 2)), qC = _mm_loadu_si128((const __m128i *)(d->mv[0] + iq * 2));
    __m128i pD = _mm_loadu_si128((const __m128i *)(d->mv[1] + ip * 2)), qD = _mm_loadu_si128((const __m128i *)(d->mv[1] + iq * 2));
    __m128i e = _mm_and_si128(_mm_cmpeq_epi32(pA, qA), _mm_cmpeq_epi32(pB, qB));
    e = _mm_and_si128(e, _mm_or_si128(_mm_cmpeq_epi32(pC, qC), _mm_cmpgt_epi32(z, qA)));
    e = _mm_and_si128(e, _mm_or_si128(_mm_cmpeq_epi32(pD, qD), _mm_cmpgt_epi32(z, qB)));
    return (unsigned)_mm_movemask_ps(_mm_castsi128_ps(e));
#else
    unsigned mask = 0;
    int i;
    for (i = 0; i < 4; i++) {
        int p0 = d->refid[0][ip + i], q0 = d->refid[0][iq + i];
        int p1 = d->refid[1][ip + i], q1 = d->refid[1][iq + i];
        const int16_t *pmv, *qmv;
        if (p0 != q0 || p1 != q1) continue;
        if (q0 >= 0) {
            pmv = d->mv[0] + (ip + i) * 2;
            qmv = d->mv[0] + (iq + i) * 2;
            if (pmv[0] != qmv[0] || pmv[1] != qmv[1]) continue;
        }
        if (q1 >= 0) {
            pmv = d->mv[1] + (ip + i) * 2;
            qmv = d->mv[1] + (iq + i) * 2;
            if (pmv[0] != qmv[0] || pmv[1] != qmv[1]) continue;
        }
        mask |= 1u << i;
    }
    return mask;
#endif
}

static void deblock_mb(m264 *d, int mbx, int mby) {
    const int mbw = d->mbw, W = d->w, CW = d->cw, w4 = d->w4;
    const int mbn = mby * mbw + mbx, b0 = mby * 4 * w4 + mbx * 4, t8 = d->mbt8[mbn];
    const int idc = d->mbdbk[mbn];
    uint8_t bs[2][4][4];
    int dir, e, s, skipL, skipT;
    if (idc == 1) return;
    skipL = mbx == 0 || (idc == 2 && d->mbslice[mbn - 1] != d->mbslice[mbn]);
    skipT = mby == 0 || (idc == 2 && d->mbslice[mbn - mbw] != d->mbslice[mbn]);
    if (d->mbintra[mbn]) {
        memset(bs, 3, sizeof bs);
        memset(bs[0][0], skipL ? 0 : 4, 4);
        memset(bs[1][0], skipT ? 0 : 4, 4);
    } else {
        const unsigned nzq = d->nzm[mbn];
        const int uni = d->mbuni[mbn];
        unsigned sv[4], sh[4];
        if (!uni) {
            for (s = 1; s < 4; s++) sh[s] = same_motion4(d, b0 + (s - 1) * w4, b0 + s * w4);
            for (s = 0; s < 4; s++) sv[s] = (b0 + s * w4 > 0) ? same_motion4(d, b0 + s * w4 - 1, b0 + s * w4) : 0;
        }
        for (dir = 0; dir < 2; dir++) {
            uint8_t *o = bs[dir][0];
            if (dir ? skipT : skipL) memset(o, 0, 4);
            else {
                const int nb = dir ? mbn - mbw : mbn - 1;
                if (d->mbintra[nb]) memset(o, 4, 4);
                else {
                    const unsigned nzN = d->nzm[nb];
                    for (s = 0; s < 4; s++) {
                        if (dir == 0) o[s] = (uint8_t)((((nzq >> (s * 4)) | (nzN >> (s * 4 + 3))) & 1) ? 2 : bs_motion(d, b0 + s * w4 - 1, b0 + s * w4));
                        else o[s] = (uint8_t)((((nzq >> s) | (nzN >> (12 + s))) & 1) ? 2 : bs_motion(d, b0 - w4 + s, b0 + s));
                    }
                }
            }
            for (e = 1; e < 4; e++) {
                o = bs[dir][e];
                if (t8 && (e & 1)) { memset(o, 0, 4); continue; }
                for (s = 0; s < 4; s++) {
                    int iq, ip; unsigned nz;
                    if (dir == 0) { iq = b0 + s * w4 + e; ip = iq - 1; nz = ((nzq >> (s * 4 + e)) | (nzq >> (s * 4 + e - 1))) & 1; }
                    else { iq = b0 + e * w4 + s; ip = iq - w4; nz = ((nzq >> (e * 4 + s)) | (nzq >> ((e - 1) * 4 + s))) & 1; }
                    if (nz) o[s] = 2;
                    else if (uni || (dir == 0 ? (sv[s] >> e) & 1 : (sh[e] >> s) & 1)) o[s] = 0;
                    else o[s] = (uint8_t)bs_motion(d, ip, iq);
                }
            }
        }
    }
    for (dir = 0; dir < 2; dir++) for (e = 0; e < 4; e++) {
        const uint8_t *bsv = bs[dir][e];
        int mp, ia, ib, qpav;
        uint32_t any;
        uint8_t *q;
        if (t8 && (e & 1)) continue;
        memcpy(&any, bsv, 4);
        if (!any) continue;
        mp = e ? mbn : (dir == 0 ? mbn - 1 : mbn - mbw);
        qpav = (d->mbqp[mp] + d->mbqp[mbn] + 1) >> 1;
        ia = clip3(0, 51, qpav + d->mboa[mbn]); ib = clip3(0, 51, qpav + d->mbob[mbn]);
        if (!alpha_tab[ia] || !beta_tab[ib]) continue;
        q = d->cur->p[0] + (size_t)(mby * 16 + (dir ? e * 4 : 0)) * W + mbx * 16 + (dir ? 0 : e * 4);
        if (dir) lf_luma_h(q, W, bsv, alpha_tab[ia], beta_tab[ib], ia);
        else lf_luma_v(q, W, bsv, alpha_tab[ia], beta_tab[ib], ia);
    }
    {
        int pl;
        for (pl = 0; pl < 2; pl++) for (dir = 0; dir < 2; dir++) for (e = 0; e < 4; e += 2) {
            const uint8_t *bsv = bs[dir][e];
            int mp, ia, ib, qpav;
            uint32_t any;
            uint8_t *q;
            memcpy(&any, bsv, 4);
            if (!any) continue;
            mp = e ? mbn : (dir == 0 ? mbn - 1 : mbn - mbw);
            qpav = (d->mbqpc[pl][mp] + d->mbqpc[pl][mbn] + 1) >> 1;
            ia = clip3(0, 51, qpav + d->mboa[mbn]); ib = clip3(0, 51, qpav + d->mbob[mbn]);
            if (!alpha_tab[ia] || !beta_tab[ib]) continue;
            q = d->cur->p[1 + pl] + (size_t)(mby * 8 + (dir ? e * 2 : 0)) * CW + mbx * 8 + (dir ? 0 : e * 2);
            if (dir) lf_chroma_h(q, CW, bsv, alpha_tab[ia], beta_tab[ib], ia);
            else lf_chroma_v(q, CW, bsv, alpha_tab[ia], beta_tab[ib], ia);
        }
    }
}

static void deblock_rows(m264 *d, int end) {
    for (; d->dbk_next < end; d->dbk_next++) {
        int mbx;
        for (mbx = 0; mbx < d->mbw; mbx++) deblock_mb(d, mbx, d->dbk_next);
    }
    d->dbk_at = (d->dbk_next + 2) * d->mbw;
}

static void deblock_progress(m264 *d, int done) {
    if (done >= d->dbk_at && !(d->flags & M264_FLAG_SKIP_LOOP_FILTER)) deblock_rows(d, done / d->mbw - 1);
}

static void set_nzmask(m264 *d, int mbx, int mby) {
    const int w4 = d->w4, n = mby * d->mbw + mbx;
    const uint8_t *r = d->nzy + (size_t)mby * 4 * w4 + mbx * 4;
    unsigned m = 0; int j, i;
    if (d->mbt8[n]) {
        for (j = 0; j < 4; j += 2) for (i = 0; i < 4; i += 2)
            if (r[j * w4 + i] | r[j * w4 + i + 1] | r[(j + 1) * w4 + i] | r[(j + 1) * w4 + i + 1]) m |= 0x33u << (j * 4 + i);
    } else {
        for (j = 0; j < 4; j++, r += w4)
            m |= (unsigned)((r[0] != 0) | ((r[1] != 0) << 1) | ((r[2] != 0) << 2) | ((r[3] != 0) << 3)) << (j * 4);
    }
    d->nzm[n] = (uint16_t)m;
}

static void set_mbqp(m264 *d, int mbn, int qp) {
    d->mbqp[mbn] = (int8_t)qp;
    d->mbqpc[0][mbn] = d->qpc_lut[0][qp];
    d->mbqpc[1][mbn] = d->qpc_lut[1][qp];
}

static int start_picture(m264 *d, const sl_t *s) {
    int i, l, n4 = d->nmb * 16;
    pic_t *pick = 0;
    if (s->idr) { flush_waiting(d); d->nrefs = 0; }
    for (i = 0; i < d->npool && !pick; i++) {
        pic_t *p = &d->pool[i];
        if (p == d->last_out || p->waiting || p->ready || pic_is_ref(d, p)) continue;
        pick = p;
    }
    if (!pick && d->nready) {
        pick = d->ready[0]; pick->ready = 0;
        for (i = 0; i < d->nready - 1; i++) d->ready[i] = d->ready[i + 1];
        d->nready--;
    }
    if (!pick) return fail(d, "no free picture buffer", M264_ERROR);
    d->cur = pick; pick->fn = s->frame_num; pick->serial = ++d->serial;
    for (l = 0; l < 2; l++) {
        d->mv[l] = pick->mv[l]; d->ref[l] = pick->ref[l]; d->refid[l] = pick->refid[l];
        memset(pick->ref[l], 0xFE, (size_t)n4);
    }
    for (i = 0; i < d->nmb; i++) d->mbslice[i] = -1;
    d->mbs_done = 0; d->slice_counter = 0;
    d->dbk_next = 0; d->dbk_at = 2 * d->mbw; d->mb_prefix = 0;
    compute_poc(d, s);
    return M264_NONE;
}

static void finish_picture(m264 *d) {
    pic_t *c = d->cur; const sl_t *s = &d->sl;
    if (!(d->flags & M264_FLAG_SKIP_LOOP_FILTER)) deblock_rows(d, d->mbh);
    mark_refs(d, s);
    if (s->ref_idc) {
        if (d->cur_mmco5) { d->prev_poc_msb = 0; d->prev_poc_lsb = imax(d->cur_top, 0); }
        else { d->prev_poc_msb = d->cur_poc_msb; d->prev_poc_lsb = s->poc_lsb; }
    }
    d->prev_fn_num = d->cur_mmco5 ? 0 : s->frame_num;
    d->prev_fn_offset = d->cur_mmco5 ? 0 : d->cur_fn_offset;
    dpb_store(d, c);
    d->cur = 0; d->mbs_done = 0;
}

static int pop_frame(m264 *d, m264_frame *out) {
    const sps_t *sp = &d->act; pic_t *p; int i, W = d->w, CW = d->cw;
    if (!d->nready) return M264_NONE;
    p = d->ready[0];
    for (i = 0; i < d->nready - 1; i++) d->ready[i] = d->ready[i + 1];
    d->nready--; p->ready = 0; d->last_out = p;
    if (out) {
        int left = (d->flags & M264_FLAG_IGNORE_CROP) ? 0 : sp->crop[0];
        int top = (d->flags & M264_FLAG_IGNORE_CROP) ? 0 : sp->crop[2];
        int right = (d->flags & M264_FLAG_IGNORE_CROP) ? 0 : sp->crop[1];
        int bottom = (d->flags & M264_FLAG_IGNORE_CROP) ? 0 : sp->crop[3];
        out->width = W - left - right; out->height = d->h - top - bottom;
        out->plane[0] = p->p[0] + (size_t)top * W + left;
        out->plane[1] = p->p[1] + (size_t)(top / 2) * CW + left / 2;
        out->plane[2] = p->p[2] + (size_t)(top / 2) * CW + left / 2;
        out->stride[0] = W; out->stride[1] = out->stride[2] = CW;
    }
    return M264_FRAME;
}

static int slice_data(m264 *d, br_t *b) {
    sl_t *s = &d->sl; int mb = s->first_mb, total = d->nmb, r, q, pl;
    const int contig = mb == d->mb_prefix;
    d->qp = s->qp; d->last_dqp = 0;
    if (d->dq_stamp != d->stamp || d->dq_pps != s->pps->id) { build_dequant(d, &d->act, s->pps); d->dq_stamp = d->stamp; d->dq_pps = s->pps->id; }
    for (pl = 0; pl < 2; pl++) for (q = 0; q < 52; q++) {
        int qi = clip3(0, 51, q + s->pps->cqp_off[pl]);
        d->qpc_lut[pl][q] = (uint8_t)(qi < 30 ? qi : qpc_tab[qi - 30]);
    }
#define MB_DONE() do { mb++; d->mbs_done++; if (contig) { d->mb_prefix = mb; if (mb >= d->dbk_at) deblock_progress(d, mb); } } while (0)
    if (!d->use_cabac) {
        while (mb < total) {
            int mbt;
            if (s->type != SL_I) {
                uint32_t run = br_ue(b);
                if (b->err) return fail(d, "bitstream error (skip run)", M264_ERROR);
                while (run > 0 && mb < total) { skip_mb(d, mb % d->mbw, mb / d->mbw); MB_DONE(); run--; }
                if (mb >= total || !more_data(b)) break;
            }
            mbt = (int)br_ue(b);
            if (b->err) return fail(d, "bitstream error (mb_type)", M264_ERROR);
            r = decode_mb(d, b, mb % d->mbw, mb / d->mbw, mbt);
            if (r) return r;
            MB_DONE();
            if (!more_data(b)) break;
        }
    } else {
        for (;;) {
            int mbx = mb % d->mbw, mby = mb / d->mbw, skip = 0;
            if (s->type != SL_I) skip = cabac_skip_flag(d, mbx, mby);
            if (skip) r = skip_mb(d, mbx, mby);
            else {
                int mbt = cabac_mb_type(d, mbx, mby);
                if (m264_cabac_err(&d->cabac)) return fail(d, "CABAC error (mb_type)", M264_ERROR);
                r = decode_mb(d, b, mbx, mby, mbt);
            }
            if (r) return r;
            if (m264_cabac_err(&d->cabac)) return fail(d, "CABAC error", M264_ERROR);
            MB_DONE();
            if (mb >= total) break;
            r = m264_cabac_terminate(&d->cabac);
            if (r < 0) return fail(d, "CABAC error (end_of_slice_flag)", M264_ERROR);
            if (r) break;
        }
    }
#undef MB_DONE
    return M264_NONE;
}

static int new_picture_key(const m264 *d, const sl_t *s) {
    const sps_t *sp = &d->act;
    if (!d->key_valid || d->key_fn != s->frame_num || d->key_pps != s->pps->id ||
        d->key_refzero != (s->ref_idc == 0) || d->key_idr != s->idr) return 1;
    if (s->idr && d->key_idrid != s->idr_pic_id) return 1;
    if (sp->poc_type == 0 && (d->key_lsb != s->poc_lsb || d->key_dbot != s->delta_poc_bottom)) return 1;
    if (sp->poc_type == 1 && (d->key_d0 != s->delta_poc[0] || d->key_d1 != s->delta_poc[1])) return 1;
    return 0;
}

int m264_decode_nal(m264 *d, const uint8_t *nal, size_t size, m264_frame *out) {
    int type, ref_idc, r;
    size_t i, n = 0; int zeros = 0;
    br_t b; sl_t s;
    d->last_out = 0;
    if (size < 1) return M264_NONE;
    type = nal[0] & 31; ref_idc = (nal[0] >> 5) & 3;
    if (type != 1 && type != 5 && type != 7 && type != 8) return M264_NONE;
    if (d->rbsp_cap < size + 16) {
        uint8_t *nb = (uint8_t *)realloc(d->rbsp, size + 16);
        if (!nb) return fail(d, "out of memory", M264_ERROR);
        d->rbsp = nb; d->rbsp_cap = size + 16;
    }
    for (i = 1; i < size; i++) {
        if (zeros >= 2 && nal[i] == 3) { zeros = 0; continue; }
        d->rbsp[n++] = nal[i]; zeros = nal[i] == 0 ? zeros + 1 : 0;
    }
    memset(d->rbsp + n, 0, 16);
    b.d = d->rbsp; b.pos = 0; b.err = 0; b.nbits = n * 8;
    while (n > 0 && d->rbsp[n - 1] == 0) n--;
    if (n == 0) return fail(d, "empty NAL", M264_ERROR);
    { int bit = 0; while (!((d->rbsp[n - 1] >> bit) & 1)) bit++; b.nbits = (n - 1) * 8 + (size_t)(7 - bit); }

    if (type == 7) return parse_sps(d, &b);
    if (type == 8) return parse_pps(d, &b);

    r = parse_slice_header(d, &b, type, ref_idc, &s);
    if (r) return r;
    if (s.skip) return M264_NONE;
    d->use_cabac = s.pps->entropy;
    if (d->use_cabac) {
        if (m264_cabac_init(&d->cabac, b.d, (b.nbits + 8) >> 3, b.nbits + 1, b.pos))
            return fail(d, "invalid CABAC arithmetic initialization", M264_ERROR);
        if (m264_cabac_init_h264_contexts(&d->cabac, s.type, s.cabac_init_idc, s.qp))
            return fail(d, "invalid CABAC context initialization", M264_ERROR);
    }
    if (d->cur && ((s.first_mb == 0 && d->mbs_done > 0) || new_picture_key(d, &s))) finish_picture(d);
    if (!d->cur) {
        if (s.type != SL_I && d->nrefs == 0) return fail(d, "P/B slice without reference", M264_ERROR);
        r = start_picture(d, &s); if (r) return r;
    }
    d->key_valid = 1; d->key_fn = s.frame_num; d->key_pps = s.pps->id; d->key_refzero = s.ref_idc == 0;
    d->key_lsb = s.poc_lsb; d->key_dbot = s.delta_poc_bottom; d->key_d0 = s.delta_poc[0]; d->key_d1 = s.delta_poc[1];
    d->key_idr = s.idr; d->key_idrid = s.idr_pic_id;
    s.slice_id = d->slice_counter++;
    d->sl = s;
    r = build_reflists(d, &d->sl);
    if (r) return r;
    if (d->sl.type == SL_B) {
        int l, j;
        for (l = 0; l < 2; l++) for (j = 0; j < d->sl.nref[l]; j++) if (!d->sl.list[l][j]) return fail(d, "missing reference", M264_ERROR);
    }
    r = slice_data(d, &b);
    if (r) return r;
    if (d->mbs_done >= d->nmb) finish_picture(d);
    return pop_frame(d, out);
}

int m264_next_frame(m264 *d, m264_frame *out) {
    d->last_out = 0;
    return pop_frame(d, out);
}

int m264_flush(m264 *d, m264_frame *out) {
    d->last_out = 0;
    if (d->cur) { if (d->mbs_done > 0) finish_picture(d); else d->cur = 0; }
    flush_waiting(d);
    return pop_frame(d, out);
}

m264 *m264_new(void) {
    m264 *d = (m264 *)calloc(1, sizeof *d);
    if (d) cavlc_lut_init(&d->cavlc_lut);
    return d;
}
int m264_set_flags(m264 *d, unsigned flags) {
    if (!d || (flags & ~(M264_FLAG_SKIP_LOOP_FILTER | M264_FLAG_IGNORE_CROP))) return M264_ERROR;
    d->flags = flags;
    return M264_NONE;
}
void m264_free(m264 *d) { if (!d) return; free_state(d); free(d->rbsp); free(d->stream.data); free(d); }

size_t m264_annexb_next(const uint8_t *buf, size_t size, size_t *pos, const uint8_t **nal) {
    size_t i = *pos, start, end;
    while (i + 3 <= size && !(buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1)) i++;
    if (i + 3 > size) { *pos = size; return 0; }
    start = i + 3; end = start;
    while (end + 3 <= size && !(buf[end] == 0 && buf[end + 1] == 0 && (buf[end + 2] == 1 || buf[end + 2] == 0))) end++;
    if (end + 3 > size) end = size;
    *pos = end; *nal = buf + start;
    return end - start;
}

const char *m264_error(const m264 *d) { return d->err_msg; }

int m264_get_color_info(const m264 *d, int *matrix, int *full_range) {
    int coeffs;
    if (!d || !matrix || !full_range || !d->act.valid)
        return M264_ERROR;
    coeffs = d->act.vui_matrix_coeffs;
    *matrix = coeffs == 1 ? M264_MATRIX_BT709 :
              coeffs == 5 || coeffs == 6 ? M264_MATRIX_BT601 :
              M264_MATRIX_UNSPECIFIED;
    *full_range = d->act.vui_full_range > 0;
    return M264_NONE;
}

int m264_set_avcc(m264 *d, const uint8_t *avcc, size_t size) {
    int n;
    if (!d) return M264_ERROR;
    if (!avcc || size < 7 || avcc[0] != 1) return fail(d, "invalid avcC", M264_ERROR);
    n = (avcc[4] & 3) + 1;
    if (n < 1 || n > 4) return fail(d, "invalid avcC NAL length", M264_ERROR);
    d->stream.avcc_len = n;
    d->stream.pos = 0;
    d->stream.ended = 0;
    return M264_NONE;
}

int m264_stream_push(m264 *d, const uint8_t *data, size_t size) {
    size_t need;
    uint8_t *p;
    if (!d) return M264_ERROR;
    if (size == 0) return M264_NONE;
    if (!data) return fail(d, "null stream data", M264_ERROR);
    need = d->stream.size + size;
    if (need < d->stream.size) return fail(d, "stream too large", M264_ERROR);
    if (need > d->stream.cap) {
        size_t cap = d->stream.cap ? d->stream.cap : 4096;
        while (cap < need) { if (cap > (size_t)-1 / 2) { cap = need; break; } cap *= 2; }
        p = (uint8_t *)realloc(d->stream.data, cap);
        if (!p) return fail(d, "out of memory", M264_ERROR);
        d->stream.data = p; d->stream.cap = cap;
    }
    memcpy(d->stream.data + d->stream.size, data, size);
    d->stream.size += size;
    return M264_NONE;
}

static int m264_stream_take(m264 *d, const uint8_t **nal, size_t *n) {
    m264_stream_t *s = &d->stream;
    if (s->avcc_len > 0) {
        size_t nlen = (size_t)s->avcc_len;
        uint32_t len = 0;
        size_t i;
        if (s->size - s->pos < nlen) return 0;
        for (i = 0; i < nlen; i++) len = (len << 8) | s->data[s->pos + i];
        if (len == 0) { s->pos += nlen; return m264_stream_take(d, nal, n); }
        if (s->size - s->pos - nlen < len) return s->ended ? -1 : 0;
        s->pos += nlen;
        *nal = s->data + s->pos;
        *n = len;
        s->pos += len;
        return 1;
    }
    if (s->pos > s->size) s->pos = s->size;
    {
        size_t i = s->pos, start = 0, end;
        while (i + 3 <= s->size) {
            if (s->data[i] == 0 && s->data[i+1] == 0 && s->data[i+2] == 1) { start = i + 3; break; }
            if (i + 4 <= s->size && s->data[i] == 0 && s->data[i+1] == 0 &&
                s->data[i+2] == 0 && s->data[i+3] == 1) { start = i + 4; break; }
            i++;
        }
        if (!start) { s->pos = i > 2 ? i - 2 : i; return 0; }
        i = start;
        end = s->size;
        while (i + 3 <= s->size) {
            if (s->data[i] == 0 && s->data[i+1] == 0 &&
                (s->data[i+2] == 1 || (i + 3 < s->size && s->data[i+2] == 0 && s->data[i+3] == 1))) {
                end = i; break;
            }
            i++;
        }
        if (end == s->size && !s->ended) return 0;
        *nal = s->data + start;
        *n = end - start;
        s->pos = end;
        return 1;
    }
}

int m264_stream_next(m264 *d, m264_frame *out) {
    const uint8_t *nal;
    size_t n;
    int r;
    if (!d || !out) return M264_ERROR;
    r = m264_next_frame(d, out);
    if (r == M264_FRAME) return r;
    for (;;) {
        r = m264_stream_take(d, &nal, &n);
        if (r <= 0) {
            if (d->stream.ended && r == 0) return m264_flush(d, out);
            return M264_NONE;
        }
        r = m264_decode_nal(d, nal, n, out);
        if (r == M264_FRAME) return r;
        if (r == M264_ERROR) {

            continue;
        }
    }
}

void m264_stream_end(m264 *d) {
    if (d) d->stream.ended = 1;
}

size_t m264_stream_buffered(const m264 *d) {
    if (!d) return 0;
    return d->stream.size - d->stream.pos;
}
