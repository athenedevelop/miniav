#include "mmp4.h"
#include <stdlib.h>
#include <string.h>

static uint32_t r32(const uint8_t *p) { return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static uint32_t r16(const uint8_t *p) { return ((uint32_t)p[0] << 8) | p[1]; }
static uint64_t r64(const uint8_t *p) { return ((uint64_t)r32(p) << 32) | r32(p + 4); }
#define FOURCC(a, b, c, d) (((uint32_t)(a) << 24) | ((uint32_t)(b) << 16) | ((uint32_t)(c) << 8) | (uint32_t)(d))

typedef struct {
    int kind, co64; uint32_t timescale;
    const uint8_t *stts, *stsc, *stsz, *stco, *ctts;
    const uint8_t *extra; size_t extra_size;
    int w, h, nal_len, ch, sr;
    int color_matrix_coeffs, color_full_range;
    size_t stts_n, stsc_n, stco_n, ctts_n;
} tmp_t;

typedef struct { mmp4 *m; const char *err; tmp_t t; int have; } ctx_t;

static int in_range(const mmp4 *m, const uint8_t *p, size_t n) { return p >= m->data && p <= m->data + m->size && n <= (size_t)(m->data + m->size - p); }

static int es_len(const uint8_t **p, const uint8_t *end) {
    int len = 0, i;
    for (i = 0; i < 4 && *p < end; i++) { uint8_t c = *(*p)++; len = (len << 7) | (c & 0x7f); if (!(c & 0x80)) break; }
    return len;
}

static void parse_esds(tmp_t *t, const uint8_t *p, const uint8_t *end) {
    p += 4;
    while (p + 2 < end) {
        int tag = *p++, len = es_len(&p, end);
        if (tag == 3) {
            int fl; if (p + 3 > end) return;
            fl = p[2]; p += 3;
            if (fl & 0x80) p += 2;
            if (fl & 0x40) { if (p < end) p += 1 + *p; }
            if (fl & 0x20) p += 2;
        } else if (tag == 4) { p += 13; }
        else if (tag == 5) { if (p + len <= end && len > 0) { t->extra = p; t->extra_size = (size_t)len; } return; }
        else p += len;
    }
}

static void parse_stsd(tmp_t *t, const uint8_t *p, const uint8_t *end) {
    uint32_t type, esize; const uint8_t *e, *c, *eend;
    if (p + 16 > end) return;
    e = p + 8; esize = r32(e); type = r32(e + 4);
    eend = e + esize; if (eend > end) eend = end;
    if (type == FOURCC('a', 'v', 'c', '1') || type == FOURCC('a', 'v', 'c', '3')) {
        t->kind = 1; if (e + 8 + 78 > eend) return;
        t->color_matrix_coeffs = -1;
        t->color_full_range = -1;
        t->w = (int)r16(e + 8 + 24); t->h = (int)r16(e + 8 + 26);
        for (c = e + 8 + 78; c + 8 <= eend;) {
            uint32_t cs = r32(c); if (cs < 8 || c + cs > eend) break;
            if (r32(c + 4) == FOURCC('a', 'v', 'c', 'C') && cs >= 8 + 7) {
                t->extra = c + 8; t->extra_size = cs - 8; t->nal_len = (c[8 + 4] & 3) + 1;
            }
            if (r32(c + 4) == FOURCC('c', 'o', 'l', 'r') && cs >= 18) {
                uint32_t color_type = r32(c + 8);
                if (color_type == FOURCC('n', 'c', 'l', 'x') && cs >= 19) {
                    t->color_matrix_coeffs = (int)r16(c + 16);
                    t->color_full_range = (c[18] & 0x80) != 0;
                } else if (color_type == FOURCC('n', 'c', 'l', 'c')) {
                    t->color_matrix_coeffs = (int)r16(c + 16);
                }
            }
            c += cs;
        }
    } else if (type == FOURCC('m', 'p', '4', 'a')) {
        t->kind = 2; if (e + 8 + 28 > eend) return;
        t->ch = (int)r16(e + 8 + 16); t->sr = (int)(r32(e + 8 + 24) >> 16);
        for (c = e + 8 + 28; c + 8 <= eend;) {
            uint32_t cs = r32(c); if (cs < 8 || c + cs > eend) break;
            if (r32(c + 4) == FOURCC('e', 's', 'd', 's')) parse_esds(t, c + 8, c + cs);
            c += cs;
        }
    }
}

static int finish_track(ctx_t *x) {
    tmp_t *t = &x->t; mmp4_track *tr; size_t n, i, k, chunk, si = 0;
    uint32_t def_size; const uint8_t *sz;
    if (!t->kind || !t->stsz || !t->stsc || !t->stco || !t->stts || !t->extra) return 0;
    if (x->m->ntrk >= 8) return 0;
    def_size = r32(t->stsz + 4); n = r32(t->stsz + 8); sz = t->stsz + 12;
    if (n > (1u << 26)) { x->err = "too many samples"; return -1; }
    if (!def_size && !in_range(x->m, sz, n * 4)) { x->err = "truncated stsz"; return -1; }
    tr = &x->m->trk[x->m->ntrk]; memset(tr, 0, sizeof *tr);
    tr->s = (mmp4_sample *)calloc(n ? n : 1, sizeof(mmp4_sample));
    if (!tr->s) { x->err = "out of memory"; return -1; }
    tr->kind = t->kind; tr->timescale = t->timescale ? t->timescale : 1; tr->n = n;
    tr->width = t->w; tr->height = t->h; tr->nal_len = t->nal_len; tr->channels = t->ch; tr->sample_rate = t->sr;
    tr->color_matrix_coeffs = t->color_matrix_coeffs;
    tr->color_full_range = t->color_full_range;
    tr->extra = t->extra; tr->extra_size = t->extra_size;
    for (i = 0; i < n; i++) tr->s[i].size = def_size ? def_size : r32(sz + i * 4);

    for (chunk = 0; chunk < t->stco_n && si < n; chunk++) {
        uint64_t off = t->co64 ? r64(t->stco + 8 + chunk * 8) : r32(t->stco + 8 + chunk * 4);
        uint32_t spc = 0;
        for (k = 0; k < t->stsc_n; k++) {
            if (r32(t->stsc + 8 + k * 12) <= chunk + 1) spc = r32(t->stsc + 8 + k * 12 + 4); else break;
        }
        for (i = 0; i < spc && si < n; i++, si++) { tr->s[si].off = off; off += tr->s[si].size; }
    }
    if (si < n) { free(tr->s); tr->s = 0; x->err = "sample tables inconsistent"; return -1; }

    {   int64_t dts = 0; size_t idx = 0;
        for (k = 0; k < t->stts_n && idx < n; k++) {
            uint32_t cnt = r32(t->stts + 8 + k * 8), delta = r32(t->stts + 8 + k * 8 + 4);
            for (i = 0; i < cnt && idx < n; i++, idx++) { tr->s[idx].dts = dts; dts += delta; }
        }
        for (; idx < n; idx++) tr->s[idx].dts = dts;
    }
    for (i = 0; i < n; i++) tr->s[i].cts = tr->s[i].dts;
    if (t->ctts) {
        size_t idx = 0;
        for (k = 0; k < t->ctts_n && idx < n; k++) {
            uint32_t cnt = r32(t->ctts + 8 + k * 8); int32_t off = (int32_t)r32(t->ctts + 8 + k * 8 + 4);
            for (i = 0; i < cnt && idx < n; i++, idx++) tr->s[idx].cts = tr->s[idx].dts + off;
        }
    }
    for (i = 0; i < n; i++) {
        if (!in_range(x->m, x->m->data + tr->s[i].off, tr->s[i].size)) { tr->n = i; break; }
        tr->s[i].sync = 1;
    }
    x->m->ntrk++;
    return 0;
}

static int walk(ctx_t *x, const uint8_t *p, const uint8_t *end, int depth) {
    while (p + 8 <= end) {
        uint64_t sz = r32(p); uint32_t type = r32(p + 4); const uint8_t *body = p + 8, *bend;
        if (sz == 1) { if (p + 16 > end) break; sz = r64(p + 8); body = p + 16; }
        else if (sz == 0) sz = (uint64_t)(end - p);
        if (sz < (uint64_t)(body - p) || sz > (uint64_t)(end - p)) break;
        bend = p + sz;
        switch (type) {
        case FOURCC('m', 'o', 'o', 'v'): case FOURCC('m', 'd', 'i', 'a'): case FOURCC('m', 'i', 'n', 'f'): case FOURCC('s', 't', 'b', 'l'):
            if (depth < 8 && walk(x, body, bend, depth + 1)) return -1;
            break;
        case FOURCC('t', 'r', 'a', 'k'):
            memset(&x->t, 0, sizeof x->t);
            if (walk(x, body, bend, depth + 1)) return -1;
            if (finish_track(x)) return -1;
            break;
        case FOURCC('m', 'd', 'h', 'd'):
            if (body + 24 <= bend) x->t.timescale = body[0] == 1 ? r32(body + 20) : r32(body + 12);
            break;
        case FOURCC('s', 't', 's', 'd'): parse_stsd(&x->t, body, bend); break;
        case FOURCC('s', 't', 't', 's'): if (body + 8 <= bend) { x->t.stts = body; x->t.stts_n = r32(body + 4); if (!in_range(x->m, body, 8 + x->t.stts_n * 8)) x->t.stts = 0; } break;
        case FOURCC('c', 't', 't', 's'): if (body + 8 <= bend) { x->t.ctts = body; x->t.ctts_n = r32(body + 4); if (!in_range(x->m, body, 8 + x->t.ctts_n * 8)) x->t.ctts = 0; } break;
        case FOURCC('s', 't', 's', 'c'): if (body + 8 <= bend) { x->t.stsc = body; x->t.stsc_n = r32(body + 4); if (!in_range(x->m, body, 8 + x->t.stsc_n * 12)) x->t.stsc = 0; } break;
        case FOURCC('s', 't', 's', 'z'): if (body + 12 <= bend) x->t.stsz = body; break;
        case FOURCC('s', 't', 'c', 'o'): case FOURCC('c', 'o', '6', '4'):
            if (body + 8 <= bend) {
                x->t.co64 = type == FOURCC('c', 'o', '6', '4'); x->t.stco = body; x->t.stco_n = r32(body + 4);
                if (!in_range(x->m, body, 8 + x->t.stco_n * (x->t.co64 ? 8 : 4))) x->t.stco = 0;
            }
            break;
        case FOURCC('m', 'o', 'o', 'f'): x->err = "fragmented MP4 unsupported"; return -1;
        default: break;
        }
        p = bend;
    }
    return 0;
}

int mmp4_open(mmp4 *m, const uint8_t *data, size_t size, const char **err) {
    ctx_t x; const char *e;
    memset(m, 0, sizeof *m); memset(&x, 0, sizeof x);
    m->data = data; m->size = size; x.m = m;
    if (walk(&x, data, data + size, 0)) { e = x.err ? x.err : "bad MP4 structure"; if (err) *err = e; mmp4_close(m); return -1; }
    if (!m->ntrk) { if (err) *err = "no supported H.264/AAC track found"; return -1; }
    return 0;
}

void mmp4_close(mmp4 *m) { int i; for (i = 0; i < m->ntrk; i++) { free(m->trk[i].s); m->trk[i].s = 0; } m->ntrk = 0; }

const mmp4_track *mmp4_find(const mmp4 *m, int kind) {
    int i; for (i = 0; i < m->ntrk; i++) if (m->trk[i].kind == kind) return &m->trk[i];
    return 0;
}
