#include "maac.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "maac_tab.h"

#define PI_F 3.14159265358979323846

typedef struct { const uint8_t *d; size_t nbytes, pos; int err; } bits_t;

static inline uint32_t peek(const bits_t *b, int n) {
    size_t i = b->pos >> 3; uint32_t v;
    if (i + 4 <= b->nbytes) {
        const uint8_t *p = b->d + i;
        v = (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
    } else {
        int k; v = 0;
        for (k = 0; k < 4; k++) v = v << 8 | (i + (size_t)k < b->nbytes ? b->d[i + k] : 0);
    }
    return n ? v << (b->pos & 7) >> (32 - n) : 0;
}
static inline uint32_t gb(bits_t *b, int n) {
    uint32_t v;
    if (b->pos + (size_t)n > b->nbytes * 8) { b->err = 1; b->pos = b->nbytes * 8; return 0; }
    v = peek(b, n); b->pos += (size_t)n; return v;
}
static int align8(bits_t *b) { b->pos = (b->pos + 7) & ~(size_t)7; return 0; }

#define LUTB 9
static uint16_t hlut[12][1 << LUTB];
static int hlut_ready;
static const uint8_t hmaxl[11] = { 11, 9, 16, 12, 13, 11, 12, 10, 15, 12, 12 };

static void hlut_init(void) {
    int cb, len, i, n, code, first, index;
    if (hlut_ready) return;
    for (cb = 0; cb < 12; cb++) {
        const uint8_t *cnt = cb == 11 ? hcbsf_cnt : hcb_tab[cb].cnt; const uint16_t *sym = cb == 11 ? hcbsf_sym : hcb_tab[cb].sym;
        int ml = cb == 11 ? 19 : hmaxl[cb];
        code = 0; first = 0; index = 0;
        for (len = 1; len <= ml; len++) {
            n = cnt[len];
            if (len <= LUTB) {
                for (i = 0; i < n; i++) {
                    int c = (first + i) << (LUTB - len), k;
                    for (k = 0; k < (1 << (LUTB - len)); k++) hlut[cb][c + k] = (uint16_t)((len << 9) | sym[index + i]);
                }
            }
            index += n;
            first = (first + n) << 1;
            (void)code;
        }
    }
    hlut_ready = 1;
}

static inline int hcb_dec(bits_t *b, int cb, const uint8_t *cnt, const uint16_t *sym, int maxlen) {
    uint32_t v = peek(b, maxlen); int code = 0, first = 0, index = 0, len;
    unsigned e = hlut[cb][v >> (maxlen - LUTB)];
    if (e) {
        len = (int)(e >> 9);
        if (b->pos + (size_t)len > b->nbytes * 8) { b->err = 1; return 0; }
        b->pos += (size_t)len; return (int)(e & 511);
    }
    for (len = 1; len <= maxlen; len++) {
        int c = cnt[len];
        code = (code << 1) | (int)((v >> (maxlen - len)) & 1);
        if (code - first < c) {
            if (b->pos + (size_t)len > b->nbytes * 8) { b->err = 1; return 0; }
            b->pos += (size_t)len; return sym[index + code - first];
        }
        index += c; first = (first + c) << 1;
    }
    b->err = 1; return 0;
}

enum { ONLY_LONG = 0, LONG_START = 1, EIGHT_SHORT = 2, LONG_STOP = 3 };

typedef struct {
    int win_seq, shape, max_sfb, ngroups, glen[8], nwin;
    const uint16_t *swb; int swb_n;
} info_t;

typedef struct { int len, order, dir; float k[20]; } tnsf_t;

typedef struct {
    info_t ii;
    int global_gain;
    uint8_t cb[8][64]; int sf[8][64];
    int pulse_n, pulse_start, pulse_off[4], pulse_amp[4];
    int tns_n[8]; tnsf_t tns[8][3];
    int ms[8][64];
    int q[1024]; float spec[1024];
} ics_t;

typedef struct { int M, n; float pre[1024], post[1024], tw[512]; uint16_t rev[512]; } dct_t;

typedef struct { float ov[1024]; int prev_shape; } slot_t;

struct maac {
    int sr_idx, chcfg, configured;
    maac_info info;
    const char *err;
    uint32_t rng;
    float sftab[256], pow43[8192];
    float win[2][2][1024];
    dct_t dl, ds;
    slot_t slot[MAAC_MAX_CHANNELS];
    float out[MAAC_MAX_CHANNELS][1024];
    ics_t ics[2];
    float buf[2048], tmp[2048], wk[2048];
    uint8_t *stream_data;
    size_t stream_size, stream_pos, stream_cap;
    int stream_ended;
};

static int fail(maac *d, const char *m, int code) { d->err = m; return code; }

static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0, h = x / 2; int k;
    for (k = 1; k < 100; k++) { term *= (h / k) * (h / k); sum += term; if (term < 1e-12 * sum) break; }
    return sum;
}

static void make_kbd(float *w, int M, double alpha) {
    double *k = (double *)malloc((size_t)(M + 1) * sizeof(double)), tot = 0, acc = 0; int n;
    if (!k) { for (n = 0; n < M; n++) w[n] = 0; return; }
    for (n = 0; n <= M; n++) {
        double r = 2.0 * n / M - 1.0;
        k[n] = bessel_i0(PI_F * alpha * sqrt(1.0 - r * r)); tot += k[n];
    }
    for (n = 0; n < M; n++) { acc += k[n]; w[n] = (float)sqrt(acc / tot); }
    free(k);
}

static void make_dct(dct_t *t, int M) {
    int i, n = M / 2;
    t->M = M; t->n = n;
    for (i = 0; i < n; i++) {
        double a = PI_F * (4 * i + 1) / (4.0 * M), c = PI_F * i / M;
        t->pre[2 * i] = (float)cos(a); t->pre[2 * i + 1] = (float)-sin(a);
        t->post[2 * i] = (float)cos(c); t->post[2 * i + 1] = (float)-sin(c);
    }
    for (i = 0; i < n; i++) {
        int j = 0, bit = n >> 1, x = i;
        for (; bit; bit >>= 1, x >>= 1) if (x & 1) j |= bit;
        t->rev[i] = (uint16_t)j;
    }
    for (i = 0; i < n / 2; i++) { t->tw[2 * i] = (float)cos(2 * PI_F * i / n); t->tw[2 * i + 1] = (float)-sin(2 * PI_F * i / n); }
}

static void fft(float *z, int n, const float *tw, const uint16_t *rev) {
    int i, len, half, step, k;
    for (i = 0; i < n; i++) {
        int j = rev[i];
        if (i < j) { float t = z[2*i]; z[2*i] = z[2*j]; z[2*j] = t; t = z[2*i+1]; z[2*i+1] = z[2*j+1]; z[2*j+1] = t; }
    }
    for (i = 0; i < n; i += 4) {
        float *a = z + 2 * i;
        float r0 = a[0] + a[2], i0 = a[1] + a[3], r1 = a[0] - a[2], i1 = a[1] - a[3];
        float r2 = a[4] + a[6], i2 = a[5] + a[7], r3 = a[4] - a[6], i3 = a[5] - a[7];
        a[0] = r0 + r2; a[1] = i0 + i2; a[4] = r0 - r2; a[5] = i0 - i2;
        a[2] = r1 + i3; a[3] = i1 - r3; a[6] = r1 - i3; a[7] = i1 + r3;
    }
    for (len = 8; len <= n; len <<= 1) {
        half = len >> 1; step = n / len;
        for (i = 0; i < n; i += len) {
            float *a = z + 2 * i, *b = a + len;
            for (k = 0; k < half; k++, a += 2, b += 2) {
                float wr = tw[2 * k * step], wi = tw[2 * k * step + 1];
                float tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
                b[0] = a[0] - tr; b[1] = a[1] - ti; a[0] += tr; a[1] += ti;
            }
        }
    }
}

static void dct4(const dct_t *t, float *x, float *z) {
    int M = t->M, n = t->n, i;
    for (i = 0; i < n; i++) {
        float re = x[2 * i], im = x[M - 1 - 2 * i], c = t->pre[2 * i], s = t->pre[2 * i + 1];
        z[2 * i] = re * c - im * s; z[2 * i + 1] = re * s + im * c;
    }
    fft(z, n, t->tw, t->rev);
    for (i = 0; i < n; i++) {
        float c = t->post[2 * i], s = t->post[2 * i + 1];
        float tr = z[2 * i] * c - z[2 * i + 1] * s, ti = z[2 * i] * s + z[2 * i + 1] * c;
        x[2 * i] = tr; x[M - 1 - 2 * i] = -ti;
    }
}

static void imdct(const dct_t *t, const float *spec, float *out, float *work, float *z) {
    int M = t->M, n; float sc = 1.0f / (float)M;
    memcpy(work, spec, (size_t)M * sizeof(float));
    dct4(t, work, z);
    for (n = 0; n < M / 2; n++) out[n] = work[M / 2 + n] * sc;
    for (n = M / 2; n < 3 * M / 2; n++) out[n] = -work[3 * M / 2 - 1 - n] * sc;
    for (n = 3 * M / 2; n < 2 * M; n++) out[n] = -work[n - 3 * M / 2] * sc;
}

maac *maac_new(void) {
    hlut_init();
    maac *d = (maac *)calloc(1, sizeof *d); int i, n;
    if (!d) return 0;
    for (i = 0; i < 256; i++) d->sftab[i] = (float)pow(2.0, (i - 100) * 0.25);
    for (i = 0; i < 8192; i++) d->pow43[i] = (float)pow((double)i, 4.0 / 3.0);
    for (n = 0; n < 1024; n++) d->win[0][0][n] = (float)sin(PI_F / 2048.0 * (n + 0.5));
    for (n = 0; n < 128; n++) d->win[0][1][n] = (float)sin(PI_F / 256.0 * (n + 0.5));
    make_kbd(d->win[1][0], 1024, 4.0);
    make_kbd(d->win[1][1], 128, 6.0);
    make_dct(&d->dl, 1024); make_dct(&d->ds, 128);
    d->rng = 0x1f2e3d4cu;
    return d;
}
void maac_free(maac *d) {
    if (!d) return;
    free(d->stream_data);
    free(d);
}

int maac_stream_push(maac *d, const uint8_t *data, size_t size) {
    size_t need;
    uint8_t *p;
    if (!d) return MAAC_ERROR;
    if (size == 0) return MAAC_OK;
    if (!data) return fail(d, "null stream data", MAAC_ERROR);
    need = d->stream_size + size;
    if (need < d->stream_size) return fail(d, "stream too large", MAAC_ERROR);
    if (need > d->stream_cap) {
        size_t cap = d->stream_cap ? d->stream_cap : 4096;
        while (cap < need) { if (cap > (size_t)-1 / 2) { cap = need; break; } cap *= 2; }
        p = (uint8_t *)realloc(d->stream_data, cap);
        if (!p) return fail(d, "out of memory", MAAC_ERROR);
        d->stream_data = p; d->stream_cap = cap;
    }
    memcpy(d->stream_data + d->stream_size, data, size);
    d->stream_size += size;
    return MAAC_OK;
}

int maac_stream_next(maac *d, int16_t *pcm) {
    const uint8_t *raw;
    size_t raw_size, pos;
    int sr, ch, r;
    if (!d || !pcm) return MAAC_ERROR;
    pos = d->stream_pos;
    raw_size = 0;
    r = (int)maac_adts_next(d->stream_data, d->stream_size, &pos, &raw, &raw_size, &sr, &ch);
    if (r <= 0) {
        d->stream_pos = d->stream_size > 7 ? d->stream_size - 7 : d->stream_pos;
        if (d->stream_ended) return MAAC_OK;
        return MAAC_OK;
    }
    d->stream_pos = pos;
    if (maac_set_config(d, sr, ch) != MAAC_OK) return MAAC_ERROR;
    r = maac_decode(d, raw, raw_size, pcm);
    if (r < 0) {

        d->stream_pos = pos;
        return r;
    }
    return r;
}

void maac_stream_end(maac *d) {
    if (d) d->stream_ended = 1;
}

size_t maac_stream_buffered(const maac *d) {
    if (!d) return 0;
    return d->stream_size - d->stream_pos;
}
const maac_info *maac_get_info(const maac *d) { return &d->info; }
const char *maac_error(const maac *d) { return d->err ? d->err : ""; }

int maac_set_config(maac *d, int sr_index, int channel_config) {
    if (sr_index < 0 || sr_index > 11 || channel_config < 0 || channel_config > 7)
        return fail(d, "bad AAC config", MAAC_ERROR);
    if (d->configured && d->sr_idx == sr_index && d->chcfg == channel_config) return MAAC_OK;
    memset(d->slot, 0, sizeof d->slot);
    d->sr_idx = sr_index; d->chcfg = channel_config; d->configured = 1;
    d->info.sample_rate = sr_tab[sr_index];
    {   static const uint8_t nch[8] = { 0, 1, 2, 3, 4, 5, 6, 8 };
    d->info.channels = nch[channel_config]; }
    return MAAC_OK;
}

int maac_set_asc(maac *d, const uint8_t *asc, size_t size) {
    bits_t b; int ot, sr, cc;
    b.d = asc; b.nbytes = size; b.pos = 0; b.err = 0;
    ot = (int)gb(&b, 5); if (ot == 31) ot = 32 + (int)gb(&b, 6);
    sr = (int)gb(&b, 4); if (sr == 15) return fail(d, "explicit sample rate unsupported", MAAC_UNSUPPORTED);
    cc = (int)gb(&b, 4);
    if (ot == 5 || ot == 29) {
        int ext_sr = (int)gb(&b, 4);
        if (ext_sr == 15) gb(&b, 24);
        ot = (int)gb(&b, 5); if (ot == 31) ot = 32 + (int)gb(&b, 6);
    }
    if (b.err) return fail(d, "bad AudioSpecificConfig", MAAC_ERROR);
    if (ot != 2) return fail(d, "only AAC-LC supported", MAAC_UNSUPPORTED);
    return maac_set_config(d, sr, cc);
}

size_t maac_adts_next(const uint8_t *buf, size_t size, size_t *pos, const uint8_t **raw,
                      size_t *raw_size, int *sr_index, int *channel_config) {
    size_t i = *pos;
    while (i + 7 <= size) {
        if (buf[i] == 0xFF && (buf[i + 1] & 0xF6) == 0xF0) {
            size_t len = ((size_t)(buf[i + 3] & 3) << 11) | ((size_t)buf[i + 4] << 3) | (buf[i + 5] >> 5);
            size_t hdr = (buf[i + 1] & 1) ? 7 : 9;
            int sr = (buf[i + 2] >> 2) & 15;
            if (len >= hdr && sr < 12 && i + len <= size) {
                *raw = buf + i + hdr; *raw_size = len - hdr;
                *sr_index = sr; *channel_config = ((buf[i + 2] & 1) << 2) | (buf[i + 3] >> 6);
                *pos = i + len; return len;
            }
        }
        i++;
    }
    *pos = size; return 0;
}

static int parse_info(maac *d, bits_t *b, info_t *ii) {
    int i, grouping;
    memset(ii, 0, sizeof *ii);
    gb(b, 1); ii->win_seq = (int)gb(b, 2); ii->shape = (int)gb(b, 1);
    ii->ngroups = 1; ii->glen[0] = 1;
    if (ii->win_seq == EIGHT_SHORT) {
        ii->max_sfb = (int)gb(b, 4); grouping = (int)gb(b, 7); ii->nwin = 8;
        for (i = 0; i < 7; i++) {
            if (grouping & (1 << (6 - i))) ii->glen[ii->ngroups - 1]++;
            else ii->glen[ii->ngroups++] = 1;
        }
        ii->swb = swb_short_tab[d->sr_idx]; ii->swb_n = swb_short_n[d->sr_idx];
    } else {
        ii->max_sfb = (int)gb(b, 6); ii->nwin = 1;
        if (gb(b, 1)) return fail(d, "AAC prediction (Main/LTP) unsupported", MAAC_UNSUPPORTED);
        ii->swb = swb_long_tab[d->sr_idx]; ii->swb_n = swb_long_n[d->sr_idx];
    }
    if (b->err || ii->max_sfb > ii->swb_n) return fail(d, "bad ics_info", MAAC_ERROR);
    return MAAC_OK;
}

static int get_escape(bits_t *b) {
    int n = 4;
    while (gb(b, 1)) { if (++n > 12 || b->err) { b->err = 1; return 0; } }
    return (1 << n) + (int)gb(b, n);
}

static void spec_cb(bits_t *b, int cb, int *q, int n) {
    const hcb_t *h = &hcb_tab[cb - 1]; int i, j;
    if (cb <= 4) {
        for (i = 0; i < n && !b->err; i += 4) {
            int idx = hcb_dec(b, cb - 1, h->cnt, h->sym, hmaxl[cb - 1]), v[4];
            v[0] = idx / 27; v[1] = (idx / 9) % 3; v[2] = (idx / 3) % 3; v[3] = idx % 3;
            for (j = 0; j < 4; j++) {
                if (cb <= 2) v[j] -= 1;
                else if (v[j] && gb(b, 1)) v[j] = -v[j];
                q[i + j] = v[j];
            }
        }
    } else {
        int base = cb <= 6 ? 9 : cb <= 8 ? 8 : cb <= 10 ? 13 : 17;
        for (i = 0; i < n && !b->err; i += 2) {
            int idx = hcb_dec(b, cb - 1, h->cnt, h->sym, hmaxl[cb - 1]), a, c, sa = 0, sc = 0;
            if (cb <= 6) { a = idx / 9 - 4; c = idx % 9 - 4; }
            else {
                a = idx / base; c = idx % base;
                if (a) sa = (int)gb(b, 1);
                if (c) sc = (int)gb(b, 1);
                if (cb == 11) { if (a == 16) a = get_escape(b); if (c == 16) c = get_escape(b); }
                if (sa) a = -a;
                if (sc) c = -c;
            }
            q[i] = a; q[i + 1] = c;
        }
    }
}

static int parse_ics(maac *d, bits_t *b, ics_t *c, int common) {
    info_t *ii; int g, sfb, w, r, k, w0;
    c->global_gain = (int)gb(b, 8);
    if (!common) { r = parse_info(d, b, &c->ii); if (r) return r; }
    ii = &c->ii;
    memset(c->cb, 0, sizeof c->cb); memset(c->sf, 0, sizeof c->sf);

    {   int bits = ii->win_seq == EIGHT_SHORT ? 3 : 5, esc = (1 << bits) - 1;
        for (g = 0; g < ii->ngroups; g++) {
            k = 0;
            while (k < ii->max_sfb) {
                int cb = (int)gb(b, 4), len = 0, inc;
                do { inc = (int)gb(b, bits); len += inc; } while (inc == esc && !b->err);
                if (b->err || cb == 12 || len == 0 || k + len > ii->max_sfb) return fail(d, "bad section data", MAAC_ERROR);
                for (r = 0; r < len; r++) c->cb[g][k + r] = (uint8_t)cb;
                k += len;
            }
        }
    }

    {   int sfv = c->global_gain, noise = c->global_gain - 90, is = 0, first = 1;
        for (g = 0; g < ii->ngroups; g++) for (sfb = 0; sfb < ii->max_sfb; sfb++) {
            int cb = c->cb[g][sfb];
            if (cb == 0) continue;
            if (cb >= 14) { is += hcb_dec(b, 11, hcbsf_cnt, hcbsf_sym, 19) - 60; c->sf[g][sfb] = is; }
            else if (cb == 13) {
                if (first) { noise += (int)gb(b, 9) - 256; first = 0; }
                else noise += hcb_dec(b, 11, hcbsf_cnt, hcbsf_sym, 19) - 60;
                c->sf[g][sfb] = noise;
            } else {
                sfv += hcb_dec(b, 11, hcbsf_cnt, hcbsf_sym, 19) - 60;
                if (sfv < 0 || sfv > 255) return fail(d, "scalefactor out of range", MAAC_ERROR);
                c->sf[g][sfb] = sfv;
            }
            if (b->err) return fail(d, "bitstream error (scalefactors)", MAAC_ERROR);
        }
    }

    c->pulse_n = 0;
    if (gb(b, 1)) {
        if (ii->win_seq == EIGHT_SHORT) return fail(d, "pulse data in short window", MAAC_ERROR);
        c->pulse_n = (int)gb(b, 2) + 1; c->pulse_start = (int)gb(b, 6);
        for (r = 0; r < c->pulse_n; r++) { c->pulse_off[r] = (int)gb(b, 5); c->pulse_amp[r] = (int)gb(b, 4); }
        if (c->pulse_start >= ii->swb_n) return fail(d, "bad pulse data", MAAC_ERROR);
    }

    memset(c->tns_n, 0, sizeof c->tns_n);
    if (gb(b, 1)) {
        int sh = ii->win_seq == EIGHT_SHORT;
        for (w = 0; w < ii->nwin; w++) {
            int nf = (int)gb(b, sh ? 1 : 2), res = 0, f;
            c->tns_n[w] = nf;
            if (nf) res = (int)gb(b, 1);
            for (f = 0; f < nf; f++) {
                tnsf_t *t = &c->tns[w][f]; int comp, bits, i;
                t->len = (int)gb(b, sh ? 4 : 6); t->order = (int)gb(b, sh ? 3 : 5); t->dir = 0;
                if (t->order > 20) return fail(d, "bad TNS order", MAAC_ERROR);
                if (t->order) {
                    t->dir = (int)gb(b, 1); comp = (int)gb(b, 1); bits = res + 3 - comp;
                    for (i = 0; i < t->order; i++) {
                        int idx = (int)gb(b, bits), res_bits = res + 3;
                        double iq;
                        if (idx & (1 << (bits - 1))) idx -= 1 << bits;
                        iq = ((1 << (res_bits - 1)) + (idx >= 0 ? -0.5 : 0.5)) / (PI_F / 2.0);
                        #ifndef MAAC_TNS_SIGN
#define MAAC_TNS_SIGN 1.0
#endif
t->k[i] = (float)(MAAC_TNS_SIGN * sin(idx / iq));
                                          }
                                      }
                                  }
                              }
                          }
                          if (gb(b, 1)) return fail(d, "SSR gain control unsupported", MAAC_UNSUPPORTED);
                          if (b->err) return fail(d, "bitstream error (side info)", MAAC_ERROR);

                          memset(c->q, 0, sizeof c->q);
                          w0 = 0;
                          for (g = 0; g < ii->ngroups; g++) {
                              for (sfb = 0; sfb < ii->max_sfb; sfb++) {
                                  int cb = c->cb[g][sfb], width = ii->swb[sfb + 1] - ii->swb[sfb];
                                  if (cb == 0 || cb >= 13) continue;
                                  for (w = w0; w < w0 + ii->glen[g]; w++)
                                      spec_cb(b, cb, c->q + (ii->win_seq == EIGHT_SHORT ? w * 128 : 0) + ii->swb[sfb], width);
                                  if (b->err) return fail(d, "bitstream error (spectral data)", MAAC_ERROR);
                              }
                              w0 += ii->glen[g];
                          }
                          if (c->pulse_n) {
                              k = ii->swb[c->pulse_start];
                              for (r = 0; r < c->pulse_n; r++) {
                                  k += c->pulse_off[r];
                                  if (k >= 1024) return fail(d, "bad pulse position", MAAC_ERROR);
                                  c->q[k] += c->q[k] > 0 ? c->pulse_amp[r] : -c->pulse_amp[r];
                              }
                          }
                          return MAAC_OK;
                      }

#define FOR_BANDS(c, ...)                                                                           \
{ int g_, w0_ = 0, sfb_, w_; const info_t *ii_ = &(c)->ii;                                       \
    for (g_ = 0; g_ < ii_->ngroups; g_++) {                                                        \
        for (sfb_ = 0; sfb_ < ii_->max_sfb; sfb_++) {                                                \
            int off_ = ii_->swb[sfb_], width_ = ii_->swb[sfb_ + 1] - off_, cb_ = (c)->cb[g_][sfb_];    \
            for (w_ = w0_; w_ < w0_ + ii_->glen[g_]; w_++) {                                           \
                int base_ = (ii_->win_seq == EIGHT_SHORT ? w_ * 128 : 0) + off_; (void)cb_; (void)width_; (void)base_; \
                __VA_ARGS__                                                                              \
            } } w0_ += ii_->glen[g_]; } }

static void dequant(maac *d, ics_t *c) {
    memset(c->spec, 0, sizeof c->spec);
    FOR_BANDS(c, {
        float *s = c->spec + base_; int i;
        if (cb_ >= 1 && cb_ <= 11) {
            float sc = d->sftab[c->sf[g_][sfb_]];
            for (i = 0; i < width_; i++) {
                int q = c->q[base_ + i], a = q < 0 ? -q : q; float v;
                if (a > 8191) a = 8191;
                v = d->pow43[a] * sc; s[i] = q < 0 ? -v : v;
            }
        } else if (cb_ == 13) {
            double en = 0; float sc;
            for (i = 0; i < width_; i++) {
                float v; d->rng = d->rng * 1664525u + 1013904223u;
                v = (float)(int32_t)d->rng; s[i] = v; en += (double)v * v;
            }
            if (en > 0) {
                sc = (float)(pow(2.0, 0.25 * c->sf[g_][sfb_]) / sqrt(en));
                for (i = 0; i < width_; i++) s[i] *= sc;
            }
        }
    })
}

static void stereo(ics_t *l, ics_t *r, int msmode) {
    FOR_BANDS(l, {
        float *a = l->spec + base_, *b = r->spec + base_; int i, cbr = r->cb[g_][sfb_];
        if (cbr == 14 || cbr == 15) {
            float sc = (float)pow(0.5, 0.25 * r->sf[g_][sfb_]);
            if (cbr == 14) sc = -sc;
            if (l->ms[g_][sfb_]) sc = -sc;
            for (i = 0; i < width_; i++) b[i] = a[i] * sc;
        } else if (msmode && l->ms[g_][sfb_] && cb_ < 13 && cbr < 13) {
            for (i = 0; i < width_; i++) { float m = a[i], s = b[i]; a[i] = m + s; b[i] = m - s; }
        }
    })
}

static void tns_apply(maac *d, ics_t *c) {
    const info_t *ii = &c->ii; int w, f, sh = ii->win_seq == EIGHT_SHORT;
    int lim = sh ? tns_max_short[d->sr_idx] : tns_max_long[d->sr_idx];
    if (lim > ii->max_sfb) lim = ii->max_sfb;
    for (w = 0; w < ii->nwin; w++) {
        int bottom = ii->swb_n;
        for (f = 0; f < c->tns_n[w]; f++) {
            const tnsf_t *t = &c->tns[w][f]; float a[21], tmp[21]; int top = bottom, m, i, start, end, size, inc;
            float *x;
            bottom = top - t->len; if (bottom < 0) bottom = 0;
            if (!t->order) continue;
            a[0] = 1;
            for (m = 1; m <= t->order; m++) {
                for (i = 1; i < m; i++) tmp[i] = a[i] + t->k[m - 1] * a[m - i];
                for (i = 1; i < m; i++) a[i] = tmp[i];
                a[m] = t->k[m - 1];
            }
            start = ii->swb[bottom < lim ? bottom : lim]; end = ii->swb[top < lim ? top : lim];
            size = end - start; if (size <= 0) continue;
            x = c->spec + (sh ? w * 128 : 0);
            if (t->dir) { inc = -1; start = end - 1; } else inc = 1;
            for (m = 0; m < size; m++, start += inc)
                for (i = 1; i <= (m < t->order ? m : t->order); i++) x[start] -= x[start - i * inc] * a[i];
        }
    }
}

static void synth(maac *d, const ics_t *c, int si) {
    slot_t *s = &d->slot[si]; const info_t *ii = &c->ii; float *buf = d->buf; int n, w;
    int pv = s->prev_shape, cu = ii->shape;
    if (ii->win_seq == EIGHT_SHORT) {
        memset(buf, 0, 2048 * sizeof(float));
        for (w = 0; w < 8; w++) {
            const float *rise = d->win[w == 0 ? pv : cu][1], *fall = d->win[cu][1];
            imdct(&d->ds, c->spec + 128 * w, d->tmp, d->wk, d->wk + 128);
            for (n = 0; n < 128; n++) buf[448 + 128 * w + n] += d->tmp[n] * rise[n];
            for (n = 128; n < 256; n++) buf[448 + 128 * w + n] += d->tmp[n] * fall[255 - n];
        }
    } else {
        const float *lw = d->win[pv][0], *rw = d->win[cu][0], *sl = d->win[pv][1], *sr = d->win[cu][1];
        imdct(&d->dl, c->spec, d->tmp, d->wk, d->wk + 1024);
        const float *t = d->tmp;
        switch (ii->win_seq) {
            case ONLY_LONG:
                for (n = 0; n < 1024; n++) { buf[n] = t[n] * lw[n]; buf[1024 + n] = t[1024 + n] * rw[1023 - n]; }
                break;
            case LONG_START:
                for (n = 0; n < 1024; n++) buf[n] = t[n] * lw[n];
                for (n = 1024; n < 1472; n++) buf[n] = t[n];
                for (n = 1472; n < 1600; n++) buf[n] = t[n] * sr[127 - (n - 1472)];
                for (n = 1600; n < 2048; n++) buf[n] = 0.0f;
                break;
            default:
                for (n = 0; n < 448; n++) buf[n] = 0.0f;
                for (n = 448; n < 576; n++) buf[n] = t[n] * sl[n - 448];
                for (n = 576; n < 1024; n++) buf[n] = t[n];
                for (n = 1024; n < 2048; n++) buf[n] = t[n] * rw[2047 - n];
                break;
        }
    }
    for (n = 0; n < 1024; n++) { d->out[si][n] = s->ov[n] + buf[n]; s->ov[n] = buf[1024 + n]; }
    s->prev_shape = cu;
}

static int skip_bytes(bits_t *b, size_t n) {
    if (b->pos + n * 8 > b->nbytes * 8) { b->err = 1; return -1; }
    b->pos += n * 8; return 0;
}

static int parse_pce(bits_t *b) {
    int i, nf, ns, nb, nl, na, nc;
    gb(b, 4); gb(b, 2); gb(b, 4);
    nf = (int)gb(b, 4); ns = (int)gb(b, 4); nb = (int)gb(b, 4); nl = (int)gb(b, 2); na = (int)gb(b, 3); nc = (int)gb(b, 4);
    if (gb(b, 1)) gb(b, 4);
    if (gb(b, 1)) gb(b, 4);
    if (gb(b, 1)) gb(b, 3);
    for (i = 0; i < nf + ns + nb; i++) gb(b, 5);
    for (i = 0; i < nl; i++) gb(b, 4);
    for (i = 0; i < na; i++) gb(b, 4);
    for (i = 0; i < nc; i++) gb(b, 5);
    align8(b);
    i = (int)gb(b, 8);
    return skip_bytes(b, (size_t)i);
}

static const uint8_t perm_tab[8][8] = {
    {0}, {0}, {0, 1}, {2, 0, 1}, {2, 0, 1, 3}, {2, 0, 1, 3, 4}, {2, 0, 1, 4, 5, 3}, {2, 0, 1, 6, 7, 4, 5, 3}
};

int maac_decode(maac *d, const uint8_t *data, size_t size, int16_t *pcm) {
    bits_t b; int nslot = 0, r, i, ch, n;
static const uint8_t nch_cfg[8] = { 0, 1, 2, 3, 4, 5, 6, 8 };
if (!d->configured) return fail(d, "decoder not configured", MAAC_ERROR);
b.d = data; b.nbytes = size; b.pos = 0; b.err = 0;
for (;;) {
    int id = (int)gb(&b, 3);
    if (b.err) return fail(d, "truncated frame", MAAC_ERROR);
    if (id == 7) break;
    switch (id) {
        case 0: case 3:
            gb(&b, 4);
            if (nslot >= MAAC_MAX_CHANNELS) return fail(d, "too many channels", MAAC_ERROR);
            if ((r = parse_ics(d, &b, &d->ics[0], 0)) != 0) return r;
            dequant(d, &d->ics[0]); tns_apply(d, &d->ics[0]); synth(d, &d->ics[0], nslot++);
        break;
        case 1: {
            int common, msmode = 0;
            gb(&b, 4); common = (int)gb(&b, 1);
            if (nslot + 2 > MAAC_MAX_CHANNELS) return fail(d, "too many channels", MAAC_ERROR);
            memset(d->ics[0].ms, 0, sizeof d->ics[0].ms);
            if (common) {
                int g, sfb;
                if ((r = parse_info(d, &b, &d->ics[0].ii)) != 0) return r;
                d->ics[1].ii = d->ics[0].ii;
                msmode = (int)gb(&b, 2);
                if (msmode == 3) return fail(d, "bad ms_mask_present", MAAC_ERROR);
                for (g = 0; g < d->ics[0].ii.ngroups; g++) for (sfb = 0; sfb < d->ics[0].ii.max_sfb; sfb++)
                    d->ics[0].ms[g][sfb] = msmode == 1 ? (int)gb(&b, 1) : msmode == 2;
            }
            if ((r = parse_ics(d, &b, &d->ics[0], common)) != 0) return r;
            if ((r = parse_ics(d, &b, &d->ics[1], common)) != 0) return r;
            dequant(d, &d->ics[0]); dequant(d, &d->ics[1]);
            if (common) stereo(&d->ics[0], &d->ics[1], msmode);
            tns_apply(d, &d->ics[0]); tns_apply(d, &d->ics[1]);
            synth(d, &d->ics[0], nslot++); synth(d, &d->ics[1], nslot++);
            break; }
        case 2: return fail(d, "coupling channel element unsupported", MAAC_UNSUPPORTED);
        case 4: {
            int cnt, align = (int)gb(&b, 1);
            gb(&b, 4); cnt = (int)gb(&b, 8); if (cnt == 255) cnt += (int)gb(&b, 8);
            if (align) align8(&b);
            if (skip_bytes(&b, (size_t)cnt)) return fail(d, "truncated DSE", MAAC_ERROR);
            break; }
        case 5: if (parse_pce(&b)) return fail(d, "bad PCE", MAAC_ERROR); break;
        case 6: {
            int cnt = (int)gb(&b, 4); if (cnt == 15) cnt += (int)gb(&b, 8) - 1;
            if (skip_bytes(&b, (size_t)cnt)) return fail(d, "truncated FIL", MAAC_ERROR);
            break; }
    }
    if (b.err) return fail(d, "bitstream error", MAAC_ERROR);
}
if (d->chcfg == 0 && d->info.channels == 0) d->info.channels = nslot;
n = d->info.channels;
if (pcm) {
    const uint8_t *perm = (d->chcfg > 0 && nslot == nch_cfg[d->chcfg]) ? perm_tab[d->chcfg] : 0;
    for (i = 0; i < 1024 * n; i++) pcm[i] = 0;
    for (ch = 0; ch < nslot && ch < n; ch++) {
        int oc = perm ? perm[ch] : ch;
        for (i = 0; i < 1024; i++) {
            float v = d->out[ch][i];
            v = v > 32767.0f ? 32767.0f : v < -32768.0f ? -32768.0f : v;
            pcm[i * n + oc] = (int16_t)(v >= 0 ? v + 0.5f : v - 0.5f);
        }
    }
}
return MAAC_FRAME_SAMPLES;
                                  }
