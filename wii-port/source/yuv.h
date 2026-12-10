#ifndef YUV_H
#define YUV_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline void yuv_init(void)
{
}

static inline uint16_t yuv_pack_pixel(int luma, int red, int green, int blue)
{
    int r = (luma + red + 128) >> 11;
    int g = (luma + green + 128) >> 10;
    int b = (luma + blue + 128) >> 11;
    r = r < 0 ? 0 : r > 31 ? 31 : r;
    g = g < 0 ? 0 : g > 63 ? 63 : g;
    b = b < 0 ? 0 : b > 31 ? 31 : b;
    return (uint16_t)((r << 11) | (g << 5) | b);
}

static inline uint16_t yuv_legacy_pixel(int l, int r, int g, int b)
{
    return yuv_pack_pixel(l, r, g, b);
}
#define YUV_PX(l, r, g, b) yuv_legacy_pixel((l), (r), (g), (b))

static inline void yuv_to_rgb565(uint16_t *tex, unsigned tw, unsigned th,
                          const uint8_t *const plane[3], const int stride[3],
                          unsigned w, unsigned h, int bt709, int full_range)
{
    unsigned tx, ty, tiles = tw >> 2;
    unsigned cw = (w + 1) >> 1;
    int y_scale = full_range ? 256 : 298;
    int y_offset = full_range ? 0 : 16;
    int ru = bt709 ? (full_range ? 403 : 459) : (full_range ? 359 : 409);
    int gu = bt709 ? (full_range ? 48 : 55) : (full_range ? 88 : 100);
    int gv = bt709 ? (full_range ? 120 : 136) : (full_range ? 183 : 208);
    int bv = bt709 ? (full_range ? 475 : 541) : (full_range ? 454 : 516);
    yuv_init();
    for (ty = 0; ty < th >> 2; ty++) {
        unsigned y0 = ty << 2;
        uint16_t *t = tex + (size_t)ty * tiles * 16;
        for (tx = 0; tx < tiles; tx++, t += 16) {
            unsigned x0 = tx << 2, by, bx;
#ifdef __PPCGEKKO__
            if (!(x0 & 31u) && x0 + 32 < w) {
                unsigned row, ch = (h + 1) >> 1;
                for (row = 0; row < 4 && y0 + row < h; row++)
                    __builtin_prefetch(plane[0] +
                        (size_t)(y0 + row) * (size_t)stride[0] + x0 + 32, 0, 0);
                if ((x0 >> 1) + 16 < cw) {
                    for (row = 0; row < 2 && (y0 >> 1) + row < ch; row++) {
                        size_t offset = (size_t)((y0 >> 1) + row) *
                                        (size_t)stride[1] + (x0 >> 1) + 16;
                        __builtin_prefetch(plane[1] + offset, 0, 0);
                        __builtin_prefetch(plane[2] + offset, 0, 0);
                    }
                }
            }
#endif
            for (by = 0; by < 2; by++) for (bx = 0; bx < 2; bx++) {
                unsigned x = x0 + 2 * bx, y = y0 + 2 * by;
                uint16_t *o = t + by * 8 + bx * 2;
                const uint8_t *yp;
                int uu, vv, red, green, blue;
                if (x >= w || y >= h) { o[0] = o[1] = o[4] = o[5] = 0; continue; }
                if ((x >> 1) >= cw) { o[0] = o[1] = o[4] = o[5] = 0; continue; }
                uu = plane[1][(size_t)(y >> 1) * (size_t)stride[1] + (x >> 1)];
                vv = plane[2][(size_t)(y >> 1) * (size_t)stride[2] + (x >> 1)];
                uu -= 128;
                vv -= 128;
                red = ru * vv;
                green = -gu * uu - gv * vv;
                blue = bv * uu;
                yp = plane[0] + (size_t)y * (size_t)stride[0] + x;
                o[0] = yuv_pack_pixel(y_scale * ((int)yp[0] - y_offset), red, green, blue);
                o[1] = x + 1 < w ? yuv_pack_pixel(y_scale * ((int)yp[1] - y_offset), red, green, blue) : 0;
                if (y + 1 < h) {
                    yp += stride[0];
                    o[4] = yuv_pack_pixel(y_scale * ((int)yp[0] - y_offset), red, green, blue);
                    o[5] = x + 1 < w ? yuv_pack_pixel(y_scale * ((int)yp[1] - y_offset), red, green, blue) : 0;
                } else o[4] = o[5] = 0;
            }
        }
    }
}


static inline unsigned yuv_i8_width(unsigned w) { return (w + 7) & ~7u; }
static inline unsigned yuv_i8_height(unsigned h) { return (h + 3) & ~3u; }
static inline size_t yuv_i8_size(unsigned w, unsigned h)
{
    return (size_t)yuv_i8_width(w) * yuv_i8_height(h);
}
static inline size_t yuv_i8_offset(unsigned tw, unsigned x, unsigned y)
{
    return ((size_t)(y >> 2) * (tw >> 3) + (x >> 3)) * 32 + ((y & 3) << 3) + (x & 7);
}

typedef double yuv_q64 __attribute__((may_alias, aligned(8)));

static void yuv_plane_to_i8(uint8_t *dst, const uint8_t *src, int stride,
                            unsigned w, unsigned h)
{
    unsigned tw = yuv_i8_width(w), th = yuv_i8_height(h);
    unsigned full = w >> 3, ty, tx, i, x;
    int aligned = !(((uintptr_t)src | (uintptr_t)stride) & 7);
    for (ty = 0; ty < th; ty += 4) {
        const uint8_t *r0, *r1, *r2, *r3;
        r0 = src + (size_t)(ty < h ? ty : h - 1) * (size_t)stride;
        r1 = src + (size_t)(ty + 1 < h ? ty + 1 : h - 1) * (size_t)stride;
        r2 = src + (size_t)(ty + 2 < h ? ty + 2 : h - 1) * (size_t)stride;
        r3 = src + (size_t)(ty + 3 < h ? ty + 3 : h - 1) * (size_t)stride;
        for (tx = 0; tx < full; tx++, dst += 32) {
            const size_t o = (size_t)tx * 8;
#if defined(GEKKO) || defined(__PPCGEKKO__)
            __asm__ volatile("dcbz 0,%0" : : "r"(dst) : "memory");
            if (!(tx & 3)) {
                __asm__ volatile("dcbt 0,%0" : : "r"(r0 + o + 64));
                __asm__ volatile("dcbt 0,%0" : : "r"(r1 + o + 64));
                __asm__ volatile("dcbt 0,%0" : : "r"(r2 + o + 64));
                __asm__ volatile("dcbt 0,%0" : : "r"(r3 + o + 64));
            }
#endif
            if (aligned) {
                yuv_q64 a = *(const yuv_q64 *)(r0 + o), b = *(const yuv_q64 *)(r1 + o);
                yuv_q64 c = *(const yuv_q64 *)(r2 + o), d = *(const yuv_q64 *)(r3 + o);
                ((yuv_q64 *)dst)[0] = a; ((yuv_q64 *)dst)[1] = b;
                ((yuv_q64 *)dst)[2] = c; ((yuv_q64 *)dst)[3] = d;
            } else {
                memcpy(dst, r0 + o, 8); memcpy(dst + 8, r1 + o, 8);
                memcpy(dst + 16, r2 + o, 8); memcpy(dst + 24, r3 + o, 8);
            }
        }
        if (full * 8 < tw) {
            const uint8_t *rows[4];
            rows[0] = r0; rows[1] = r1; rows[2] = r2; rows[3] = r3;
            for (i = 0; i < 4; i++)
                for (x = 0; x < 8; x++) {
                    unsigned sx = full * 8 + x;
                    dst[i * 8 + x] = rows[i][sx < w ? sx : w - 1];
                }
            dst += 32;
        }
    }
}


typedef struct {
    int16_t off[3];
    uint8_t ky, kr, kgv, kgu, kb;
} yuv_tev_params;

static inline unsigned yuv_tev_eff(unsigned k) { return k + (k >> 7); }

static uint8_t yuv_tev_konst(double f)
{
    double target = f * 256.0, best_err = 1e9;
    unsigned k, best = 0;
    for (k = 0; k < 256; k++) {
        double err = (double)yuv_tev_eff(k) - target;
        if (err < 0) err = -err;
        if (err < best_err) { best_err = err; best = k; }
    }
    return (uint8_t)best;
}

static void yuv_tev_setup(yuv_tev_params *p, int bt709, int full_range)
{
    int y_scale = full_range ? 256 : 298, y_offset = full_range ? 0 : 16;
    int ru = bt709 ? (full_range ? 403 : 459) : (full_range ? 359 : 409);
    int gu = bt709 ? (full_range ? 48 : 55) : (full_range ? 88 : 100);
    int gv = bt709 ? (full_range ? 120 : 136) : (full_range ? 183 : 208);
    int bv = bt709 ? (full_range ? 475 : 541) : (full_range ? 454 : 516);
    double cy, cr, cgv, cgu, cb, o;
    p->ky = y_scale > 256 ? yuv_tev_konst((y_scale - 256) / 256.0) : 0;
    p->kr = yuv_tev_konst(ru / 512.0);
    p->kgv = yuv_tev_konst(gv / 256.0);
    p->kgu = yuv_tev_konst(gu / 256.0);
    p->kb = yuv_tev_konst(bv / 768.0);
    cy = 1.0 + yuv_tev_eff(p->ky) / 256.0 * (p->ky != 0);
    cr = 2.0 * yuv_tev_eff(p->kr) / 256.0;
    cgv = yuv_tev_eff(p->kgv) / 256.0;
    cgu = yuv_tev_eff(p->kgu) / 256.0;
    cb = 3.0 * yuv_tev_eff(p->kb) / 256.0;
    o = cy * y_offset;
    p->off[0] = (int16_t)floor(-o - cr * 128.0 + 0.5);
    p->off[1] = (int16_t)floor(-o + (cgv + cgu) * 128.0 + 0.5);
    p->off[2] = (int16_t)floor(-o - cb * 128.0 + 0.5);
}

#endif
