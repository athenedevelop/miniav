#include "../tmp/source/yuv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t clampb(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }
static uint16_t pack(int l, int r, int g, int b) {
    uint8_t R = clampb((l + r + 128) >> 8), G = clampb((l + g + 128) >> 8), B = clampb((l + b + 128) >> 8);
    return (uint16_t)(((R >> 3) << 11) | ((G >> 2) << 5) | (B >> 3));
}
static size_t off(unsigned w, unsigned x, unsigned y) { return ((size_t)(y >> 2) * (w >> 2) + (x >> 2)) * 16 + ((y & 3) << 2) + (x & 3); }

static void ref(uint16_t *tex, unsigned tw, unsigned th, const uint8_t *const p[3], const int s[3], unsigned w, unsigned h, int bt709, int full_range) {
    int ys = full_range ? 256 : 298, yo = full_range ? 0 : 16;
    int ru = bt709 ? (full_range ? 403 : 459) : (full_range ? 359 : 409);
    int gu = bt709 ? (full_range ? 48 : 55) : (full_range ? 88 : 100);
    int gv = bt709 ? (full_range ? 120 : 136) : (full_range ? 183 : 208);
    int bv = bt709 ? (full_range ? 475 : 541) : (full_range ? 454 : 516);
    unsigned x, y;
    for (y = 0; y < th; y += 2) for (x = 0; x < tw; x += 2) {
        size_t px = off(tw, x, y); uint16_t a = 0, b = 0, c = 0, d = 0;
        if (x < w && y < h) {
            int uu = p[1][(size_t)(y / 2) * s[1] + x / 2] - 128, vv = p[2][(size_t)(y / 2) * s[2] + x / 2] - 128;
            int red = ru * vv, green = -gu * uu - gv * vv, blue = bv * uu;
            int yy = (p[0][(size_t)y * s[0] + x] - yo) * ys;
            a = pack(yy, red, green, blue);
            if (x + 1 < w) { yy = (p[0][(size_t)y * s[0] + x + 1] - yo) * ys; b = pack(yy, red, green, blue); }
            if (y + 1 < h) {
                yy = (p[0][(size_t)(y + 1) * s[0] + x] - yo) * ys; c = pack(yy, red, green, blue);
                if (x + 1 < w) { yy = (p[0][(size_t)(y + 1) * s[0] + x + 1] - yo) * ys; d = pack(yy, red, green, blue); }
            }
        }
        tex[px] = a; tex[px + 1] = b; tex[px + 4] = c; tex[px + 5] = d;
    }
}

int main(void) {
    static const unsigned sizes[][2] = {{1,1},{2,2},{3,5},{17,33},{33,17},{176,144},{320,240},{640,360},{854,480},{853,479},{1280,720}};
    unsigned i, bad = 0; int x, bt709, full_range;
    srand(1);
    for (full_range = 0; full_range <= 1; full_range++)
    for (bt709 = 0; bt709 <= 1; bt709++) for (i = 0; i < sizeof sizes / sizeof *sizes; i++) {
        unsigned w = sizes[i][0], h = sizes[i][1], tw = (w + 3) & ~3u, th = (h + 3) & ~3u;
        int s0 = (int)w + 7, s1 = (int)((w + 1) / 2) + 5;
        size_t n0 = (size_t)s0 * h, n1 = (size_t)s1 * ((h + 1) / 2);
        uint8_t *Y = malloc(n0), *U = malloc(n1), *V = malloc(n1);
        uint16_t *A = malloc((size_t)tw * th * 2), *B = malloc((size_t)tw * th * 2);
        const uint8_t *pl[3] = {Y, U, V}; int st[3] = {s0, s1, s1};
        for (x = 0; x < (int)n0; x++) Y[x] = (uint8_t)rand();
        for (x = 0; x < (int)n1; x++) { U[x] = (uint8_t)rand(); V[x] = (uint8_t)rand(); }
        if (i == 0) { memset(Y, 0, n0); memset(U, 0, n1); memset(V, 255, n1); }
        memset(A, 0xaa, (size_t)tw * th * 2); memset(B, 0x55, (size_t)tw * th * 2);
        ref(A, tw, th, pl, st, w, h, bt709, full_range);
        yuv_to_rgb565(B, tw, th, pl, st, w, h, bt709, full_range);
        if (memcmp(A, B, (size_t)tw * th * 2)) { printf("MISMATCH %ux%u\n", w, h); bad++; }
        else printf("ok %ux%u\n", w, h);
        free(Y); free(U); free(V); free(A); free(B);
    }
    { unsigned u, v; int ok = 1;
      for (u = 0; u < 256; u += 255) for (v = 0; v < 256; v += 255) for (x = 0; x < 256; x++) {
          int yy = (x - 16) * 298, uu = (int)u - 128, vv = (int)v - 128;
          int r = 459 * vv, g = -55 * uu - 136 * vv, b = 541 * uu;
          if (pack(yy, r, g, b) != yuv_pack_pixel(yy, r, g, b) ||
              pack(yy, r, g, b) != YUV_PX(yy, r, g, b)) ok = 0; }
      printf("corner range %s\n", ok ? "ok" : "BAD"); if (!ok) bad++; }
    return bad != 0;
}
