#ifndef YUV_H
#define YUV_H

#include <stddef.h>
#include <stdint.h>

static void yuv_init(void)
{
}

static uint16_t yuv_pack_pixel(int luma, int red, int green, int blue)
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

static void yuv_to_rgb565(uint16_t *tex, unsigned tw, unsigned th,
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

#endif
