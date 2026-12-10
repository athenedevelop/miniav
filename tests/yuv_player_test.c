#define main player_main
#include "../player/player.c"
#undef main
#include <math.h>

static double sample(const uint8_t *p, int stride, int w, int h, double x, double y) {
    int x0, y0, x1, y1; double fx, fy;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (x > w - 1) x = w - 1;
    if (y > h - 1) y = h - 1;
    x0 = (int)x; y0 = (int)y; x1 = x0 + 1 < w ? x0 + 1 : x0; y1 = y0 + 1 < h ? y0 + 1 : y0;
    fx = x - x0; fy = y - y0;
    return (p[y0 * stride + x0] * (1 - fx) + p[y0 * stride + x1] * fx) * (1 - fy) +
           (p[y1 * stride + x0] * (1 - fx) + p[y1 * stride + x1] * fx) * fy;
}
static int ref_px(const m264_frame *f, int dw, int dh, int x, int y, int csp) {
    yuvk_t k; int w = f->width, h = f->height, cw = (w + 1) / 2, ch = (h + 1) / 2;
    double lx = (x + 0.5) * w / dw - 0.5, ly = (y + 0.5) * h / dh - 0.5;
    double Y = sample(f->plane[0], f->stride[0], w, h, lx, ly);
    double U = sample(f->plane[1], f->stride[1], cw, ch, lx / 2, (ly - 0.5) / 2) - 128;
    double V = sample(f->plane[2], f->stride[2], cw, ch, lx / 2, (ly - 0.5) / 2) - 128;
    double c;
    yuvk_init(&k, csp);
    c = k.ys * (Y - k.yo);
    return (clamp8((int)floor((c + k.ru * V) / 256 + 0.5)) << 16) |
           (clamp8((int)floor((c - k.gu * U - k.gv * V) / 256 + 0.5)) << 8) |
           clamp8((int)floor((c + k.bv * U) / 256 + 0.5));
}
static int diff(uint32_t a, uint32_t b) {
    int i, m = 0;
    for (i = 0; i < 24; i += 8) { int d = abs((int)((a >> i) & 255) - (int)((b >> i) & 255)); if (d > m) m = d; }
    return m;
}
int main(void) {
    int bad = 0, worst = 0, csp, i, t; srand(7);
    static const int sizes[][4] = { {8, 2, 8, 2}, {16, 6, 16, 6}, {64, 16, 64, 16}, {64, 16, 32, 8},
                                    {64, 16, 160, 40}, {35, 11, 35, 11}, {35, 11, 101, 57}, {640, 360, 1280, 720} };
    for (csp = 0; csp < 4; csp++) for (t = 0; t < (int)(sizeof sizes / sizeof sizes[0]); t++) {
        int w = sizes[t][0], h = sizes[t][1], dw = sizes[t][2], dh = sizes[t][3], x, y;
        int sy = w + 3, cw = (w + 1) / 2, ch = (h + 1) / 2, sc = cw + 3;
        uint8_t *Y = malloc((size_t)sy * h), *U = malloc((size_t)sc * ch), *V = malloc((size_t)sc * ch);
        uint32_t *out = malloc((size_t)dw * dh * 4);
        m264_frame f; memset(&f, 0, sizeof f);
        for (y = 0; y < h; y++) for (x = 0; x < w; x++) Y[y * sy + x] = (uint8_t)(16 + (x * 7 + y * 13) % 220 + rand() % 4);
        for (i = 0; i < sc * ch; i++) { U[i] = (uint8_t)(rand() % 256); V[i] = (uint8_t)(rand() % 256); }
        f.width = w; f.height = h; f.plane[0] = Y; f.plane[1] = U; f.plane[2] = V;
        f.stride[0] = sy; f.stride[1] = f.stride[2] = sc;
        yuv_to_xrgb(&f, out, dw, dw, dh, csp);
        for (y = 0; y < dh; y++) for (x = 0; x < dw; x++) {
            int d = diff(out[y * dw + x], (uint32_t)ref_px(&f, dw, dh, x, y, csp));
            if (d > worst) worst = d;
            if (d > 4) bad++;
        }
        free(Y); free(U); free(V); free(out);
    }
    printf(bad ? "player yuv: MISMATCH %d (worst %d)\n" : "player yuv: OK (worst diff %d)\n", bad ? bad : worst, worst);
    return bad != 0;
}
