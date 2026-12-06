#define main player_main
#include "../player/player.c"
#undef main
static int ref_px(int Y, int U, int V, int bt709, int *o) {
    int ru = bt709 ? 459 : 409, gu = bt709 ? 55 : 100, gv = bt709 ? 136 : 208, bv = bt709 ? 541 : 516, c = 298 * (Y - 16);
    *o = (clamp8((c + ru * (V - 128) + 128) >> 8) << 16) | (clamp8((c - gu * (U - 128) - gv * (V - 128) + 128) >> 8) << 8) | clamp8((c + bv * (U - 128) + 128) >> 8);
    return 0;
}
int main(void) {
    int w, h, bad = 0, bt, i; srand(7);
    for (bt = 0; bt < 2; bt++) for (w = 8; w <= 64; w += 8) for (h = 2; h <= 6; h += 2) {
        int sy = w + 3, sc = w / 2 + 3; size_t ny = (size_t)sy * h, nc = (size_t)sc * (h / 2);
        uint8_t *Y = malloc(ny), *U = malloc(nc), *V = malloc(nc); uint32_t *out = malloc((size_t)(w + 8) * h * 4);
        m264_frame f; memset(&f, 0, sizeof f);
        for (i = 0; i < (int)ny; i++) Y[i] = (uint8_t)rand();
        for (i = 0; i < (int)nc; i++) { U[i] = (uint8_t)rand(); V[i] = (uint8_t)rand(); }
        if (w == 8) { for (i = 0; i < (int)ny; i++) Y[i] = (uint8_t)(i & 1 ? 255 : 0); for (i = 0; i < (int)nc; i++) { U[i] = (i & 1) * 255; V[i] = ((i >> 1) & 1) * 255; } }
        f.width = w; f.height = h; f.plane[0] = Y; f.plane[1] = U; f.plane[2] = V; f.stride[0] = sy; f.stride[1] = f.stride[2] = sc;
        yuv_to_xrgb(&f, out, w, w, h, bt);
        for (i = 0; i < w * h; i++) { int x = i % w, y = i / w, r; ref_px(Y[y * sy + x], U[(y >> 1) * sc + (x >> 1)], V[(y >> 1) * sc + (x >> 1)], bt, &r); if ((uint32_t)r != out[i]) bad++; }
        yuv_to_xrgb(&f, out, w + 8, w + 8, h, bt);
        free(Y); free(U); free(V); free(out);
    }
    { int w = 64, h = 16, sc = 32, i; uint8_t Y[64 * 16], U[32 * 8], V[32 * 8]; uint32_t out[32 * 8]; m264_frame f; memset(&f, 0, sizeof f);
      for (i = 0; i < 64 * 16; i++) Y[i] = (uint8_t)rand();
      for (i = 0; i < 32 * 8; i++) { U[i] = (uint8_t)rand(); V[i] = (uint8_t)rand(); }
      f.width = w; f.height = h; f.plane[0] = Y; f.plane[1] = U; f.plane[2] = V; f.stride[0] = 64; f.stride[1] = f.stride[2] = sc;
      yuv_to_xrgb(&f, out, 32, 32, 8, 1);
      for (i = 0; i < 32 * 8; i++) { int x = i % 32, y = i / 32, sx = x * 2, sy2 = y * 2, r; ref_px(Y[sy2 * 64 + sx], U[(sy2 >> 1) * sc + (sx >> 1)], V[(sy2 >> 1) * sc + (sx >> 1)], 1, &r); if ((uint32_t)r != out[i]) bad++; } }
    printf(bad ? "MISMATCH %d\n" : "player yuv: bit-exact (mismatches %d)\n", bad); return bad != 0;
}
