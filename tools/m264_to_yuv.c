#include "m264.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void put(const m264_frame *f, FILE *o) {
    int y, p;
    for (p = 0; p < 3; p++) {
        int w = p ? f->width / 2 : f->width, h = p ? f->height / 2 : f->height;
        for (y = 0; y < h; y++) fwrite(f->plane[p] + (size_t)y * f->stride[p], 1, (size_t)w, o);
    }
}
int main(int argc, char **argv) {
    FILE *f; uint8_t *buf; long n; size_t pos = 0, sz; const uint8_t *nal; m264 *d; m264_frame fr; int r, frames = 0, arg = 1;
    unsigned flags = 0;
    while (arg < argc && argv[arg][0] == '-') {
        if (!strcmp(argv[arg], "-skiploopfilter")) flags |= M264_FLAG_SKIP_LOOP_FILTER;
        else if (!strcmp(argv[arg], "-ignorecrop")) flags |= M264_FLAG_IGNORE_CROP;
        else { fprintf(stderr, "usage: %s [-skiploopfilter] [-ignorecrop] in.h264 > out.yuv\n", argv[0]); return 1; }
        arg++;
    }
    if (arg >= argc) { fprintf(stderr, "usage: %s [-skiploopfilter] [-ignorecrop] in.h264 > out.yuv\n", argv[0]); return 1; }
    f = fopen(argv[arg], "rb"); if (!f) { perror(argv[arg]); return 1; }
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    buf = (uint8_t *)malloc((size_t)n); if (fread(buf, 1, (size_t)n, f) != (size_t)n) return 1; fclose(f);
    d = m264_new();
    if (!d || m264_set_flags(d, flags) < 0) { fprintf(stderr, "decoder configuration failed\n"); free(buf); return 1; }
    while ((sz = m264_annexb_next(buf, (size_t)n, &pos, &nal)) != 0) {
        r = m264_decode_nal(d, nal, sz, &fr);
        if (r == M264_FRAME) {
            do { put(&fr, stdout); frames++; } while (m264_next_frame(d, &fr) == M264_FRAME);
        } else if (r < 0) fprintf(stderr, "nal error: %s\n", m264_error(d));
    }
    while (m264_flush(d, &fr) == M264_FRAME) { put(&fr, stdout); frames++; }
    fprintf(stderr, "%d frames\n", frames);
    m264_free(d); free(buf); return 0;
}
