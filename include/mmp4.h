#ifndef MMP4_H
#define MMP4_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t off;
    uint32_t size;
    int64_t dts;
    int64_t cts;
    int sync;
} mmp4_sample;

typedef struct {
    int kind;
    uint32_t timescale;
    size_t n;
    mmp4_sample *s;
    int width, height;
    int nal_len;
    int channels, sample_rate;
    int color_matrix_coeffs, color_full_range;
    const uint8_t *extra;
    size_t extra_size;
} mmp4_track;

typedef struct {
    const uint8_t *data;
    size_t size;
    int ntrk;
    mmp4_track trk[8];
} mmp4;

int mmp4_open(mmp4 *m, const uint8_t *data, size_t size, const char **err);
void mmp4_close(mmp4 *m);
const mmp4_track *mmp4_find(const mmp4 *m, int kind);

#endif
