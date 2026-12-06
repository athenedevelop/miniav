#ifndef M264_H
#define M264_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct m264 m264;

typedef struct {
    int width, height;
    const uint8_t *plane[3];
    int stride[3];
} m264_frame;

enum {
    M264_NONE = 0,
    M264_FRAME = 1,
    M264_ERROR = -1,
    M264_UNSUPPORTED = -2
};

enum {
    M264_FLAG_SKIP_LOOP_FILTER = 1u << 0,
    M264_FLAG_IGNORE_CROP = 1u << 1
};

enum {
    M264_MATRIX_UNSPECIFIED = -1,
    M264_MATRIX_BT601 = 0,
    M264_MATRIX_BT709 = 1
};

m264 *m264_new(void);
int m264_set_flags(m264 *d, unsigned flags);
void m264_free(m264 *d);

int m264_decode_nal(m264 *d, const uint8_t *nal, size_t size, m264_frame *out);
int m264_next_frame(m264 *d, m264_frame *out);
int m264_flush(m264 *d, m264_frame *out);
const char *m264_error(const m264 *d);
int m264_get_color_info(const m264 *d, int *matrix, int *full_range);

int m264_set_avcc(m264 *d, const uint8_t *avcc, size_t size);
int m264_stream_push(m264 *d, const uint8_t *data, size_t size);
int m264_stream_next(m264 *d, m264_frame *out);
void m264_stream_end(m264 *d);
size_t m264_stream_buffered(const m264 *d);

size_t m264_annexb_next(const uint8_t *buf, size_t size, size_t *pos,
                        const uint8_t **nal);

#ifdef __cplusplus
}
#endif

#endif
