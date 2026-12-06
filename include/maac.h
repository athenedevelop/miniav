#ifndef MAAC_H
#define MAAC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAAC_FRAME_SAMPLES 1024
#define MAAC_MAX_CHANNELS 8

typedef struct maac maac;

typedef struct {
    int sample_rate;
    int channels;
} maac_info;

enum {
    MAAC_OK = 0,
    MAAC_ERROR = -1,
    MAAC_UNSUPPORTED = -2
};

maac *maac_new(void);
void maac_free(maac *d);

int maac_set_config(maac *d, int sr_index, int channel_config);
int maac_set_asc(maac *d, const uint8_t *asc, size_t size);
int maac_decode(maac *d, const uint8_t *data, size_t size, int16_t *pcm);

const maac_info *maac_get_info(const maac *d);
const char *maac_error(const maac *d);

int maac_stream_push(maac *d, const uint8_t *data, size_t size);
int maac_stream_next(maac *d, int16_t *pcm);
void maac_stream_end(maac *d);
size_t maac_stream_buffered(const maac *d);

size_t maac_adts_next(const uint8_t *buf, size_t size, size_t *pos,
                      const uint8_t **raw, size_t *raw_size,
                      int *sr_index, int *channel_config);

#ifdef __cplusplus
}
#endif

#endif
