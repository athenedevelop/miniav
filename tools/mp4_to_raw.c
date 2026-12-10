#include "m264.h"
#include "maac.h"
#include "mmp4.h"
#include "netio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *data;
    size_t size;
    mmp4 file;
    const mmp4_track *video;
    const mmp4_track *audio;
} source_t;

static void source_close(source_t *s);

static int source_open(source_t *s, const char *path) {
    const char *err = 0;
    char ioerr[256];
    memset(s, 0, sizeof *s);
    s->data = nio_slurp(path, &s->size, ioerr, sizeof ioerr);
    if (!s->data) { fprintf(stderr, "%s\n", ioerr); return -1; }
    if (mmp4_open(&s->file, s->data, s->size, &err)) {
        fprintf(stderr, "%s: %s\n", path, err ? err : "invalid MP4");
        free(s->data); s->data = 0; return -1;
    }
    s->video = mmp4_find(&s->file, 1);
    s->audio = mmp4_find(&s->file, 2);
    if (!s->video) {
        fprintf(stderr, "%s: no H.264 video track\n", path);
        source_close(s); return -1;
    }
    if (s->video->width < 2 || s->video->height < 2 ||
        (s->video->width & 1) || (s->video->height & 1) ||
        s->video->nal_len < 1 || s->video->nal_len > 4) {
        fprintf(stderr, "%s: unsupported video dimensions or NAL framing\n", path);
        source_close(s); return -1;
    }
    if (s->video->n < 2 || !s->video->timescale ||
        s->video->s[1].dts <= s->video->s[0].dts) {
        fprintf(stderr, "%s: video needs at least two increasing timestamps\n", path);
        source_close(s); return -1;
    }
    return 0;
}

static void source_close(source_t *s) {
    mmp4_close(&s->file);
    free(s->data);
    s->data = 0;
}

static int get_fps(const mmp4_track *t, double *fps) {
    int64_t delta = t->s[1].dts - t->s[0].dts;
    size_t i;
    for (i = 2; i < t->n; i++)
        if (t->s[i].dts - t->s[i - 1].dts != delta) return -1;
    *fps = (double)t->timescale / (double)delta;
    return *fps > 0.0 ? 0 : -1;
}

static int avcc_headers(m264 *dec, const mmp4_track *t) {
    const uint8_t *e = t->extra;
    size_t k;
    int n, i;
    m264_frame ignored;
    if (!e || t->extra_size < 7 || e[0] != 1) {
        fprintf(stderr, "invalid H.264 avcC configuration\n"); return -1;
    }
    n = e[5] & 31; k = 6;
    if (!n) { fprintf(stderr, "avcC has no SPS\n"); return -1; }
    for (i = 0; i < n; i++) {
        size_t len;
        if (t->extra_size - k < 2) { fprintf(stderr, "truncated avcC SPS table\n"); return -1; }
        len = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
        if (!len || len > t->extra_size - k) { fprintf(stderr, "truncated avcC SPS\n"); return -1; }
        if (m264_decode_nal(dec, e + k, len, &ignored) < 0) {
            fprintf(stderr, "avcC SPS: %s\n", m264_error(dec)); return -1;
        }
        k += len;
    }
    if (k >= t->extra_size || !(n = e[k++])) { fprintf(stderr, "avcC has no PPS\n"); return -1; }
    for (i = 0; i < n; i++) {
        size_t len;
        if (t->extra_size - k < 2) { fprintf(stderr, "truncated avcC PPS table\n"); return -1; }
        len = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
        if (!len || len > t->extra_size - k) { fprintf(stderr, "truncated avcC PPS\n"); return -1; }
        if (m264_decode_nal(dec, e + k, len, &ignored) < 0) {
            fprintf(stderr, "avcC PPS: %s\n", m264_error(dec)); return -1;
        }
        k += len;
    }
    return 0;
}

static int display_size(source_t *s, int *width, int *height) {
    const mmp4_track *t = s->video;
    m264 *dec = m264_new();
    m264_frame frame;
    size_t si;
    int result = -1;
    if (!dec) { fprintf(stderr, "out of memory\n"); return -1; }
    if (avcc_headers(dec, t)) goto done;
    for (si = 0; si < t->n; si++) {
        const mmp4_sample *sample = &t->s[si];
        const uint8_t *p = s->data + sample->off, *end = p + sample->size;
        while (p < end) {
            size_t len = 0;
            int i, r;
            if ((size_t)(end - p) < (size_t)t->nal_len) {
                fprintf(stderr, "truncated video NAL length\n"); goto done;
            }
            for (i = 0; i < t->nal_len; i++) len = (len << 8) | p[i];
            p += t->nal_len;
            if (!len || len > (size_t)(end - p)) {
                fprintf(stderr, "invalid video NAL size\n"); goto done;
            }
            r = m264_decode_nal(dec, p, len, &frame);
            p += len;
            if (r < 0) { fprintf(stderr, "video decode: %s\n", m264_error(dec)); goto done; }
            if (r == M264_FRAME) {
                *width = frame.width; *height = frame.height;
                result = 0;
                goto done;
            }
        }
    }
    if (m264_flush(dec, &frame) == M264_FRAME) {
        *width = frame.width; *height = frame.height;
        result = 0;
        goto done;
    }
    fprintf(stderr, "no decodable video frames\n");
done:
    m264_free(dec);
    return result;
}

static int write_frame(FILE *out, const m264_frame *f) {
    int plane, y;
    for (plane = 0; plane < 3; plane++) {
        int width = plane ? f->width / 2 : f->width;
        int height = plane ? f->height / 2 : f->height;
        for (y = 0; y < height; y++)
            if (fwrite(f->plane[plane] + (size_t)y * f->stride[plane], 1, (size_t)width, out) != (size_t)width)
                return -1;
    }
    return 0;
}

static FILE *open_output(const char *path) {
    if (!strcmp(path, "-")) return stdout;
    return fopen(path, "wb");
}

static int close_output(FILE *out) {
    if (out == stdout) return fflush(out);
    return fclose(out);
}

static int decode_video(source_t *s, const char *output) {
    const mmp4_track *t = s->video;
    m264 *dec = m264_new();
    FILE *out = 0;
    m264_frame frame;
    size_t si;
    int frames = 0, result = 1;
    if (!dec) { fprintf(stderr, "out of memory\n"); return 1; }
    if (avcc_headers(dec, t)) goto done;
    out = open_output(output);
    if (!out) { perror(output); goto done; }
    for (si = 0; si < t->n; si++) {
        const mmp4_sample *sample = &t->s[si];
        const uint8_t *p = s->data + sample->off, *end = p + sample->size;
        while (p < end) {
            size_t len = 0;
            int i, r;
            if ((size_t)(end - p) < (size_t)t->nal_len) {
                fprintf(stderr, "truncated video NAL length\n"); goto done;
            }
            for (i = 0; i < t->nal_len; i++) len = (len << 8) | p[i];
            p += t->nal_len;
            if (!len || len > (size_t)(end - p)) {
                fprintf(stderr, "invalid video NAL size\n"); goto done;
            }
            r = m264_decode_nal(dec, p, len, &frame);
            p += len;
            if (r < 0) { fprintf(stderr, "video decode: %s\n", m264_error(dec)); goto done; }
            if (r == M264_FRAME) {
                do {
                    if (write_frame(out, &frame)) { perror("write video pipe"); goto done; }
                    frames++;
                } while (m264_next_frame(dec, &frame) == M264_FRAME);
            }
        }
    }
    while (m264_flush(dec, &frame) == M264_FRAME) {
        if (write_frame(out, &frame)) { perror("write video pipe"); goto done; }
        frames++;
    }
    if (!frames) { fprintf(stderr, "no decodable video frames\n"); goto done; }
    result = 0;
done:
    if (out && close_output(out) && !result) { perror("close video output"); result = 1; }
    m264_free(dec);
    return result;
}

static int decode_audio(source_t *s, const char *output) {
    const mmp4_track *t = s->audio;
    maac *dec;
    FILE *out = 0;
    int16_t pcm[MAAC_FRAME_SAMPLES * MAAC_MAX_CHANNELS];
    size_t i;
    int result = 1;
    if (!t) { fprintf(stderr, "no AAC audio track\n"); return 1; }
    dec = maac_new();
    if (!dec) { fprintf(stderr, "out of memory\n"); return 1; }
    if (maac_set_asc(dec, t->extra, t->extra_size)) {
        fprintf(stderr, "AAC configuration: %s\n", maac_error(dec)); goto done;
    }
    out = open_output(output);
    if (!out) { perror(output); goto done; }
    for (i = 0; i < t->n; i++) {
        const mmp4_sample *sample = &t->s[i];
        int n = maac_decode(dec, s->data + sample->off, sample->size, pcm);
        if (n <= 0) { fprintf(stderr, "AAC decode: %s\n", maac_error(dec)); goto done; }
        if (fwrite(pcm, sizeof(int16_t), (size_t)n * (size_t)maac_get_info(dec)->channels, out) !=
            (size_t)n * (size_t)maac_get_info(dec)->channels) {
            perror("write audio pipe"); goto done;
        }
    }
    result = 0;
done:
    if (out && close_output(out) && !result) { perror("close audio output"); result = 1; }
    maac_free(dec);
    return result;
}

int main(int argc, char **argv) {
    source_t s;
    double fps;
    int result, width, height;
    if (argc < 3 || (strcmp(argv[1], "probe") && strcmp(argv[1], "video") && strcmp(argv[1], "audio"))) {
        fprintf(stderr, "usage: %s probe input.mmp4 | %s {video|audio} input.mmp4 output\n", argv[0], argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "probe") ? argc != 3 : argc != 4) {
        fprintf(stderr, "usage: %s probe input.mmp4 | %s {video|audio} input.mmp4 output\n", argv[0], argv[0]);
        return 2;
    }
    if (source_open(&s, argv[2])) return 1;
    if (get_fps(s.video, &fps)) {
        fprintf(stderr, "%s: variable-frame-rate video is not supported by VLC raw-video input\n", argv[2]);
        source_close(&s); return 1;
    }
    if (!strcmp(argv[1], "probe")) {
        int rate = 0, channels = 0;
        if (display_size(&s, &width, &height)) {
            source_close(&s); return 1;
        }
        if (s.audio) {
            maac *dec = maac_new();
            if (!dec) { fprintf(stderr, "out of memory\n"); source_close(&s); return 1; }
            if (maac_set_asc(dec, s.audio->extra, s.audio->extra_size)) {
                fprintf(stderr, "warning: audio not supported (%s), video only\n", maac_error(dec));
            } else {
                rate = maac_get_info(dec)->sample_rate;
                channels = maac_get_info(dec)->channels;
            }
            maac_free(dec);
        }
        printf("%d %d %.9f %d %d\n", width, height, fps, rate, channels);
        result = 0;
    } else if (!strcmp(argv[1], "video")) result = decode_video(&s, argv[3]);
    else result = decode_audio(&s, argv[3]);
    source_close(&s);
    return result;
}
