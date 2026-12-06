#include "mmp4.h"
#include "netio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *open_output(const char *name) {
    return !strcmp(name, "-") ? stdout : fopen(name, "wb");
}

int main(int argc, char **argv) {
    mmp4 file;
    const mmp4_track *track;
    uint8_t *data;
    size_t size;
    char err[256];
    const char *parse_err = 0;
    int i;
    const char *command, *input, *output;
    if (argc < 3) {
        fprintf(stderr, "usage: mmp4_demux info INPUT\n"
                        "       mmp4_demux video INPUT OUTPUT\n"
                        "       mmp4_demux audio INPUT OUTPUT\n"); return 2;
    }
    command = argv[1]; input = argv[2]; output = argc > 3 ? argv[3] : "-";
    data = nio_slurp(input, &size, err, sizeof err);
    if (!data) { fprintf(stderr, "%s\n", err); return 1; }
    if (mmp4_open(&file, data, size, &parse_err)) {
        fprintf(stderr, "invalid MP4: %s\n", parse_err ? parse_err : "parse error");
        free(data); return 1;
    }
    if (!strcmp(command, "info")) {
        for (i = 0; i < file.ntrk; i++) {
            track = &file.trk[i];
            if (track->kind == 1)
                printf("track %d: H.264 %dx%d, %zu samples, timescale %u\n",
                       i, track->width, track->height, track->n, track->timescale);
            else if (track->kind == 2)
                printf("track %d: AAC %d Hz %d ch, %zu samples, timescale %u\n",
                       i, track->sample_rate, track->channels, track->n, track->timescale);
        }
    } else {
        int video = !strcmp(command, "video");
        track = mmp4_find(&file, video ? 1 : 2);
        if (!track) { fprintf(stderr, "no requested track\n"); mmp4_close(&file); free(data); return 1; }
        FILE *out = open_output(output);
        if (!out) { perror(output); mmp4_close(&file); free(data); return 1; }
        if (video && track->extra && track->extra_size >= 7) {
            const uint8_t *e = track->extra;
            size_t k = 6;
            int sps_count = e[5] & 31;
            int pps_count;
            for (int j = 0; j < sps_count && k + 2 <= track->extra_size; j++) {
                size_t len = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
                if (len > track->extra_size - k) break;
                fputc(0, out); fputc(0, out); fputc(0, out); fputc(1, out);
                fwrite(e + k, 1, len, out); k += len;
            }
            if (k < track->extra_size) {
                pps_count = e[k++];
                for (int j = 0; j < pps_count && k + 2 <= track->extra_size; j++) {
                    size_t len = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
                    if (len > track->extra_size - k) break;
                    fputc(0, out); fputc(0, out); fputc(0, out); fputc(1, out);
                    fwrite(e + k, 1, len, out); k += len;
                }
            }
        }
        for (i = 0; i < (int)track->n; i++) {
            mmp4_sample *sample = &track->s[i];
            if (sample->off > size || sample->size > size - sample->off) { fprintf(stderr, "truncated sample\n"); fclose(out); mmp4_close(&file); free(data); return 1; }
            if (video) {
                size_t pos = 0;
                while (pos < sample->size) {
                    if (sample->size - pos < (size_t)track->nal_len) { fprintf(stderr, "truncated NAL length\n"); fclose(out); mmp4_close(&file); free(data); return 1; }
                    size_t len = 0;
                    for (int j = 0; j < track->nal_len; j++) len = (len << 8) | data[sample->off + pos + j];
                    pos += track->nal_len;
                    if (!len || len > sample->size - pos) { fprintf(stderr, "invalid NAL length\n"); fclose(out); mmp4_close(&file); free(data); return 1; }
                    fputc(0, out); fputc(0, out); fputc(0, out); fputc(1, out);
                    if (fwrite(data + sample->off + pos, 1, len, out) != len) { perror("write"); fclose(out); mmp4_close(&file); free(data); return 1; }
                    pos += len;
                }
            } else {
                if (fwrite(data + sample->off, 1, sample->size, out) != sample->size) { perror("write"); fclose(out); mmp4_close(&file); free(data); return 1; }
            }
        }
        if (out != stdout) fclose(out); else fflush(out);
    }
    mmp4_close(&file); free(data); return 0;
}
