#include "maac.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    FILE *f; uint8_t *buf; long n; size_t pos = 0, rs; const uint8_t *raw; int sr, cc, frames = 0, r;
    maac *d; int16_t *pcm;
    if (argc < 2) { fprintf(stderr, "usage: %s in.aac > out.pcm\n", argv[0]); return 1; }
    f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    buf = (uint8_t *)malloc((size_t)n); if (fread(buf, 1, (size_t)n, f) != (size_t)n) return 1; fclose(f);
    d = maac_new(); pcm = (int16_t *)malloc(sizeof(int16_t) * MAAC_FRAME_SAMPLES * MAAC_MAX_CHANNELS);
    while (maac_adts_next(buf, (size_t)n, &pos, &raw, &rs, &sr, &cc)) {
        if (maac_set_config(d, sr, cc)) { fprintf(stderr, "config: %s\n", maac_error(d)); continue; }
        r = maac_decode(d, raw, rs, pcm);
        if (r > 0) { fwrite(pcm, sizeof(int16_t), (size_t)r * (size_t)maac_get_info(d)->channels, stdout); frames++; }
        else fprintf(stderr, "frame error: %s\n", maac_error(d));
    }
    fprintf(stderr, "%d frames, %d Hz, %d ch\n", frames, maac_get_info(d)->sample_rate, maac_get_info(d)->channels);
    maac_free(d); free(pcm); free(buf); return 0;
}
