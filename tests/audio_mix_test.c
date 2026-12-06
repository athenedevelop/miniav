#include "../tmp/source/audio_mix.h"
#include <stdio.h>

int main(void)
{
    int16_t mono[] = {-1234, 4321};
    int16_t stereo[] = {-30000, 30000, 1200, -2400};
    int16_t surround[] = {0, 0, 10000, 0, 10000, -10000};
    int16_t loud[] = {30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000};
    int16_t out[4];
    if (audio_mix_stereo(out, mono, 2, 1) ||
        out[0] != -1234 || out[1] != -1234 ||
        out[2] != 4321 || out[3] != 4321) {
        puts("mono mix failed");
        return 1;
    }
    if (audio_mix_stereo(out, stereo, 2, 2) ||
        out[0] != stereo[0] || out[1] != stereo[1] ||
        out[2] != stereo[2] || out[3] != stereo[3]) {
        puts("stereo passthrough failed");
        return 1;
    }
    if (audio_mix_stereo(out, surround, 1, 6) ||
        out[0] != 14142 || out[1] != 0) {
        puts("5.1 downmix failed");
        return 1;
    }
    if (audio_mix_stereo(out, loud, 1, 8) ||
        out[0] != 32767 || out[1] != 32767) {
        puts("downmix clipping failed");
        return 1;
    }
    if (!audio_mix_stereo(out, loud, 1, 7)) {
        puts("unknown channel layout accepted");
        return 1;
    }
    puts("AAC stereo downmix OK");
    return 0;
}
