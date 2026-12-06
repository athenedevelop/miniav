#ifndef AUDIO_MIX_H
#define AUDIO_MIX_H

#include <stddef.h>
#include <stdint.h>

static int16_t audio_mix_q15(int64_t value)
{
    int64_t sample = value >= 0 ? (value + 16384) / 32768 :
                     -((-value + 16384) / 32768);
    if (sample < -32768) sample = -32768;
    if (sample > 32767) sample = 32767;
    return (int16_t)sample;
}

static int audio_mix_stereo(int16_t *dst, const int16_t *src,
                            int frames, int channels)
{
    int i;
    if (!dst || !src || frames < 0 || channels < 1 || channels > 8)
        return -1;
    if (channels != 1 && channels != 2 && channels != 3 &&
        channels != 4 && channels != 5 && channels != 6 &&
        channels != 8)
        return -1;
    for (i = 0; i < frames; i++) {
        const int16_t *in = src + (size_t)i * channels;
        int64_t left, right;
        if (channels == 1) {
            dst[2 * i] = dst[2 * i + 1] = in[0];
            continue;
        }
        left = (int32_t)in[0] * 32768;
        right = (int32_t)in[1] * 32768;
        if (channels >= 3) {
            left += (int32_t)in[2] * 23170;
            right += (int32_t)in[2] * 23170;
        }
        if (channels == 4) {
            left += (int32_t)in[3] * 16384;
            right += (int32_t)in[3] * 16384;
        } else if (channels >= 5) {
            left += (int32_t)in[channels == 5 ? 3 : 4] * 23170;
            right += (int32_t)in[channels == 5 ? 4 : 5] * 23170;
            if (channels >= 6) {
                left += (int32_t)in[3] * 16384;
                right += (int32_t)in[3] * 16384;
            }
            if (channels == 8) {
                left += (int32_t)in[6] * 23170;
                right += (int32_t)in[7] * 23170;
            }
        }
        dst[2 * i] = audio_mix_q15(left);
        dst[2 * i + 1] = audio_mix_q15(right);
    }
    return 0;
}

#endif
