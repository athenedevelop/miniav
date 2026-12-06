#ifndef VSYNC_H
#define VSYNC_H

#include <stddef.h>
#include <stdint.h>

#define VS_LATE_US      40000
#define VS_RECOVER_US  200000
#define VS_JUMP_US     700000

typedef struct {
    int lowq;
    int jump;
} vs_state;

static int vs_classify(const uint8_t *sample, size_t size, int nal_len,
                       int *nonref, int *idr)
{
    size_t pos = 0;
    int slices = 0, keep = 0;

    *idr = 0;
    while (pos < size) {
        size_t length = 0;
        int i, type;
        if (nal_len < 1 || size - pos < (size_t)nal_len)
            return -1;
        for (i = 0; i < nal_len; i++)
            length = (length << 8) | sample[pos++];
        if (!length || length > size - pos)
            return -1;
        type = sample[pos] & 31;
        if (type >= 1 && type <= 5) {
            slices++;
            if (type == 5)
                *idr = 1;
            if (type == 5 || ((sample[pos] >> 5) & 3))
                keep = 1;
        } else if (type != 6 && type != 9 && type != 12) {
            keep = 1;
        }
        pos += length;
    }
    *nonref = slices && !keep;
    return 0;
}

static int vs_decide(vs_state *state, int64_t lag_us, int nonref, int idr)
{
    if (lag_us > VS_LATE_US)
        state->lowq = 1;
    else if (lag_us < -VS_RECOVER_US)
        state->lowq = 0;
    if (idr)
        state->jump = 0;
    else if (lag_us > VS_JUMP_US)
        state->jump = 1;
    if (state->jump)
        return 1;
    return state->lowq && nonref;
}

#endif
