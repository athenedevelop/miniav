#include "mmp4.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    FILE *file;
    long length;
    uint8_t *data;
    mmp4 mp4;
    const mmp4_track *track;
    const char *error = 0;
    if (argc != 4)
        return 2;
    file = fopen(argv[1], "rb");
    if (!file || fseek(file, 0, SEEK_END) || (length = ftell(file)) <= 0 ||
        fseek(file, 0, SEEK_SET)) {
        if (file) fclose(file);
        return 2;
    }
    data = (uint8_t *)malloc((size_t)length);
    if (!data || fread(data, 1, (size_t)length, file) != (size_t)length) {
        free(data);
        fclose(file);
        return 2;
    }
    fclose(file);
    if (mmp4_open(&mp4, data, (size_t)length, &error) < 0) {
        fprintf(stderr, "MP4 parse failed: %s\n", error ? error : "unknown");
        free(data);
        return 1;
    }
    track = mmp4_find(&mp4, 1);
    if (!track || track->color_matrix_coeffs != atoi(argv[2]) ||
        track->color_full_range != atoi(argv[3])) {
        fprintf(stderr, "MP4 color metadata mismatch: matrix=%d full_range=%d\n",
                track ? track->color_matrix_coeffs : -2,
                track ? track->color_full_range : -2);
        mmp4_close(&mp4);
        free(data);
        return 1;
    }
    mmp4_close(&mp4);
    free(data);
    return 0;
}
