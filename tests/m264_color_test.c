#include "m264.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    FILE *file;
    long length;
    uint8_t *data;
    size_t pos = 0, nal_size;
    const uint8_t *nal;
    m264 *decoder;
    m264_frame frame = {0};
    int matrix, full_range, result;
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
    decoder = m264_new();
    if (!decoder) {
        free(data);
        return 2;
    }
    while ((nal_size = m264_annexb_next(data, (size_t)length, &pos, &nal)) != 0) {
        result = m264_decode_nal(decoder, nal, nal_size, &frame);
        if (result < 0) {
            fprintf(stderr, "H.264 decode failed: %s\n", m264_error(decoder));
            m264_free(decoder);
            free(data);
            return 1;
        }
    }
    result = m264_get_color_info(decoder, &matrix, &full_range);
    m264_free(decoder);
    free(data);
    if (result < 0 || matrix != atoi(argv[2]) || full_range != atoi(argv[3])) {
        fprintf(stderr, "color metadata mismatch: matrix=%d full_range=%d\n",
                result < 0 ? -2 : matrix, result < 0 ? -2 : full_range);
        return 1;
    }
    return 0;
}
