#include "../src/cabac.h"
#include <stdio.h>

int main(void) {
    static const uint8_t zeros[8] = {0};
    static const uint8_t lps_bits[2] = {0xfe, 0x80};
    static const uint8_t bypass_one_bits[2] = {0x80, 0x00};
    static const uint8_t terminate_bits[2] = {0xfe, 0x80};
    static const int8_t init_params[][2] = {{0, 64}, {0, 0}, {-3, 64}};
    m264_cabac c;
    int i;
    if (m264_cabac_init(&c, zeros, sizeof zeros, sizeof zeros * 8, 0)) return 1;
    for (i = 0; i < 24; i++) if (m264_cabac_bin(&c, 0) != 0) return 2;
    for (i = 0; i < 12; i++) if (m264_cabac_bypass(&c) != 0) return 3;
    if (m264_cabac_terminate(&c) != 0) return 4;
    if (m264_cabac_init_context(&c, 3, 0, 64, 26) || c.state[3] != 1) return 5;
    if (m264_cabac_init_context(&c, 3, 0, 0, 26) || c.state[3] != 124) return 6;
    if (m264_cabac_init_context(&c, 1023, -3, 64, 1) || c.state[1023] != 0) return 7;
    if (m264_cabac_init_contexts(&c, init_params, 3, 1) ||
        c.state[0] != 1 || c.state[1] != 124 || c.state[2] != 0) return 14;
    if (m264_cabac_init_contexts(&c, init_params, M264_CABAC_CONTEXTS + 1, 26) == 0) return 15;
    if (m264_cabac_init_contexts(&c, 0, 1, 26) == 0) return 16;
    if (m264_cabac_init_context(&c, M264_CABAC_CONTEXTS, 0, 0, 26) == 0) return 17;
    if (m264_cabac_init_h264_contexts(&c, 2, 0, 26) ||
        c.state[0] != 92 || c.state[60] != 44) return 18;
    if (m264_cabac_init_h264_contexts(&c, 0, 3, 26) == 0) return 19;
    if (m264_cabac_init(&c, lps_bits, sizeof lps_bits, 16, 0)) return 8;
    if ((c.val >> c.bits) != 509 || m264_cabac_bin(&c, 0) != 1 || (c.state[0] & 1) != 1) return 9;
    if (m264_cabac_init(&c, bypass_one_bits, sizeof bypass_one_bits, 16, 0)) return 10;
    if (m264_cabac_bypass(&c) != 1) return 11;
    if (m264_cabac_init(&c, terminate_bits, sizeof terminate_bits, 16, 0)) return 12;
    if (m264_cabac_terminate(&c) != 1) return 13;
    if (m264_cabac_init(&c, zeros, sizeof zeros, sizeof zeros * 8, 0)) return 20;
    c.state[42] = 77;
    if (m264_cabac_restart(&c, 8) || m264_cabac_pos(&c) != 17 || c.range != 510 ||
        (c.val >> c.bits) != 0 || c.state[42] != 77) return 21;
    if (m264_cabac_init(&c, zeros, sizeof zeros, sizeof zeros * 8, 0) ||
        m264_cabac_intra_mb_type(&c, 0, 0) != 0) return 22;
    puts("CABAC arithmetic core OK");
    return 0;
}
