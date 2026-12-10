#include <gccore.h>
#include <fat.h>
#include <asndlib.h>
#include <wiiuse/wpad.h>
#include <ogc/lwp_watchdog.h>
#include <ogc/lwp.h>
#include <ogc/mutex.h>
#include <ogc/color.h>
#include <ogc/conf.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "m264.h"
#include "maac.h"
#include "mmp4.h"
#include "yuv.h"
#include "audio_mix.h"
#include "vsync.h"

#define AUDIO_FRAMES_PER_BUFFER 8
#define AUDIO_FRAME_CAPACITY (MAAC_FRAME_SAMPLES * AUDIO_FRAMES_PER_BUFFER)
#define AUDIO_SAMPLES (AUDIO_FRAME_CAPACITY * 2)
#define AUDIO_BYTES (AUDIO_SAMPLES * sizeof(int16_t))
#define VIDEO_QUEUE_CAPACITY 64
#define VIDEO_QUEUE_BUFFER_US 2000000
#define VIDEO_QUEUE_MAX_BYTES (8u * 1024u * 1024u)
#define VIDEO_LATE_FRAME_US 100000
#define DEBUG_OVERLAY_LINES 8
#define DEBUG_OVERLAY_COLUMNS 80

typedef struct {
    const uint8_t *file_data;
    size_t file_size;
    const mmp4_track *track;
    maac *decoder;
    unsigned sample_rate;
    size_t sample_index;
    int next_buffer;
    int pending_buffer;
    lwp_t thread;
    volatile int active;
    volatile int need_data;
    volatile int stop_thread;
    int thread_started;
    int pending;
    int ended;
    uint64_t eof_time;
} audio_state;

typedef struct {
    m264_frame frame;
    uint8_t *tex[3];
    unsigned tex_w[3], tex_h[3];
    uint8_t *storage;
    size_t bytes;
    size_t allocated;
    int64_t pts;
    int bt709;
    int full_range;
} video_frame_slot;

typedef struct {
    video_frame_slot slots[VIDEO_QUEUE_CAPACITY];
    size_t read_index;
    size_t write_index;
    size_t count;
    size_t bytes;
    mutex_t mutex;
    int mutex_ready;
    int done;
    int failed;
    volatile int stop;
    volatile int playing;
} video_queue;

typedef struct {
    const uint8_t *data;
    size_t size;
    const mmp4_track *track;
    const int64_t *pts;
    size_t pts_count;
    uint8_t *skipped;
    m264 *decoder;
} video_decode_job;

static GXRModeObj *video_mode;
static float output_aspect;
static int output_aspect_fallback;
static uint8_t *framebuffers[2];
static unsigned front_buffer;
static int gx_tev_mode = -1;
static void *gx_fifo;
static audio_state audio;
static video_queue video_frames;
static int asnd_initialized;
static int16_t audio_buffers[2][AUDIO_SAMPLES] __attribute__((aligned(32)));
static int16_t decoded_audio[MAAC_FRAME_SAMPLES * MAAC_MAX_CHANNELS];
static int quit_requested;
#ifdef WII_DEBUG
static mutex_t debug_mutex;
static int debug_mutex_ready;
static unsigned debug_target_fps_x10;
static uint64_t debug_fps_window_start;
static unsigned debug_fps_window_frames;
static unsigned debug_fps_x10;

typedef enum {
    DEBUG_DECODE_TICKS,
    DEBUG_DECODE_CALLS,
    DEBUG_DECODED_FRAMES,
    DEBUG_CONVERT_TICKS,
    DEBUG_CONVERT_FRAMES,
    DEBUG_GX_TICKS,
    DEBUG_GX_FRAMES,
    DEBUG_OVERLAY_TICKS,
    DEBUG_VSYNC_TICKS,
    DEBUG_DISPLAYED_FRAMES,
    DEBUG_DROPPED_FRAMES,
    DEBUG_AUDIO_TICKS,
    DEBUG_AUDIO_CALLS,
    DEBUG_QUEUE_WAIT_TICKS,
    DEBUG_QUEUE_WAITS,
    DEBUG_STARVE_TICKS,
    DEBUG_STARVE_POLLS,
    DEBUG_LATE_FRAMES
} debug_metric;

typedef struct {
    uint64_t decode_ticks;
    uint64_t decode_calls;
    uint64_t decoded_frames;
    uint64_t convert_ticks;
    uint64_t convert_frames;
    uint64_t gx_ticks;
    uint64_t gx_frames;
    uint64_t overlay_ticks;
    uint64_t vsync_ticks;
    uint64_t displayed_frames;
    uint64_t dropped_frames;
    uint64_t audio_ticks;
    uint64_t audio_calls;
    uint64_t queue_wait_ticks;
    uint64_t queue_waits;
    uint64_t starve_ticks;
    uint64_t starve_polls;
    uint64_t late_frames;
    uint64_t current_lag_us;
    uint64_t max_lag_us;
} debug_snapshot;

static debug_snapshot debug_totals;
#else
#define debug_add(metric, value) ((void)sizeof(value))
#define debug_overlay(slot) ((void)0)
#define debug_record_sync(start, target) ((void)0)
#endif

static void audio_pump(void);
static void *audio_worker(void *arg);
#ifdef WII_DEBUG

static void debug_add(debug_metric metric, uint64_t value)
{
    if (!debug_mutex_ready)
        return;
    if (LWP_MutexLock(debug_mutex) < 0)
        return;
    switch (metric) {
    case DEBUG_DECODE_TICKS: debug_totals.decode_ticks += value; break;
    case DEBUG_DECODE_CALLS: debug_totals.decode_calls += value; break;
    case DEBUG_DECODED_FRAMES: debug_totals.decoded_frames += value; break;
    case DEBUG_CONVERT_TICKS: debug_totals.convert_ticks += value; break;
    case DEBUG_CONVERT_FRAMES: debug_totals.convert_frames += value; break;
    case DEBUG_GX_TICKS: debug_totals.gx_ticks += value; break;
    case DEBUG_GX_FRAMES: debug_totals.gx_frames += value; break;
    case DEBUG_OVERLAY_TICKS: debug_totals.overlay_ticks += value; break;
    case DEBUG_VSYNC_TICKS: debug_totals.vsync_ticks += value; break;
    case DEBUG_DISPLAYED_FRAMES: debug_totals.displayed_frames += value; break;
    case DEBUG_DROPPED_FRAMES: debug_totals.dropped_frames += value; break;
    case DEBUG_AUDIO_TICKS: debug_totals.audio_ticks += value; break;
    case DEBUG_AUDIO_CALLS: debug_totals.audio_calls += value; break;
    case DEBUG_QUEUE_WAIT_TICKS: debug_totals.queue_wait_ticks += value; break;
    case DEBUG_QUEUE_WAITS: debug_totals.queue_waits += value; break;
    case DEBUG_STARVE_TICKS: debug_totals.starve_ticks += value; break;
    case DEBUG_STARVE_POLLS: debug_totals.starve_polls += value; break;
    case DEBUG_LATE_FRAMES: debug_totals.late_frames += value; break;
    }
    LWP_MutexUnlock(debug_mutex);
}

static unsigned debug_average_ms10(uint64_t ticks, uint64_t count)
{
    uint64_t value;
    if (!count)
        return 0;
    value = ticks_to_microsecs(ticks) * 10 / count / 1000;
    return value > 999999 ? 999999 : (unsigned)value;
}

static unsigned debug_limit(uint64_t value)
{
    return value > 999999 ? 999999 : (unsigned)value;
}

static void debug_draw_line(const video_frame_slot *slot, unsigned row, const char *line)
{
    unsigned frame_width = (unsigned)slot->frame.width;
    unsigned frame_height = (unsigned)slot->frame.height;
    const ConsoleFont *font = &consoleGetDefault()->font;
    unsigned columns = frame_width / 8;
    size_t length = strlen(line);
    unsigned x, y;
    if (columns > DEBUG_OVERLAY_COLUMNS)
        columns = DEBUG_OVERLAY_COLUMNS;
    if (row * 16 >= frame_height)
        return;
    for (y = 0; y < 16; y++) {
        unsigned pixel_y = row * 16 + y;
        if (pixel_y >= frame_height)
            break;
        for (x = 0; x < columns; x++) {
            unsigned char ch = x < length ? (unsigned char)line[x] : ' ';
            const uint8_t *glyph;
            if (ch < font->asciiOffset ||
                ch - font->asciiOffset >= font->numChars)
                ch = '?';
            glyph = font->gfx + (size_t)(ch - font->asciiOffset) * 16;
            {
                unsigned pixel_x;
                uint8_t bits = glyph[y];
                uint8_t *dst = slot->tex[0] + yuv_i8_offset(slot->tex_w[0], x * 8, pixel_y);
                for (pixel_x = 0; pixel_x < 8; pixel_x++)
                    dst[pixel_x] = bits & (0x80 >> pixel_x) ? 235 : 16;
                if (!(pixel_y & 1)) {
                    size_t c = yuv_i8_offset(slot->tex_w[1], x * 4, pixel_y >> 1);
                    memset(slot->tex[1] + c, 128, 4);
                    memset(slot->tex[2] + c, 128, 4);
                }
            }
        }
    }
}

static void debug_record_sync(uint64_t start, uint64_t target_us)
{
    uint64_t clock_us = audio.active ? (uint64_t)ASND_GetTimerVoice(0) * 1000 :
                        ticks_to_microsecs(gettime() - start);
    uint64_t lag_us = clock_us > target_us ? clock_us - target_us : 0;
    if (!debug_mutex_ready || LWP_MutexLock(debug_mutex) < 0)
        return;
    debug_totals.current_lag_us = lag_us;
    if (lag_us > debug_totals.max_lag_us)
        debug_totals.max_lag_us = lag_us;
    if (lag_us > 50000)
        debug_totals.late_frames++;
    LWP_MutexUnlock(debug_mutex);
}

static void debug_overlay(const video_frame_slot *slot)
{
    const m264_frame *frame = &slot->frame;
    debug_snapshot stats;
    uint64_t now = gettime(), elapsed_us;
    size_t queue_count = 0, queue_bytes = 0;
    unsigned decode_ms, convert_ms, gx_ms, overlay_ms, vsync_ms, audio_ms;
    unsigned bottleneck_ms, fps_x10;
    unsigned queue_wait_ms, starve_ms, current_lag_ms, max_lag_ms;
    unsigned decode_calls, decoded_frames, displayed_frames, dropped_frames;
    unsigned audio_calls, late_frames;
    const char *bottleneck;
    char line[80];
    int stats_ok = 0;
    debug_add(DEBUG_DISPLAYED_FRAMES, 1);
    debug_fps_window_frames++;
    if (!debug_fps_window_start)
        debug_fps_window_start = now;
    elapsed_us = ticks_to_microsecs(now - debug_fps_window_start);
    if (elapsed_us >= 1000000) {
        debug_fps_x10 = debug_limit((uint64_t)debug_fps_window_frames * 10000000 / elapsed_us);
        debug_fps_window_frames = 0;
        debug_fps_window_start = now;
    }
    if (LWP_MutexLock(debug_mutex) == 0) {
        stats = debug_totals;
        LWP_MutexUnlock(debug_mutex);
        stats_ok = 1;
    } else {
        memset(&stats, 0, sizeof stats);
    }
    if (video_frames.mutex_ready && LWP_MutexLock(video_frames.mutex) == 0) {
        queue_count = video_frames.count;
        queue_bytes = video_frames.bytes;
        LWP_MutexUnlock(video_frames.mutex);
    }
    decode_ms = debug_average_ms10(stats.decode_ticks, stats.decoded_frames);
    convert_ms = debug_average_ms10(stats.convert_ticks, stats.convert_frames);
    gx_ms = debug_average_ms10(stats.gx_ticks, stats.gx_frames);
    overlay_ms = debug_average_ms10(stats.overlay_ticks, stats.displayed_frames);
    vsync_ms = debug_average_ms10(stats.vsync_ticks, stats.displayed_frames);
    audio_ms = debug_average_ms10(stats.audio_ticks, stats.audio_calls);
    queue_wait_ms = debug_limit(ticks_to_microsecs(stats.queue_wait_ticks) / 1000);
    starve_ms = debug_limit(ticks_to_microsecs(stats.starve_ticks) / 1000);
    current_lag_ms = debug_limit(stats.current_lag_us / 1000);
    max_lag_ms = debug_limit(stats.max_lag_us / 1000);
    decode_calls = debug_limit(stats.decode_calls);
    decoded_frames = debug_limit(stats.decoded_frames);
    displayed_frames = debug_limit(stats.displayed_frames);
    dropped_frames = debug_limit(stats.dropped_frames);
    audio_calls = debug_limit(stats.audio_calls);
    late_frames = debug_limit(stats.late_frames);
    bottleneck_ms = decode_ms;
    bottleneck = "H264 decode";
    if (convert_ms > bottleneck_ms) {
        bottleneck_ms = convert_ms;
        bottleneck = "YUV -> GX tiles";
    }
    if (gx_ms > bottleneck_ms) {
        bottleneck_ms = gx_ms;
        bottleneck = "GX render/wait";
    }
    if (starve_ms > 500 && stats.starve_polls) {
        bottleneck = "video decode (queue starved)";
    }
    snprintf(line, sizeof line, "miniav debug: full decode; late display drop >100ms");
    debug_draw_line(slot, 0, line);
    fps_x10 = debug_fps_x10;
    snprintf(line, sizeof line, "FPS %u.%u/%u.%u | dec %u shown %u drop %u",
             fps_x10 / 10, fps_x10 % 10, debug_target_fps_x10 / 10,
             debug_target_fps_x10 % 10, decoded_frames, displayed_frames,
             dropped_frames);
    debug_draw_line(slot, 1, line);
    snprintf(line, sizeof line, "H264 %u.%u ms/frame | calls %u | late %u",
             decode_ms / 10, decode_ms % 10, decode_calls, late_frames);
    debug_draw_line(slot, 2, line);
    snprintf(line, sizeof line, "Tile %u.%u | GX %u.%u | overlay %u.%u | VSync %u.%u ms",
             convert_ms / 10, convert_ms % 10, gx_ms / 10, gx_ms % 10,
             overlay_ms / 10, overlay_ms % 10, vsync_ms / 10, vsync_ms % 10);
    debug_draw_line(slot, 3, line);
    snprintf(line, sizeof line, "Queue %u/%u %uKiB | blocked %ums | empty %ums",
             (unsigned)queue_count, VIDEO_QUEUE_CAPACITY,
             (unsigned)(queue_bytes / 1024), queue_wait_ms, starve_ms);
    debug_draw_line(slot, 4, line);
    snprintf(line, sizeof line, "AAC %u.%u ms/call (%u) | A/V +%ums max +%ums",
             audio_ms / 10, audio_ms % 10, audio_calls, current_lag_ms, max_lag_ms);
    debug_draw_line(slot, 5, line);
    snprintf(line, sizeof line, "Frame %ux%u | output %ux%u logical %ux%u",
             (unsigned)frame->width, (unsigned)frame->height,
             video_mode->fbWidth, video_mode->efbHeight,
             (unsigned)(video_mode->efbHeight * output_aspect),
             video_mode->efbHeight);
    debug_draw_line(slot, 6, line);
    snprintf(line, sizeof line, "%s: %s (%u.%u ms/frame)",
             stats_ok ? "Top measured bottleneck" : "STATS LOCK ERROR",
             bottleneck, bottleneck_ms / 10, bottleneck_ms % 10);
    debug_draw_line(slot, 7, line);
    {
        unsigned rows = DEBUG_OVERLAY_LINES * 16;
        unsigned y_rows = rows < slot->tex_h[0] ? rows : slot->tex_h[0];
        unsigned c_rows = rows / 2 < slot->tex_h[1] ? rows / 2 : slot->tex_h[1];
        DCFlushRange(slot->tex[0], (u32)((y_rows + 3) & ~3u) * slot->tex_w[0]);
        DCFlushRange(slot->tex[1], (u32)((c_rows + 3) & ~3u) * slot->tex_w[1]);
        DCFlushRange(slot->tex[2], (u32)((c_rows + 3) & ~3u) * slot->tex_w[2]);
    }
    debug_add(DEBUG_OVERLAY_TICKS, gettime() - now);
}
#endif

static void audio_callback(s32 voice)
{
    (void)voice;
    audio.need_data = 1;
}

static int audio_decode_buffer(int16_t *dst)
{
    size_t decoded_samples = 0;
    memset(dst, 0, AUDIO_BYTES);
    while (audio.sample_index < audio.track->n &&
           decoded_samples < AUDIO_FRAME_CAPACITY) {
        const mmp4_sample *sample = &audio.track->s[audio.sample_index++];
        const uint8_t *encoded;
        const maac_info *info;
        int samples, channels;
        if (sample->off > audio.file_size || sample->size > audio.file_size - sample->off)
            return -1;
        encoded = audio.file_data + (size_t)sample->off;
        {
            uint64_t decode_start = gettime();
            samples = maac_decode(audio.decoder, encoded, sample->size, decoded_audio);
            debug_add(DEBUG_AUDIO_TICKS, gettime() - decode_start);
            debug_add(DEBUG_AUDIO_CALLS, 1);
        }
        if (samples < 0)
            return samples;
        if ((size_t)samples > AUDIO_FRAME_CAPACITY - decoded_samples)
            return -1;
        info = maac_get_info(audio.decoder);
        channels = info->channels;
        if (audio_mix_stereo(dst + 2 * decoded_samples, decoded_audio,
                             samples, channels))
            return -1;
        decoded_samples += samples;
    }
    return (int)decoded_samples;
}

static int audio_start(const uint8_t *data, size_t size, const mmp4_track *track)
{
    const maac_info *info;
    int first, second;
    if (!track)
        return 0;
    audio.file_data = data;
    audio.file_size = size;
    audio.track = track;
    audio.decoder = maac_new();
    if (!audio.decoder || maac_set_asc(audio.decoder, track->extra, track->extra_size))
        return -1;
    info = maac_get_info(audio.decoder);
    if (!info->sample_rate || !info->channels || info->channels > MAAC_MAX_CHANNELS)
        return -1;
    audio.sample_rate = info->sample_rate;
    first = audio_decode_buffer(audio_buffers[0]);
    if (first <= 0)
        return -1;
    second = audio_decode_buffer(audio_buffers[1]);
    if (second < 0)
        return -1;
    ASND_Init();
    asnd_initialized = 1;
    ASND_Pause(0);
    audio.next_buffer = 0;
    if (ASND_SetVoice(0, VOICE_STEREO_16BIT, info->sample_rate, 0,
                      audio_buffers[0], AUDIO_BYTES, 255, 255, audio_callback) != SND_OK) {
        printf("ASND could not start the audio voice.\n");
        return -1;
    }
    audio.active = 1;
    if (second > 0) {
        if (ASND_AddVoice(0, audio_buffers[1], AUDIO_BYTES) == SND_OK)
            audio.next_buffer = 0;
        else {
            audio.pending_buffer = 1;
            audio.pending = 1;
            audio.need_data = 1;
        }
    } else {
        audio.ended = 1;
        audio.eof_time = gettime();
    }
    if (LWP_CreateThread(&audio.thread, audio_worker, NULL, NULL, 16384, 80) < 0) {
        printf("Audio worker could not start.\n");
        ASND_StopVoice(0);
        audio.active = 0;
        return -1;
    }
    audio.thread_started = 1;
    return 1;
}

static void audio_pump(void)
{
    int samples, buffer;
    if (!audio.active)
        return;
    if (audio.ended) {
        uint64_t buffer_us = (uint64_t)AUDIO_FRAME_CAPACITY * 1000000 / audio.sample_rate;
        if (ticks_to_microsecs(gettime() - audio.eof_time) > buffer_us + 50000) {
            ASND_StopVoice(0);
            audio.active = 0;
        }
        return;
    }
    if (!audio.need_data)
        return;
    audio.need_data = 0;
    if (audio.pending) {
        if (ASND_AddVoice(0, audio_buffers[audio.pending_buffer], AUDIO_BYTES) == SND_OK) {
            audio.next_buffer = audio.pending_buffer ^ 1;
            audio.pending = 0;
        } else {
            audio.need_data = 1;
        }
        return;
    }
    buffer = audio.next_buffer;
    samples = audio_decode_buffer(audio_buffers[buffer]);
    if (samples <= 0) {
        if (samples < 0)
            printf("AAC decode failed: %s\n", maac_error(audio.decoder));
        audio.ended = 1;
        audio.eof_time = gettime();
        return;
    }
    if (ASND_AddVoice(0, audio_buffers[buffer], AUDIO_BYTES) == SND_OK)
        audio.next_buffer ^= 1;
    else {
        audio.pending_buffer = buffer;
        audio.pending = 1;
        audio.need_data = 1;
    }
}

static void *audio_worker(void *arg)
{
    (void)arg;
    while (!audio.stop_thread) {
        audio_pump();
        usleep(1000);
    }
    return NULL;
}

static int parse_avcc(m264 *decoder, const mmp4_track *track)
{
    const uint8_t *extra = track->extra;
    size_t pos = 6;
    unsigned sps_count, pps_count, i;
    if (!extra || track->extra_size < 7 || extra[0] != 1)
        return -1;
    sps_count = extra[5] & 31;
    for (i = 0; i < sps_count; i++) {
        size_t length;
        int result;
        if (track->extra_size - pos < 2)
            return -1;
        length = ((size_t)extra[pos] << 8) | extra[pos + 1];
        pos += 2;
        if (!length || length > track->extra_size - pos)
            return -1;
        result = m264_decode_nal(decoder, extra + pos, length, &(m264_frame){0});
        if (result < 0)
            return -1;
        pos += length;
    }
    if (pos >= track->extra_size)
        return -1;
    pps_count = extra[pos++];
    for (i = 0; i < pps_count; i++) {
        size_t length;
        int result;
        if (track->extra_size - pos < 2)
            return -1;
        length = ((size_t)extra[pos] << 8) | extra[pos + 1];
        pos += 2;
        if (!length || length > track->extra_size - pos)
            return -1;
        result = m264_decode_nal(decoder, extra + pos, length, &(m264_frame){0});
        if (result < 0)
            return -1;
        pos += length;
    }
    return 0;
}

static int compare_i64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;
    return x < y ? -1 : x > y;
}

static void gx_yuv_stage(u8 stage, u8 coord, u8 map, u8 ksel, u8 d, u8 op, u8 clamp)
{
    GX_SetTevDirect(stage);
    GX_SetTevSwapMode(stage, GX_TEV_SWAP0, GX_TEV_SWAP0);
    GX_SetTevOrder(stage, coord, map, GX_COLORNULL);
    GX_SetTevKColorSel(stage, ksel);
    GX_SetTevColorIn(stage, GX_CC_ZERO, GX_CC_TEXC, GX_CC_KONST, d);
    GX_SetTevColorOp(stage, op, GX_TB_ZERO, GX_CS_SCALE_1, clamp, GX_TEVPREV);
    GX_SetTevAlphaIn(stage, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO);
    GX_SetTevAlphaOp(stage, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
}

static void gx_setup_yuv_tev(int bt709, int full_range)
{
    yuv_tev_params p;
    GXColorS10 offsets;
    u8 stage = 0;
    yuv_tev_setup(&p, bt709, full_range);
    offsets.r = p.off[0];
    offsets.g = p.off[1];
    offsets.b = p.off[2];
    offsets.a = 255;
    GX_SetTevColorS10(GX_TEVREG0, offsets);
    GX_SetTevKColor(GX_KCOLOR0, (GXColor){0, 0, p.kb, p.ky});
    GX_SetTevKColor(GX_KCOLOR1, (GXColor){p.kr, 0, 0, 0});
    GX_SetTevKColor(GX_KCOLOR2, (GXColor){0, p.kgv, 0, 0});
    GX_SetTevKColor(GX_KCOLOR3, (GXColor){0, p.kgu, 0, 0});
    gx_yuv_stage(stage++, GX_TEXCOORD0, GX_TEXMAP0, GX_TEV_KCSEL_1, GX_CC_C0, GX_TEV_ADD, GX_FALSE);
    if (p.ky)
        gx_yuv_stage(stage++, GX_TEXCOORD0, GX_TEXMAP0, GX_TEV_KCSEL_K0_A, GX_CC_CPREV, GX_TEV_ADD, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP2, GX_TEV_KCSEL_K1, GX_CC_CPREV, GX_TEV_ADD, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP2, GX_TEV_KCSEL_K1, GX_CC_CPREV, GX_TEV_ADD, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP2, GX_TEV_KCSEL_K2, GX_CC_CPREV, GX_TEV_SUB, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP1, GX_TEV_KCSEL_K3, GX_CC_CPREV, GX_TEV_SUB, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP1, GX_TEV_KCSEL_K0, GX_CC_CPREV, GX_TEV_ADD, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP1, GX_TEV_KCSEL_K0, GX_CC_CPREV, GX_TEV_ADD, GX_FALSE);
    gx_yuv_stage(stage++, GX_TEXCOORD1, GX_TEXMAP1, GX_TEV_KCSEL_K0, GX_CC_CPREV, GX_TEV_ADD, GX_TRUE);
    GX_SetNumTevStages(stage);
}

static void gx_load_i8(GXTexObj *obj, const video_frame_slot *slot, int plane, u8 map)
{
    GX_InitTexObj(obj, slot->tex[plane], (u16)slot->tex_w[plane], (u16)slot->tex_h[plane],
                  GX_TF_I8, GX_CLAMP, GX_CLAMP, GX_FALSE);
    GX_InitTexObjFilterMode(obj, GX_LINEAR, GX_LINEAR);
    GX_LoadTexObj(obj, map);
}

static int draw_frame(const video_frame_slot *slot)
{
    const m264_frame *frame = &slot->frame;
    unsigned width, height;
    unsigned screen_width = video_mode->fbWidth;
    unsigned screen_height = video_mode->efbHeight;
    float aspect, draw_x = 0, draw_y = 0;
    float draw_width, draw_height = screen_height;
    float logical_width;
    float u_max, v_max, cu0, cu1, cv1;
    GXTexObj tex_y, tex_u, tex_v;
    uint64_t gx_start, vsync_start;
    unsigned back_buffer = front_buffer ^ 1;
    int tev_mode;
    if (!slot || frame->width <= 0 || frame->height <= 0 ||
        !slot->tex[0] || !slot->tex[1] || !slot->tex[2])
        return -1;
    width = (unsigned)frame->width;
    height = (unsigned)frame->height;
    debug_overlay(slot);
    gx_start = gettime();
    tev_mode = (slot->bt709 ? 1 : 0) | (slot->full_range ? 2 : 0);
    if (tev_mode != gx_tev_mode) {
        gx_setup_yuv_tev(slot->bt709, slot->full_range);
        gx_tev_mode = tev_mode;
    }
    GX_InvalidateTexAll();
    gx_load_i8(&tex_y, slot, 0, GX_TEXMAP0);
    gx_load_i8(&tex_u, slot, 1, GX_TEXMAP1);
    gx_load_i8(&tex_v, slot, 2, GX_TEXMAP2);
    aspect = (float)width / height;
    logical_width = (float)screen_height * output_aspect;
    draw_width = logical_width;
    if (aspect > output_aspect) {
        draw_height = logical_width / aspect;
        draw_y = ((float)screen_height - draw_height) * 0.5f;
    } else {
        draw_width = (float)screen_height * aspect;
        draw_x = (logical_width - draw_width) * 0.5f;
    }
    u_max = (float)width / slot->tex_w[0];
    v_max = (float)height / slot->tex_h[0];
    cu0 = 0.25f / slot->tex_w[1];
    cu1 = (float)((width + 1) / 2) / slot->tex_w[1] + cu0;
    cv1 = (float)((height + 1) / 2) / slot->tex_h[1];
    GX_SetViewport(1.0f / 24.0f, 1.0f / 24.0f, screen_width, screen_height, 0, 1);
    GX_SetScissor(0, 0, screen_width, screen_height);
    GX_Begin(GX_QUADS, GX_VTXFMT0, 4);
    GX_Position3f32(draw_x, draw_y, 0);
    GX_Color4u8(255, 255, 255, 255);
    GX_TexCoord2f32(0, 0);
    GX_TexCoord2f32(cu0, 0);
    GX_Position3f32(draw_x + draw_width, draw_y, 0);
    GX_Color4u8(255, 255, 255, 255);
    GX_TexCoord2f32(u_max, 0);
    GX_TexCoord2f32(cu1, 0);
    GX_Position3f32(draw_x + draw_width, draw_y + draw_height, 0);
    GX_Color4u8(255, 255, 255, 255);
    GX_TexCoord2f32(u_max, v_max);
    GX_TexCoord2f32(cu1, cv1);
    GX_Position3f32(draw_x, draw_y + draw_height, 0);
    GX_Color4u8(255, 255, 255, 255);
    GX_TexCoord2f32(0, v_max);
    GX_TexCoord2f32(cu0, cv1);
    GX_End();
    GX_CopyDisp(framebuffers[back_buffer], GX_TRUE);
    GX_DrawDone();
    debug_add(DEBUG_GX_TICKS, gettime() - gx_start);
    debug_add(DEBUG_GX_FRAMES, 1);
    VIDEO_SetNextFramebuffer(framebuffers[back_buffer]);
    VIDEO_Flush();
    vsync_start = gettime();
    VIDEO_WaitVSync();
    debug_add(DEBUG_VSYNC_TICKS, gettime() - vsync_start);
    front_buffer ^= 1;
    return 0;
}

static int wait_for_frame(uint64_t start, uint64_t target_us)
{
    while ((audio.active ? (uint64_t)ASND_GetTimerVoice(0) * 1000 :
            ticks_to_microsecs(gettime() - start)) < target_us) {
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) {
            quit_requested = 1;
            return -1;
        }
        VIDEO_WaitVSync();
    }
    return 0;
}

static uint64_t frame_target_us(const mmp4_track *track, int64_t base, int64_t tick)
{
    if (track->timescale && tick > base) {
        uint64_t delta = (uint64_t)(tick - base);
        return (delta / track->timescale) * 1000000 +
               (delta % track->timescale) * 1000000 / track->timescale;
    }
    return 0;
}

static int frame_should_drop(const video_frame_slot *slot, const mmp4_track *track,
                             int64_t base, uint64_t start)
{
    uint64_t target = frame_target_us(track, base, slot->pts);
    uint64_t clock_us = audio.active ? (uint64_t)ASND_GetTimerVoice(0) * 1000 :
                        ticks_to_microsecs(gettime() - start);
    int has_newer_frame;
    if (clock_us <= target || clock_us - target <= VIDEO_LATE_FRAME_US)
        return 0;
    if (LWP_MutexLock(video_frames.mutex) < 0)
        return -1;
    has_newer_frame = video_frames.count != 0;
    LWP_MutexUnlock(video_frames.mutex);
    return has_newer_frame;
}

static int show_decoded_frame(const video_frame_slot *slot, const mmp4_track *track,
                              int64_t base, uint64_t start)
{
    uint64_t target = frame_target_us(track, base, slot->pts);
    if (wait_for_frame(start, target))
        return -1;
    if (draw_frame(slot))
        return -1;
    debug_record_sync(start, target);
    return 0;
}

static int video_queue_init(void)
{
    memset(&video_frames, 0, sizeof video_frames);
    if (LWP_MutexInit(&video_frames.mutex, false) < 0)
        return -1;
    video_frames.mutex_ready = 1;
    return 0;
}

static int video_queue_push(const m264_frame *frame, int64_t pts,
                            int matrix, int full_range)
{
    size_t width, height, chroma_width, chroma_height;
    size_t y_bytes, chroma_bytes, bytes;
    uint8_t *storage, *u, *v;
    uint64_t tile_start;
    video_frame_slot *slot;
    uint64_t queue_wait_ticks = 0;
    if (frame->width <= 0 || frame->height <= 0)
        return -1;
    width = (size_t)frame->width;
    height = (size_t)frame->height;
    chroma_width = (width + 1) / 2;
    chroma_height = (height + 1) / 2;
    if (width > 1024 || height > 1024)
        return -1;
    y_bytes = yuv_i8_size((unsigned)width, (unsigned)height);
    chroma_bytes = yuv_i8_size((unsigned)chroma_width, (unsigned)chroma_height);
    if (chroma_bytes > ((size_t)-1 - y_bytes) / 2)
        return -1;
    bytes = y_bytes + chroma_bytes * 2;
    if (bytes > VIDEO_QUEUE_MAX_BYTES ||
        frame->stride[0] < frame->width ||
        frame->stride[1] < (int)chroma_width ||
        frame->stride[2] < (int)chroma_width)
        return -1;
    for (;;) {
        if (LWP_MutexLock(video_frames.mutex) < 0)
            return -1;
        if (video_frames.stop) {
            LWP_MutexUnlock(video_frames.mutex);
            return -1;
        }
        if (video_frames.count < VIDEO_QUEUE_CAPACITY &&
            bytes <= VIDEO_QUEUE_MAX_BYTES - video_frames.bytes) {
            video_frames.bytes += bytes;
            LWP_MutexUnlock(video_frames.mutex);
            break;
        }
        LWP_MutexUnlock(video_frames.mutex);
        {
            uint64_t wait_start = gettime();
            usleep(1000);
            queue_wait_ticks += gettime() - wait_start;
        }
    }
    if (queue_wait_ticks) {
        debug_add(DEBUG_QUEUE_WAIT_TICKS, queue_wait_ticks);
        debug_add(DEBUG_QUEUE_WAITS, 1);
    }
    slot = &video_frames.slots[video_frames.write_index];
    storage = slot->storage;
    if (!storage || slot->allocated != bytes) {
        storage = (uint8_t *)memalign(32, bytes);
        if (!storage) {
            LWP_MutexLock(video_frames.mutex);
            video_frames.bytes -= bytes;
            LWP_MutexUnlock(video_frames.mutex);
            return -1;
        }
        free(slot->storage);
        slot->storage = storage;
        slot->allocated = bytes;
    }
    u = storage + y_bytes;
    v = u + chroma_bytes;
    tile_start = gettime();
    yuv_plane_to_i8(storage, frame->plane[0], frame->stride[0],
                    (unsigned)width, (unsigned)height);
    yuv_plane_to_i8(u, frame->plane[1], frame->stride[1],
                    (unsigned)chroma_width, (unsigned)chroma_height);
    yuv_plane_to_i8(v, frame->plane[2], frame->stride[2],
                    (unsigned)chroma_width, (unsigned)chroma_height);
    DCFlushRange(storage, (u32)bytes);
    debug_add(DEBUG_CONVERT_TICKS, gettime() - tile_start);
    debug_add(DEBUG_CONVERT_FRAMES, 1);
    if (LWP_MutexLock(video_frames.mutex) < 0) {
        free(storage);
        return -1;
    }
    if (video_frames.stop) {
        video_frames.bytes -= bytes;
        LWP_MutexUnlock(video_frames.mutex);
        free(storage);
        return -1;
    }
    slot->storage = storage;
    slot->bytes = bytes;
    slot->pts = pts;
    slot->bt709 = matrix == M264_MATRIX_BT709 ||
                  (matrix == M264_MATRIX_UNSPECIFIED && height >= 720);
    slot->full_range = full_range;
    slot->frame.width = frame->width;
    slot->frame.height = frame->height;
    slot->frame.plane[0] = storage;
    slot->frame.plane[1] = u;
    slot->frame.plane[2] = v;
    slot->tex[0] = storage;
    slot->tex[1] = u;
    slot->tex[2] = v;
    slot->tex_w[0] = yuv_i8_width((unsigned)width);
    slot->tex_h[0] = yuv_i8_height((unsigned)height);
    slot->tex_w[1] = slot->tex_w[2] = yuv_i8_width((unsigned)chroma_width);
    slot->tex_h[1] = slot->tex_h[2] = yuv_i8_height((unsigned)chroma_height);
    slot->frame.stride[0] = (int)slot->tex_w[0];
    slot->frame.stride[1] = (int)slot->tex_w[1];
    slot->frame.stride[2] = (int)slot->tex_w[2];
    video_frames.write_index = (video_frames.write_index + 1) % VIDEO_QUEUE_CAPACITY;
    video_frames.count++;
    LWP_MutexUnlock(video_frames.mutex);
    return 0;
}

static int video_queue_pop(video_frame_slot *slot)
{
    if (LWP_MutexLock(video_frames.mutex) < 0)
        return -1;
    if (!video_frames.count) {
        LWP_MutexUnlock(video_frames.mutex);
        return 0;
    }
    *slot = video_frames.slots[video_frames.read_index];
    video_frames.read_index = (video_frames.read_index + 1) % VIDEO_QUEUE_CAPACITY;
    video_frames.count--;
    LWP_MutexUnlock(video_frames.mutex);
    return 1;
}

static void video_queue_release(video_frame_slot *slot)
{
    if (LWP_MutexLock(video_frames.mutex) == 0) {
        video_frames.bytes -= slot->bytes;
        LWP_MutexUnlock(video_frames.mutex);
    }
    slot->frame = (m264_frame){0};
    slot->pts = 0;
    slot->bytes = 0;
    slot->bt709 = 0;
    slot->full_range = 0;
}

static void video_queue_finish(int failed)
{
    if (LWP_MutexLock(video_frames.mutex) == 0) {
        video_frames.failed = failed;
        video_frames.done = 1;
        LWP_MutexUnlock(video_frames.mutex);
    }
}

static int video_queue_ready(unsigned timescale)
{
    int ready = 0;
    if (LWP_MutexLock(video_frames.mutex) < 0)
        return -1;
    if (video_frames.count) {
        video_frame_slot *first = &video_frames.slots[video_frames.read_index];
        size_t last_index = (video_frames.write_index + VIDEO_QUEUE_CAPACITY - 1) %
                            VIDEO_QUEUE_CAPACITY;
        video_frame_slot *last = &video_frames.slots[last_index];
        uint64_t duration = 0;
        if (last->pts >= first->pts && timescale) {
            uint64_t ticks = (uint64_t)last->pts - (uint64_t)first->pts;
            duration = (ticks / timescale) * 1000000 +
                       (ticks % timescale) * 1000000 / timescale;
        }
        ready = video_frames.done ||
                video_frames.count == VIDEO_QUEUE_CAPACITY ||
                video_frames.bytes >= VIDEO_QUEUE_MAX_BYTES ||
                video_frames.bytes >= VIDEO_QUEUE_MAX_BYTES - last->bytes ||
                duration >= VIDEO_QUEUE_BUFFER_US;
    } else {
        ready = video_frames.done;
    }
    LWP_MutexUnlock(video_frames.mutex);
    return ready;
}

static int video_queue_status(size_t *count, int *done, int *failed)
{
    if (LWP_MutexLock(video_frames.mutex) < 0)
        return -1;
    *count = video_frames.count;
    *done = video_frames.done;
    *failed = video_frames.failed;
    LWP_MutexUnlock(video_frames.mutex);
    return 0;
}

static void video_queue_stop(void)
{
    if (LWP_MutexLock(video_frames.mutex) == 0) {
        video_frames.stop = 1;
        LWP_MutexUnlock(video_frames.mutex);
    }
}

static void video_queue_destroy(void)
{
    size_t i;
    for (i = 0; i < VIDEO_QUEUE_CAPACITY; i++)
        free(video_frames.slots[i].storage);
    if (video_frames.mutex_ready)
        LWP_MutexDestroy(video_frames.mutex);
    memset(&video_frames, 0, sizeof video_frames);
}

static int video_decode_frame(video_decode_job *job, const m264_frame *frame,
                              size_t *pts_index)
{
    int result, matrix, full_range;
    while (*pts_index < job->pts_count && job->skipped[*pts_index])
        (*pts_index)++;
    if (*pts_index >= job->pts_count)
        return -1;
    if (m264_get_color_info(job->decoder, &matrix, &full_range) < 0)
        return -1;
    if (job->track->color_matrix_coeffs >= 0) {
        if (job->track->color_matrix_coeffs == 1)
            matrix = M264_MATRIX_BT709;
        else if (job->track->color_matrix_coeffs == 5 ||
                 job->track->color_matrix_coeffs == 6)
            matrix = M264_MATRIX_BT601;
        else
            matrix = M264_MATRIX_UNSPECIFIED;
    }
    if (job->track->color_full_range >= 0)
        full_range = job->track->color_full_range;
    result = video_queue_push(frame, job->pts[(*pts_index)++], matrix, full_range);
    if (!result)
        debug_add(DEBUG_DECODED_FRAMES, 1);
    return result;
}

static int64_t video_worker_lag_us(void)
{
    size_t count = 0, bytes = 0, capacity = VIDEO_QUEUE_CAPACITY;
    if (!video_frames.playing)
        return 0;
    if (LWP_MutexLock(video_frames.mutex) == 0) {
        count = video_frames.count;
        bytes = video_frames.bytes;
        LWP_MutexUnlock(video_frames.mutex);
    }
    if (count && bytes >= count) {
        size_t by_bytes = VIDEO_QUEUE_MAX_BYTES / (bytes / count);
        if (by_bytes < capacity)
            capacity = by_bytes ? by_bytes : 1;
    }
    if (count >= capacity * 3 / 4)
        return -2000000;
    if (count >= capacity / 2)
        return -500000;
    if (count <= capacity / 4)
        return 500000;
    return 0;
}

static void video_skip_pts(video_decode_job *job, int64_t cts)
{
    size_t lo = 0, hi = job->pts_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (job->pts[mid] < cts)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < job->pts_count && job->pts[lo] == cts)
        job->skipped[lo] = 1;
}

static void *video_decode_worker(void *arg)
{
    video_decode_job *job = (video_decode_job *)arg;
    size_t i, pts_index = 0;
    int failed = 0;
    vs_state sync_state = {0, 0};
    m264_frame frame;
    for (i = 0; i < job->track->n; i++) {
        const mmp4_sample *sample = &job->track->s[i];
        size_t pos, end;
        uint64_t decode_ticks = 0, decode_calls = 0;
        int nonref = 0, idr = 0;
        int64_t lag_us = video_worker_lag_us();
        if (video_frames.stop)
            break;
        if (sample->off > job->size || sample->size > job->size - (size_t)sample->off) {
            failed = 1;
            break;
        }
        if (!vs_classify(job->data + (size_t)sample->off, sample->size,
                         job->track->nal_len, &nonref, &idr)) {
            if (vs_decide(&sync_state, lag_us, nonref, idr)) {
                video_skip_pts(job, sample->cts);
                debug_add(DEBUG_DROPPED_FRAMES, 1);
                continue;
            }
        }
        m264_set_flags(job->decoder,
                       sync_state.lowq ? M264_FLAG_SKIP_LOOP_FILTER : 0);
        pos = (size_t)sample->off;
        end = pos + sample->size;
        while (pos < end) {
            size_t length = 0;
            int j, decoded;
            if (end - pos < (size_t)job->track->nal_len) {
                failed = 1;
                break;
            }
            for (j = 0; j < job->track->nal_len; j++)
                length = (length << 8) | job->data[pos++];
            if (!length || length > end - pos) {
                failed = 1;
                break;
            }
            {
                uint64_t decode_start = gettime();
                decoded = m264_decode_nal(job->decoder, job->data + pos, length, &frame);
                decode_ticks += gettime() - decode_start;
                decode_calls++;
            }
            pos += length;
            if (decoded < 0) {
                failed = 1;
                break;
            }
            if (decoded == M264_FRAME) {
                if (video_decode_frame(job, &frame, &pts_index)) {
                    failed = !video_frames.stop;
                    break;
                }
                for (;;) {
                    int next_frame;
                    uint64_t decode_start = gettime();
                    next_frame = m264_next_frame(job->decoder, &frame);
                    decode_ticks += gettime() - decode_start;
                    decode_calls++;
                    if (next_frame != M264_FRAME)
                        break;
                    if (video_decode_frame(job, &frame, &pts_index)) {
                        failed = !video_frames.stop;
                        break;
                    }
                }
                if (failed || video_frames.stop)
                    break;
            }
        }
        debug_add(DEBUG_DECODE_TICKS, decode_ticks);
        debug_add(DEBUG_DECODE_CALLS, decode_calls);
        if (failed || video_frames.stop)
            break;
    }
    if (!failed && !video_frames.stop) {
        for (;;) {
            int flushed;
            uint64_t decode_start = gettime();
            flushed = m264_flush(job->decoder, &frame);
            debug_add(DEBUG_DECODE_TICKS, gettime() - decode_start);
            debug_add(DEBUG_DECODE_CALLS, 1);
            if (flushed != M264_FRAME)
                break;
            if (video_decode_frame(job, &frame, &pts_index)) {
                failed = !video_frames.stop;
                break;
            }
        }
    }
    video_queue_finish(failed);
    return NULL;
}

static int decode_video(const uint8_t *data, size_t size, const mmp4_track *track,
                        const mmp4_track *audio_track)
{
    m264 *decoder = m264_new();
    int64_t *pts = NULL;
    uint8_t *skipped = NULL;
    size_t i, pts_count = 0, displayed_count = 0;
    size_t queued_count = 0;
    uint64_t start = 0;
    lwp_t video_thread;
    video_decode_job job;
    video_frame_slot slot;
    int video_thread_started = 0, queue_initialized = 0;
    int video_done = 0, video_failed = 0;
    int result = -1;
    if (!decoder || !track->timescale || !track->nal_len || !track->n ||
        m264_set_flags(decoder, 0))
        goto done;
    if (track->n > 1 && track->s[track->n - 1].dts > track->s[0].dts) {
        uint64_t duration = (uint64_t)(track->s[track->n - 1].dts - track->s[0].dts);
#ifdef WII_DEBUG
        debug_target_fps_x10 = debug_limit(
            (uint64_t)track->timescale * (track->n - 1) * 10 / duration);
#else
        (void)duration;
#endif
    }
    if (parse_avcc(decoder, track))
        goto done;
    if (track->n > (size_t)-1 / sizeof *pts)
        goto done;
    pts = (int64_t *)malloc(track->n * sizeof *pts);
    if (!pts)
        goto done;
    skipped = (uint8_t *)calloc(track->n, 1);
    if (!skipped)
        goto done;
    for (i = 0; i < track->n; i++)
        pts[pts_count++] = track->s[i].cts;
    qsort(pts, pts_count, sizeof *pts, compare_i64);
    if (video_queue_init()) {
        printf("Video frame queue could not be initialized.\n");
        goto done;
    }
    queue_initialized = 1;
    job.data = data;
    job.size = size;
    job.track = track;
    job.pts = pts;
    job.pts_count = pts_count;
    job.skipped = skipped;
    job.decoder = decoder;
    if (LWP_CreateThread(&video_thread, video_decode_worker, &job, NULL, 32768, 70) < 0) {
        printf("Video decode worker could not start.\n");
        goto done;
    }
    video_thread_started = 1;
    while (1) {
        int ready = video_queue_ready(track->timescale);
        if (ready < 0) {
            printf("Video frame queue lock failed.\n");
            goto done;
        }
        if (ready)
            break;
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) {
            quit_requested = 1;
            goto done;
        }
        VIDEO_WaitVSync();
    }
    if (video_queue_status(&queued_count, &video_done, &video_failed)) {
        printf("Video frame queue status could not be read.\n");
        goto done;
    }
    if (video_done && !queued_count) {
        if (!video_failed)
            printf("Video decoder produced no frames.\n");
        goto done;
    }
    if (audio_start(data, size, audio_track) < 0) {
        if (audio.decoder)
            printf("AAC setup failed: %s\n", maac_error(audio.decoder));
        else
            printf("AAC setup failed.\n");
        maac_free(audio.decoder);
        audio.decoder = NULL;
    }
    start = gettime();
    video_frames.playing = 1;
    for (;;) {
        int popped = video_queue_pop(&slot);
        if (popped < 0) {
            printf("Video frame queue lock failed.\n");
            goto done;
        }
        if (popped) {
            int drop = frame_should_drop(&slot, track, pts[0], start);
            if (drop < 0) {
                video_queue_release(&slot);
                printf("Video frame queue lock failed.\n");
                goto done;
            }
            if (drop) {
                debug_add(DEBUG_DROPPED_FRAMES, 1);
                video_queue_release(&slot);
                continue;
            }
            int show_result = show_decoded_frame(&slot, track, pts[0], start);
            video_queue_release(&slot);
            if (show_result)
                goto done;
            displayed_count++;
            continue;
        }
        if (video_queue_status(&queued_count, &video_done, &video_failed)) {
            printf("Video frame queue status could not be read.\n");
            goto done;
        }
        if (video_done)
            break;
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) {
            quit_requested = 1;
            goto done;
        }
        {
            uint64_t wait_start = gettime();
            VIDEO_WaitVSync();
            debug_add(DEBUG_STARVE_TICKS, gettime() - wait_start);
            debug_add(DEBUG_STARVE_POLLS, 1);
        }
    }
    if (video_failed) {
        result = -1;
        goto done;
    }
    while (audio.active) {
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) {
            quit_requested = 1;
            break;
        }
        VIDEO_WaitVSync();
    }
    result = displayed_count ? 0 : -1;
done:
    if (video_thread_started) {
        video_queue_stop();
        if (LWP_JoinThread(video_thread, NULL) < 0) {
            printf("Video decode worker could not be joined.\n");
            result = -1;
        }
        if (video_queue_status(&queued_count, &video_done, &video_failed)) {
            printf("Video frame queue status could not be read.\n");
            result = -1;
        } else if (video_failed) {
            const char *error = m264_error(decoder);
            if (error && error[0])
                printf("Video decode worker failed: %s\n", error);
            else
                printf("Video decode or frame queue failed.\n");
            result = -1;
        }
    }
    if (queue_initialized)
        video_queue_destroy();
    if (audio.thread_started) {
        audio.stop_thread = 1;
        LWP_JoinThread(audio.thread, NULL);
        audio.thread_started = 0;
    }
    if (audio.active)
        ASND_StopVoice(0);
    if (audio.decoder) {
        maac_free(audio.decoder);
        audio.decoder = NULL;
    }
    free(skipped);
    free(pts);
    m264_free(decoder);
    return result;
}

static uint8_t *load_file(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    long length;
    uint8_t *data;
    if (!file)
        return NULL;
    if (fseek(file, 0, SEEK_END) || (length = ftell(file)) < 16 ||
        fseek(file, 0, SEEK_SET)) {
        fclose(file);
        return NULL;
    }
    data = (uint8_t *)malloc((size_t)length);
    if (!data || fread(data, 1, (size_t)length, file) != (size_t)length) {
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    *size = (size_t)length;
    return data;
}

static int video_init(void)
{
    Mtx model;
    Mtx44 projection;
    float y_scale;
    unsigned xfb_height;
    int configured_aspect;
    VIDEO_Init();
    video_mode = VIDEO_GetPreferredMode(NULL);
    consoleInit(NULL);
#ifdef WII_DEBUG
    if (LWP_MutexInit(&debug_mutex, false) < 0)
        return -1;
    debug_mutex_ready = 1;
#endif
    output_aspect = (float)video_mode->fbWidth / video_mode->efbHeight;
    if (CONF_Init() >= 0) {
        configured_aspect = CONF_GetAspectRatio();
        if (configured_aspect == CONF_ASPECT_4_3)
            output_aspect = 4.0f / 3.0f;
        else if (configured_aspect == CONF_ASPECT_16_9)
            output_aspect = 16.0f / 9.0f;
        else
            output_aspect_fallback = 1;
    } else {
        output_aspect_fallback = 1;
    }
    {
        s8 hoffset = 0;
        int x_origin;
        video_mode->viWidth = output_aspect > 1.5f ? 711 : 704;
        x_origin = (VI_MAX_WIDTH_NTSC - video_mode->viWidth) / 2;
        if (CONF_GetDisplayOffsetH(&hoffset) == 0)
            x_origin += hoffset;
        if (x_origin < 0)
            x_origin = 0;
        if (x_origin > VI_MAX_WIDTH_NTSC - video_mode->viWidth)
            x_origin = VI_MAX_WIDTH_NTSC - video_mode->viWidth;
        video_mode->viXOrigin = (u16)x_origin;
    }
    framebuffers[0] = (uint8_t *)VIDEO_GetCurrentFramebuffer();
    framebuffers[1] = (uint8_t *)MEM_K0_TO_K1(SYS_AllocateFramebuffer(video_mode));
    if (!framebuffers[0] || !framebuffers[1])
        return -1;
    VIDEO_ClearFrameBuffer(video_mode, framebuffers[0], COLOR_BLACK);
    VIDEO_ClearFrameBuffer(video_mode, framebuffers[1], COLOR_BLACK);
    console_init(framebuffers[0], 0, 0, video_mode->fbWidth,
                 video_mode->xfbHeight, video_mode->fbWidth * VI_DISPLAY_PIX_SZ);
    if (output_aspect_fallback)
        printf("Wii display aspect unavailable; using video mode.\n");
    VIDEO_Configure(video_mode);
    VIDEO_SetNextFramebuffer(framebuffers[0]);
    VIDEO_SetBlack(FALSE);
    VIDEO_Flush();
    VIDEO_WaitVSync();
    if (video_mode->viTVMode & VI_NON_INTERLACE)
        VIDEO_WaitVSync();
    gx_fifo = memalign(32, 256 * 1024);
    if (!gx_fifo)
        return -1;
    memset(gx_fifo, 0, 256 * 1024);
    GX_Init(gx_fifo, 256 * 1024);
    GX_SetCopyClear((GXColor){0, 0, 0, 255}, GX_MAX_Z24);
    GX_SetViewport(1.0f / 24.0f, 1.0f / 24.0f, video_mode->fbWidth, video_mode->efbHeight, 0, 1);
    y_scale = GX_GetYScaleFactor(video_mode->efbHeight, video_mode->xfbHeight);
    xfb_height = GX_SetDispCopyYScale(y_scale);
    GX_SetScissor(0, 0, video_mode->fbWidth, video_mode->efbHeight);
    GX_SetDispCopySrc(0, 0, video_mode->fbWidth, video_mode->efbHeight);
    GX_SetDispCopyDst(video_mode->fbWidth, xfb_height);
    {
        static u8 sharp[7] = {0, 0, 21, 22, 21, 0, 0};
        GX_SetCopyFilter(video_mode->aa, video_mode->sample_pattern, GX_TRUE, sharp);
    }
    GX_SetFieldMode(video_mode->field_rendering,
                    video_mode->viHeight == 2 * video_mode->xfbHeight ? GX_ENABLE : GX_DISABLE);
    GX_SetDispCopyGamma(GX_GM_1_0);
    GX_SetPixelFmt(video_mode->aa ? GX_PF_RGB565_Z16 : GX_PF_RGB8_Z24, GX_ZC_LINEAR);
    GX_SetCullMode(GX_CULL_NONE);
    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_TRUE);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_TRUE);
    GX_SetBlendMode(GX_BM_NONE, GX_BL_SRCALPHA, GX_BL_INVSRCALPHA, GX_LO_CLEAR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_CLR0, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_TEX0, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_TEX1, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XYZ, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_CLR0, GX_CLR_RGBA, GX_RGBA8, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_TEX0, GX_TEX_ST, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_TEX1, GX_TEX_ST, GX_F32, 0);
    GX_SetNumChans(1);
    GX_SetNumTexGens(2);
    GX_SetTexCoordGen(GX_TEXCOORD0, GX_TG_MTX2x4, GX_TG_TEX0, GX_IDENTITY);
    GX_SetTexCoordGen(GX_TEXCOORD1, GX_TG_MTX2x4, GX_TG_TEX1, GX_IDENTITY);
    gx_setup_yuv_tev(0, 0);
    gx_tev_mode = 0;
    guMtxIdentity(model);
    guOrtho(projection, 0, video_mode->efbHeight, 0,
            video_mode->efbHeight * output_aspect, 0, 1);
    GX_LoadProjectionMtx(projection, GX_ORTHOGRAPHIC);
    GX_LoadPosMtxImm(model, GX_PNMTX0);
    GX_CopyDisp(framebuffers[1], GX_TRUE);
    GX_DrawDone();
    return 0;
}

int main(void)
{
    uint8_t *data;
    size_t size;
    mmp4 file;
    const mmp4_track *video, *audio_track;
    const char *error = NULL;
    int result;
    if (video_init())
        return 1;
    WPAD_Init();
    printf("miniav Wii player\nLoading sd:/video.mp4\n");
    if (!fatInitDefault()) {
        printf("SD card initialization failed.\n");
        return 1;
    }
    data = load_file("sd:/video.mp4", &size);
    if (!data) {
        printf("Could not read sd:/video.mp4\n");
        return 1;
    }
    if (mmp4_open(&file, data, size, &error)) {
        printf("MP4 error: %s\n", error ? error : "invalid file");
        free(data);
        return 1;
    }
    video = mmp4_find(&file, 1);
    audio_track = mmp4_find(&file, 2);
    if (!video) {
        printf("No H.264 video track found.\n");
        result = -1;
    } else {
        result = decode_video(data, size, video, audio_track);
    }
    if (result)
        printf("Playback failed or stopped.\n");
    else
        printf("Playback finished. Press HOME to exit.\n");
    while (!quit_requested) {
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME)
            quit_requested = 1;
        VIDEO_WaitVSync();
    }
    if (audio.active)
        ASND_StopVoice(0);
    if (asnd_initialized)
        ASND_End();
    mmp4_close(&file);
    free(data);
    free(gx_fifo);
#ifdef WII_DEBUG
    if (debug_mutex_ready)
        LWP_MutexDestroy(debug_mutex);
#endif
    return 0;
}
