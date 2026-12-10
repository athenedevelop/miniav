#define _POSIX_C_SOURCE 200809L
#include "m264.h"
#include "maac.h"
#include "mmp4.h"
#include "netio.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

typedef long long i64;
static volatile sig_atomic_t g_quit;
static void on_sig(int s) { (void)s; g_quit = 1; }

static i64 now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (i64)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}
static void sleep_us(i64 us) {
    struct timespec t; if (us <= 0) return;
    t.tv_sec = (time_t)(us / 1000000); t.tv_nsec = (long)(us % 1000000) * 1000; nanosleep(&t, 0);
}

static int clamp8(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

typedef struct { int ys, yo, ru, gu, gv, bv; } yuvk_t;
static void yuvk_init(yuvk_t *k, int csp) {
    int bt709 = csp & 1, full = (csp >> 1) & 1;
    k->ys = full ? 256 : 298; k->yo = full ? 0 : 16;
    k->ru = bt709 ? (full ? 403 : 459) : (full ? 359 : 409);
    k->gu = bt709 ? (full ? 48 : 55) : (full ? 88 : 100);
    k->gv = bt709 ? (full ? 120 : 136) : (full ? 183 : 208);
    k->bv = bt709 ? (full ? 475 : 541) : (full ? 454 : 516);
}

#if defined(__SSE2__)
#define KPAIR(a, b) _mm_set1_epi32((int)(((unsigned)(b) << 16) | ((unsigned)(a) & 0xffffu)))

static inline void yuv8(__m128i y, __m128i u, __m128i v, uint32_t *dst, const yuvk_t *k) {
    const int ys = k->ys, ru = k->ru, gu = k->gu, gv = k->gv, bv = k->bv;
    __m128i z = _mm_setzero_si128(), rnd = _mm_set1_epi32(128);
    __m128i y16 = _mm_sub_epi16(_mm_unpacklo_epi8(y, z), _mm_set1_epi16((short)k->yo));
    __m128i u16 = _mm_sub_epi16(_mm_unpacklo_epi8(u, z), _mm_set1_epi16(128));
    __m128i v16 = _mm_sub_epi16(_mm_unpacklo_epi8(v, z), _mm_set1_epi16(128));
    __m128i kr = KPAIR(ys, ru), kg = KPAIR(ys, -gv), ku = KPAIR(-gu, 0), kb = KPAIR(ys, bv);
    __m128i yv0 = _mm_unpacklo_epi16(y16, v16), yv1 = _mm_unpackhi_epi16(y16, v16);
    __m128i yu0 = _mm_unpacklo_epi16(y16, u16), yu1 = _mm_unpackhi_epi16(y16, u16);
    __m128i uz0 = _mm_unpacklo_epi16(u16, z), uz1 = _mm_unpackhi_epi16(u16, z);
    __m128i r, g, b, bg, ra;
#define CH(x0, x1) _mm_packus_epi16(_mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(x0, rnd), 8), \
                                                  _mm_srai_epi32(_mm_add_epi32(x1, rnd), 8)), z)
    r = CH(_mm_madd_epi16(yv0, kr), _mm_madd_epi16(yv1, kr));
    g = CH(_mm_add_epi32(_mm_madd_epi16(yv0, kg), _mm_madd_epi16(uz0, ku)),
           _mm_add_epi32(_mm_madd_epi16(yv1, kg), _mm_madd_epi16(uz1, ku)));
    b = CH(_mm_madd_epi16(yu0, kb), _mm_madd_epi16(yu1, kb));
#undef CH
    bg = _mm_unpacklo_epi8(b, g); ra = _mm_unpacklo_epi8(r, z);
    _mm_storeu_si128((__m128i *)dst, _mm_unpacklo_epi16(bg, ra));
    _mm_storeu_si128((__m128i *)(dst + 4), _mm_unpackhi_epi16(bg, ra));
}
#endif

static i64 map_pos(int i, int n_src, int n_dst) {
    return (((i64)(2 * i + 1) * n_src << 16) / (2 * (i64)n_dst)) - 32768;
}
static void tap2(i64 pos, int n, int *i0, int *i1, int *frac) {
    if (pos <= 0) { *i0 = *i1 = 0; *frac = 0; return; }
    *i0 = (int)(pos >> 16); *frac = (int)((pos >> 8) & 255);
    if (*i0 >= n - 1) { *i0 = *i1 = n - 1; *frac = 0; }
    else *i1 = *i0 + 1;
}

static void yuv_to_xrgb(const m264_frame *f, uint32_t *dst, int dstride, int dw, int dh, int csp) {
    const int w = f->width, h = f->height, cw = (w + 1) >> 1, ch = (h + 1) >> 1;
    int x, y, *tab;
    int *lx0, *lx1, *lf, *cx0, *cx1, *cf;
    uint16_t *yr, *ur, *vr;
    yuvk_t k;
    if (dw <= 0 || dh <= 0 || w <= 0 || h <= 0) return;
    yuvk_init(&k, csp);
    tab = (int *)malloc((size_t)dw * 6 * sizeof(int));
    yr = (uint16_t *)malloc(((size_t)w + 2 * (size_t)cw + 16) * sizeof *yr);
    if (!tab || !yr) { free(tab); free(yr); return; }
    ur = yr + w; vr = ur + cw;
    lx0 = tab; lx1 = lx0 + dw; lf = lx1 + dw; cx0 = lf + dw; cx1 = cx0 + dw; cf = cx1 + dw;
    for (x = 0; x < dw; x++) {
        i64 p = map_pos(x, w, dw);
        tap2(p, w, &lx0[x], &lx1[x], &lf[x]);
        tap2(p / 2, cw, &cx0[x], &cx1[x], &cf[x]);
    }
    for (y = 0; y < dh; y++) {
        i64 p = map_pos(y, h, dh);
        int y0, y1, fy, c0, c1, fc, i;
        const uint8_t *a, *b;
        uint32_t *o = dst + (size_t)y * dstride;
        tap2(p, h, &y0, &y1, &fy);
        tap2((p - 32768) / 2, ch, &c0, &c1, &fc);
        a = f->plane[0] + (size_t)y0 * f->stride[0]; b = f->plane[0] + (size_t)y1 * f->stride[0];
        for (i = 0; i < w; i++) yr[i] = (uint16_t)(a[i] * (256 - fy) + b[i] * fy);
        a = f->plane[1] + (size_t)c0 * f->stride[1]; b = f->plane[1] + (size_t)c1 * f->stride[1];
        for (i = 0; i < cw; i++) ur[i] = (uint16_t)(a[i] * (256 - fc) + b[i] * fc);
        a = f->plane[2] + (size_t)c0 * f->stride[2]; b = f->plane[2] + (size_t)c1 * f->stride[2];
        for (i = 0; i < cw; i++) vr[i] = (uint16_t)(a[i] * (256 - fc) + b[i] * fc);
        x = 0;
#if defined(__SSE2__)
        for (; x + 8 <= dw; x += 8) {
            uint8_t yy[8], uu[8], vv[8];
            int j;
            for (j = 0; j < 8; j++) {
                int q = x + j, fl = lf[q], fq = cf[q];
                yy[j] = (uint8_t)((yr[lx0[q]] * (256 - fl) + yr[lx1[q]] * fl + 32768) >> 16);
                uu[j] = (uint8_t)((ur[cx0[q]] * (256 - fq) + ur[cx1[q]] * fq + 32768) >> 16);
                vv[j] = (uint8_t)((vr[cx0[q]] * (256 - fq) + vr[cx1[q]] * fq + 32768) >> 16);
            }
            yuv8(_mm_loadl_epi64((const __m128i *)yy), _mm_loadl_epi64((const __m128i *)uu),
                 _mm_loadl_epi64((const __m128i *)vv), o + x, &k);
        }
#endif
        for (; x < dw; x++) {
            int fl = lf[x], fq = cf[x];
            int yy = (yr[lx0[x]] * (256 - fl) + yr[lx1[x]] * fl + 32768) >> 16;
            int u = ((ur[cx0[x]] * (256 - fq) + ur[cx1[x]] * fq + 32768) >> 16) - 128;
            int v = ((vr[cx0[x]] * (256 - fq) + vr[cx1[x]] * fq + 32768) >> 16) - 128;
            int c = k.ys * (yy - k.yo);
            o[x] = ((uint32_t)clamp8((c + k.ru * v + 128) >> 8) << 16) |
                   ((uint32_t)clamp8((c - k.gu * u - k.gv * v + 128) >> 8) << 8) |
                   (uint32_t)clamp8((c + k.bv * u + 128) >> 8);
        }
    }
    free(tab); free(yr);
}

static void fit(int sw, int sh, int bw, int bh, int *ow, int *oh) {
    if ((i64)bw * sh <= (i64)bh * sw) { *ow = bw; *oh = (int)((i64)bw * sh / sw); }
    else { *oh = bh; *ow = (int)((i64)bh * sw / sh); }
    if (*ow < 2) *ow = 2;
    if (*oh < 2) *oh = 2;
}

typedef struct vo {
    int  (*open)(struct vo *, int w, int h);
    void (*show)(struct vo *, const m264_frame *f, int csp);
    int  (*events)(struct vo *);
    void (*close)(struct vo *);
    void *p;
} vo_t;

static int  none_open(vo_t *v, int w, int h) { (void)v; (void)w; (void)h; return 0; }
static void none_show(vo_t *v, const m264_frame *f, int b) { (void)v; (void)f; (void)b; }
static int  none_events(vo_t *v) { (void)v; return 0; }
static void none_close(vo_t *v) { (void)v; }

typedef struct {
    void *lib, *dpy, *gc, *img, *vis; unsigned long win; int depth, W, H, vw, vh, have_frame, dirty;
    uint32_t *buf; unsigned long wm_delete;
    void *(*XOpenDisplay)(const char *); int (*XDefaultScreen)(void *); unsigned long (*XRootWindow)(void *, int);
    void *(*XDefaultVisual)(void *, int); int (*XDefaultDepth)(void *, int); unsigned long (*XBlackPixel)(void *, int);
    unsigned long (*XCreateSimpleWindow)(void *, unsigned long, int, int, unsigned, unsigned, unsigned, unsigned long, unsigned long);
    int (*XSelectInput)(void *, unsigned long, long); int (*XMapWindow)(void *, unsigned long);
    int (*XStoreName)(void *, unsigned long, const char *); void *(*XCreateGC)(void *, unsigned long, unsigned long, void *);
    void *(*XCreateImage)(void *, void *, unsigned, int, int, char *, unsigned, unsigned, int, int);
    int (*XPutImage)(void *, unsigned long, void *, void *, int, int, int, int, unsigned, unsigned);
    int (*XPending)(void *); int (*XNextEvent)(void *, void *); int (*XFlush)(void *); int (*XCloseDisplay)(void *);
    unsigned long (*XInternAtom)(void *, const char *, int); int (*XSetWMProtocols)(void *, unsigned long, unsigned long *, int);
    unsigned long (*XLookupKeysym)(void *, int); int (*XDestroyImage)(void *);

    void *xext; int shm, shm_busy, shmid; void *shmaddr; void *shminfo;
    int (*XShmQueryExtension)(void *); void *(*XShmCreateImage)(void *, void *, unsigned, int, char *, void *, unsigned, unsigned);
    int (*XShmAttach)(void *, void *); int (*XShmDetach)(void *, void *);
    int (*XShmPutImage)(void *, unsigned long, void *, void *, int, int, int, int, unsigned, unsigned, int); int (*XSync)(void *, int);
} x11_t;
typedef struct { unsigned long shmseg; int shmid; char *shmaddr; int readOnly; } xshminfo_t;
typedef struct { int width, height, xoffset, format; char *data; } ximage_head_t;

typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long window, root, subwindow, time;
                 int x, y, x_root, y_root; unsigned int state, keycode; int same_screen; } xkey_t;
typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long event, window; int x, y, width, height; } xconf_t;
typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long window, message_type; int format; long data[5]; } xclient_t;

#define LOADX(n) do { x->n = (__typeof__(x->n))dlsym(x->lib, #n); if (!x->n) { fprintf(stderr, "libX11: missing %s\n", #n); return -1; } } while (0)

static void x11_free_img(x11_t *x) {
    if (!x->img) return;
    if (x->shm) {
        if (x->shm_busy) { x->XSync(x->dpy, 0); x->shm_busy = 0; }
        x->XShmDetach(x->dpy, x->shminfo); ((ximage_head_t *)x->img)->data = 0;
        if (x->XDestroyImage) x->XDestroyImage(x->img);
        shmdt(x->shmaddr); free(x->shminfo); x->shminfo = 0; x->shmaddr = 0; x->buf = 0;
    } else {
        if (x->XDestroyImage) x->XDestroyImage(x->img); else free(x->buf);
        x->buf = 0;
    }
    x->img = 0;
}

static int x11_make_img(x11_t *x, int W, int H) {
    size_t bytes = (size_t)W * H * 4;
    if (x->shm) {
        xshminfo_t *si = (xshminfo_t *)calloc(1, sizeof *si); void *img;
        si->shmid = shmget(IPC_PRIVATE, bytes, IPC_CREAT | 0600);
        if (si->shmid >= 0) {
            si->shmaddr = (char *)shmat(si->shmid, 0, 0); si->readOnly = 0;
            if (si->shmaddr != (char *)-1) {
                img = x->XShmCreateImage(x->dpy, x->vis, (unsigned)x->depth, 2, 0, si, (unsigned)W, (unsigned)H);
                if (img) {
                    ((ximage_head_t *)img)->data = si->shmaddr;
                    if (x->XShmAttach(x->dpy, si) && (x->XSync(x->dpy, 0), 1)) {
                        shmctl(si->shmid, IPC_RMID, 0);
                        x->shminfo = si; x->shmaddr = si->shmaddr; x->img = img; x->buf = (uint32_t *)si->shmaddr;
                        memset(x->buf, 0, bytes); return 0;
                    }
                    ((ximage_head_t *)img)->data = 0; if (x->XDestroyImage) x->XDestroyImage(img);
                }
                shmdt(si->shmaddr);
            }
            shmctl(si->shmid, IPC_RMID, 0);
        }
        free(si); x->shm = 0;
        fprintf(stderr, "X11: shared memory unavailable, using XPutImage\n");
    }
    x->buf = (uint32_t *)calloc(1, bytes);
    x->img = x->buf ? x->XCreateImage(x->dpy, x->vis, (unsigned)x->depth, 2, 0, (char *)x->buf, (unsigned)W, (unsigned)H, 32, 0) : 0;
    return (x->buf && x->img) ? 0 : -1;
}

static int x11_open(vo_t *v, int w, int h) {
    x11_t *x = (x11_t *)calloc(1, sizeof *x); int scr, bw, bh;
    if (!x) return -1;
    v->p = x;
    x->lib = dlopen("libX11.so.6", RTLD_NOW);
    if (!x->lib) { fprintf(stderr, "cannot load libX11.so.6 (use -v term)\n"); return -1; }
    LOADX(XOpenDisplay); LOADX(XDefaultScreen); LOADX(XRootWindow); LOADX(XDefaultVisual); LOADX(XDefaultDepth);
    LOADX(XBlackPixel); LOADX(XCreateSimpleWindow); LOADX(XSelectInput); LOADX(XMapWindow); LOADX(XStoreName);
    LOADX(XCreateGC); LOADX(XCreateImage); LOADX(XPutImage); LOADX(XPending); LOADX(XNextEvent); LOADX(XFlush);
    LOADX(XCloseDisplay); LOADX(XInternAtom); LOADX(XSetWMProtocols); LOADX(XLookupKeysym);
    x->XDestroyImage = (int (*)(void *))dlsym(x->lib, "XDestroyImage");
    if (!x->XDestroyImage) x->XDestroyImage = (int (*)(void *))dlsym(x->lib, "_XDestroyImage");
    x->dpy = x->XOpenDisplay(0);
    if (!x->dpy) { fprintf(stderr, "cannot open X display (use -v term)\n"); return -1; }
    scr = x->XDefaultScreen(x->dpy); x->vis = x->XDefaultVisual(x->dpy, scr); x->depth = x->XDefaultDepth(x->dpy, scr);
    if (x->depth != 24 && x->depth != 32) { fprintf(stderr, "X11: unsupported depth %d\n", x->depth); return -1; }
    fit(w, h, 1280, 800, &bw, &bh); if (w < bw) { bw = w; bh = h; }
    x->W = bw & ~1; x->H = bh & ~1; x->vw = w; x->vh = h;
    x->win = x->XCreateSimpleWindow(x->dpy, x->XRootWindow(x->dpy, scr), 0, 0, (unsigned)x->W, (unsigned)x->H, 0, 0, x->XBlackPixel(x->dpy, scr));
    x->XStoreName(x->dpy, x->win, "m264play");
    x->XSelectInput(x->dpy, x->win, (1L << 0) | (1L << 15) | (1L << 17));
    x->wm_delete = x->XInternAtom(x->dpy, "WM_DELETE_WINDOW", 0);
    x->XSetWMProtocols(x->dpy, x->win, &x->wm_delete, 1);
    x->gc = x->XCreateGC(x->dpy, x->win, 0, 0);
    x->XMapWindow(x->dpy, x->win);
    x->xext = getenv("M264_NOSHM") ? 0 : dlopen("libXext.so.6", RTLD_NOW);
    if (x->xext) {
        x->XShmQueryExtension = (int (*)(void *))dlsym(x->xext, "XShmQueryExtension");
        x->XShmCreateImage = (void *(*)(void *, void *, unsigned, int, char *, void *, unsigned, unsigned))dlsym(x->xext, "XShmCreateImage");
        x->XShmAttach = (int (*)(void *, void *))dlsym(x->xext, "XShmAttach");
        x->XShmDetach = (int (*)(void *, void *))dlsym(x->xext, "XShmDetach");
        x->XShmPutImage = (int (*)(void *, unsigned long, void *, void *, int, int, int, int, unsigned, unsigned, int))dlsym(x->xext, "XShmPutImage");
        x->XSync = (int (*)(void *, int))dlsym(x->lib, "XSync");
        x->shm = x->XShmQueryExtension && x->XShmCreateImage && x->XShmAttach && x->XShmDetach && x->XShmPutImage && x->XSync && x->XShmQueryExtension(x->dpy);
    }
    if (x11_make_img(x, x->W, x->H) < 0) return -1;
    x->dirty = 1;
    return 0;
}
static void x11_flip(x11_t *x) {
    if (x->shm) { x->XShmPutImage(x->dpy, x->win, x->gc, x->img, 0, 0, 0, 0, (unsigned)x->W, (unsigned)x->H, 0); x->shm_busy = 1; }
    else x->XPutImage(x->dpy, x->win, x->gc, x->img, 0, 0, 0, 0, (unsigned)x->W, (unsigned)x->H);
    x->XFlush(x->dpy);
}
static void x11_show(vo_t *v, const m264_frame *f, int csp) {
    x11_t *x = (x11_t *)v->p; int dw, dh, ox, oy;
    fit(f->width, f->height, x->W, x->H, &dw, &dh); dw &= ~1; dh &= ~1;
    ox = (x->W - dw) / 2; oy = (x->H - dh) / 2;
    if (x->shm_busy) { x->XSync(x->dpy, 0); x->shm_busy = 0; }
    if (x->dirty) { memset(x->buf, 0, (size_t)x->W * x->H * 4); x->dirty = 0; }
    yuv_to_xrgb(f, x->buf + (size_t)oy * x->W + ox, x->W, dw, dh, csp);
    x->have_frame = 1; x11_flip(x);
}
static int x11_events(vo_t *v) {
    x11_t *x = (x11_t *)v->p; long ev[24];
    while (x->XPending(x->dpy)) {
        int type;
        x->XNextEvent(x->dpy, ev);
        memcpy(&type, ev, sizeof type);
        if (type == 2) {
            unsigned long k = x->XLookupKeysym(ev, 0);
            if (k == 0xff1b || k == 'q' || k == 'Q') return 1;
        } else if (type == 33) {
            if ((unsigned long)((xclient_t *)ev)->data[0] == x->wm_delete) return 1;
        } else if (type == 22) {
            xconf_t *c = (xconf_t *)ev; int nw = c->width & ~1, nh = c->height & ~1;
            if (nw >= 16 && nh >= 16 && (nw != x->W || nh != x->H)) {
                int ow = x->W, oh = x->H;
                x11_free_img(x); x->W = nw; x->H = nh;
                if (x11_make_img(x, nw, nh) < 0) { x->W = ow; x->H = oh; if (x11_make_img(x, ow, oh) < 0) return 1; }
                x->dirty = 1;
            }
        } else if (type == 12 && x->have_frame) x11_flip(x);
    }
    return 0;
}
static void x11_close(vo_t *v) {
    x11_t *x = (x11_t *)v->p; if (!x) return;
    x11_free_img(x);
    if (x->dpy) x->XCloseDisplay(x->dpy);
    free(x);
}

typedef struct {
    struct termios old; int raw; uint32_t *buf; size_t cap; char *out; size_t ocap;
    uint32_t *shown;
    size_t shown_cap; int sw, sh, sx, sy, tol;
} term_t;

static void term_restore(term_t *t) {
    if (!t->raw) return;
    (void)!write(1, "\x1b[0m\x1b[?25h\x1b[?1049l", 19);
    tcsetattr(0, TCSANOW, &t->old); t->raw = 0;
}
static int term_open(vo_t *v, int w, int h) {
    term_t *t = (term_t *)calloc(1, sizeof *t); struct termios n; (void)w; (void)h;
    if (!t) return -1;
    v->p = t;
    if (!isatty(1) || !isatty(0)) { fprintf(stderr, "terminal output needs a tty\n"); return -1; }
    tcgetattr(0, &t->old); n = t->old; n.c_lflag &= ~(tcflag_t)(ICANON | ECHO | ISIG); n.c_cc[VMIN] = 0; n.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &n); t->raw = 1;
    t->tol = getenv("M264_TERM_TOL") ? atoi(getenv("M264_TERM_TOL")) : 6;
    if (t->tol < 0) t->tol = 0;
    (void)!write(1, "\x1b[?1049h\x1b[?25l\x1b[2J", 19);
    return 0;
}
static size_t put_num(char *o, int v) {
    char tmp[4]; int n = 0; size_t k = 0;
    do { tmp[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) o[k++] = tmp[--n];
    return k;
}
static int col_near(uint32_t a, uint32_t b, int tol) {
    int dr = (int)(a >> 16 & 255) - (int)(b >> 16 & 255), dg = (int)(a >> 8 & 255) - (int)(b >> 8 & 255);
    int db = (int)(a & 255) - (int)(b & 255);
    return dr <= tol && dr >= -tol && dg <= tol && dg >= -tol && db <= tol && db >= -tol;
}
static size_t put_rgb(char *o, uint32_t c) {
    size_t n = put_num(o, (int)(c >> 16 & 255)); o[n++] = ';';
    n += put_num(o + n, (int)(c >> 8 & 255)); o[n++] = ';';
    n += put_num(o + n, (int)(c & 255));
    return n;
}

static void term_show(vo_t *v, const m264_frame *f, int csp) {
    term_t *t = (term_t *)v->p; struct winsize ws; int cols = 80, rows = 24, pw, ph, dw, dh, ox, oy, x, y;
    const uint32_t NONE = 0xffffffffu;
    size_t n = 0, need, cells;
    uint32_t lf = NONE, lb = NONE;
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) { cols = ws.ws_col; rows = ws.ws_row; }
    pw = cols; ph = rows * 2;
    fit(f->width, f->height, pw, ph, &dw, &dh); dh &= ~1;
    if (dh < 2) dh = 2;
    if ((size_t)dw * dh > t->cap) { free(t->buf); t->cap = (size_t)dw * dh; t->buf = (uint32_t *)malloc(t->cap * 4); }
    need = (size_t)cols * rows * 48 + 64;
    if (need > t->ocap) { free(t->out); t->ocap = need; t->out = (char *)malloc(need); }
    cells = (size_t)dw * dh;
    if (cells > t->shown_cap) { free(t->shown); t->shown_cap = cells; t->shown = (uint32_t *)malloc(cells * 4); t->sw = 0; }
    if (!t->buf || !t->out || !t->shown) return;
    yuv_to_xrgb(f, t->buf, dw, dw, dh, csp);
    ox = (pw - dw) / 2; oy = (rows - dh / 2) / 2;
    if (t->sw != dw || t->sh != dh || t->sx != ox || t->sy != oy) {
        memcpy(t->out, "\x1b[0m\x1b[2J", 8); n = 8;
        for (x = 0; x < (int)cells; x++) t->shown[x] = NONE;
        t->sw = dw; t->sh = dh; t->sx = ox; t->sy = oy;
    }
    for (y = 0; y < dh; y += 2) {
        const uint32_t *top = t->buf + (size_t)y * dw, *bot = top + dw;
        uint32_t *st = t->shown + (size_t)y * dw, *sb = st + dw;
        int cur = -1;
        for (x = 0; x < dw; x++) {
            uint32_t a = top[x], b = bot[x];
            if (st[x] != NONE && col_near(a, st[x], t->tol) && col_near(b, sb[x], t->tol)) continue;
            if (cur != x) {
                if (cur >= 0 && x - cur <= 3) {
                    for (; cur < x; cur++) {
                        uint32_t ga = st[cur], gb = sb[cur];
                        if (ga != lf || gb != lb) break;
                        memcpy(t->out + n, "\xe2\x96\x80", 3); n += 3;
                    }
                }
                if (cur != x) {
                    if (cur >= 0) { t->out[n++] = '\x1b'; t->out[n++] = '['; n += put_num(t->out + n, x - cur); t->out[n++] = 'C'; }
                    else {
                        t->out[n++] = '\x1b'; t->out[n++] = '['; n += put_num(t->out + n, oy + y / 2 + 1);
                        t->out[n++] = ';'; n += put_num(t->out + n, ox + x + 1); t->out[n++] = 'H';
                    }
                }
            }
            if (lf != NONE && col_near(a, lf, t->tol)) a = lf;
            if (lb != NONE && col_near(b, lb, t->tol)) b = lb;
            if (a != lf || b != lb) {
                memcpy(t->out + n, "\x1b[", 2); n += 2;
                if (a != lf) { memcpy(t->out + n, "38;2;", 5); n += 5; n += put_rgb(t->out + n, a); }
                if (b != lb) {
                    if (a != lf) t->out[n++] = ';';
                    memcpy(t->out + n, "48;2;", 5); n += 5; n += put_rgb(t->out + n, b);
                }
                t->out[n++] = 'm'; lf = a; lb = b;
            }
            memcpy(t->out + n, "\xe2\x96\x80", 3); n += 3;
            st[x] = a; sb[x] = b; cur = x + 1;
        }
    }
    if (lf != NONE) { memcpy(t->out + n, "\x1b[0m", 4); n += 4; }
    { size_t off = 0; while (off < n) { ssize_t w = write(1, t->out + off, n - off); if (w <= 0) break; off += (size_t)w; } }
}
static int term_events(vo_t *v) {
    unsigned char c[16]; ssize_t n; (void)v;
    while ((n = read(0, c, sizeof c)) > 0) {
        if (c[0] == 'q' || c[0] == 'Q' || c[0] == 3 || (c[0] == 27 && n == 1)) return 1;
    }
    return 0;
}
static void term_close(vo_t *v) { term_t *t = (term_t *)v->p; if (!t) return; term_restore(t); free(t->buf); free(t->out); free(t->shown); free(t); }

typedef struct ao {
    int  (*open)(struct ao *, int rate, int ch);
    long (*write)(struct ao *, const int16_t *pcm, long frames);
    long (*queued)(struct ao *);
    void (*close)(struct ao *);
    void *p; int rate, ch;
} ao_t;

typedef struct {
    void *lib, *pcm; char dev[64];
    int (*open)(void **, const char *, int, int); int (*set_params)(void *, int, int, unsigned, unsigned, int, unsigned);
    long (*writei)(void *, const void *, unsigned long); int (*delay)(void *, long *); int (*recover)(void *, int, int);
    int (*drain)(void *); int (*close)(void *);
} alsa_t;

static int alsa_open(ao_t *a, int rate, int ch) {
    alsa_t *s = (alsa_t *)a->p; int r;
    s->lib = dlopen("libasound.so.2", RTLD_NOW);
    if (!s->lib) { fprintf(stderr, "cannot load libasound.so.2 (use -a none or -a wav:file)\n"); return -1; }
    s->open = (int (*)(void **, const char *, int, int))dlsym(s->lib, "snd_pcm_open");
    s->set_params = (int (*)(void *, int, int, unsigned, unsigned, int, unsigned))dlsym(s->lib, "snd_pcm_set_params");
    s->writei = (long (*)(void *, const void *, unsigned long))dlsym(s->lib, "snd_pcm_writei");
    s->delay = (int (*)(void *, long *))dlsym(s->lib, "snd_pcm_delay");
    s->recover = (int (*)(void *, int, int))dlsym(s->lib, "snd_pcm_recover");
    s->drain = (int (*)(void *))dlsym(s->lib, "snd_pcm_drain");
    s->close = (int (*)(void *))dlsym(s->lib, "snd_pcm_close");
    if (!s->open || !s->set_params || !s->writei || !s->delay || !s->recover || !s->close) { fprintf(stderr, "libasound: missing symbols\n"); return -1; }
    r = s->open(&s->pcm, s->dev, 0  , 1  );
    if (r < 0) { fprintf(stderr, "ALSA: cannot open '%s' (%d)\n", s->dev, r); return -1; }
    r = s->set_params(s->pcm, 2  , 3  , (unsigned)ch, (unsigned)rate, 1, 250000);
    if (r < 0) { s->close(s->pcm); s->pcm = 0; return -1; }
    return 0;
}
static long alsa_write(ao_t *a, const int16_t *pcm, long frames) {
    alsa_t *s = (alsa_t *)a->p; long r = s->writei(s->pcm, pcm, (unsigned long)frames);
    if (r == -11) return 0;
    if (r < 0) { if (s->recover(s->pcm, (int)r, 1) < 0) return -1; return 0; }
    return r;
}
static long alsa_queued(ao_t *a) { alsa_t *s = (alsa_t *)a->p; long d = 0; if (s->delay(s->pcm, &d) < 0 || d < 0) return -1; return d; }
static void alsa_close(ao_t *a) {
    alsa_t *s = (alsa_t *)a->p; if (!s) return;
    if (s->pcm) { if (s->drain) { int fl = 0; (void)fl; s->drain(s->pcm); } s->close(s->pcm); }
    free(s);
}

typedef struct { FILE *f; i64 t0; long written; long data_bytes; } virt_t;

static void wav_header(FILE *f, int rate, int ch, long bytes) {
    uint8_t h[44]; uint32_t v;
    memcpy(h, "RIFF", 4); v = (uint32_t)(36 + bytes); memcpy(h + 4, &v, 4);
    memcpy(h + 8, "WAVEfmt ", 8); v = 16; memcpy(h + 16, &v, 4);
    h[20] = 1; h[21] = 0; h[22] = (uint8_t)ch; h[23] = 0;
    v = (uint32_t)rate; memcpy(h + 24, &v, 4); v = (uint32_t)(rate * ch * 2); memcpy(h + 28, &v, 4);
    h[32] = (uint8_t)(ch * 2); h[33] = 0; h[34] = 16; h[35] = 0;
    memcpy(h + 36, "data", 4); v = (uint32_t)bytes; memcpy(h + 40, &v, 4);
    fwrite(h, 1, 44, f);
}
static int virt_open(ao_t *a, int rate, int ch) {
    virt_t *s = (virt_t *)a->p; s->t0 = now_us();
    if (s->f) wav_header(s->f, rate, ch, 0);
    return 0;
}
static long virt_queued(ao_t *a) {
    virt_t *s = (virt_t *)a->p; long played = (long)((now_us() - s->t0) * a->rate / 1000000);
    long q = s->written - played; return q < 0 ? 0 : q;
}
static long virt_write(ao_t *a, const int16_t *pcm, long frames) {
    virt_t *s = (virt_t *)a->p;
    if (virt_queued(a) >= a->rate / 3) return 0;
    if (s->f) fwrite(pcm, 2 * (size_t)a->ch, (size_t)frames, s->f);
    s->written += frames; s->data_bytes += frames * a->ch * 2; return frames;
}
static void virt_close(ao_t *a) {
    virt_t *s = (virt_t *)a->p; if (!s) return;
    if (s->f) { rewind(s->f); wav_header(s->f, a->rate, a->ch, s->data_bytes); fclose(s->f); }
    free(s);
}

typedef struct {
    m264 *dec; const mmp4_track *trk; const uint8_t *base;
    const uint8_t *raw; size_t rawsz, rawpos; double fps;
    size_t si; const uint8_t *p, *end;
    i64 *pts; size_t npts, pi;
    i64 last_pts, dur_us;
    int eof, flushed, draining, nframes, errors;
} vsrc_t;

static int cmp_i64(const void *a, const void *b) { i64 x = *(const i64 *)a, y = *(const i64 *)b; return x < y ? -1 : x > y; }

static int vsrc_build_pts(vsrc_t *v) {
    size_t i, n = v->trk->n;
    v->pts = (i64 *)malloc((n ? n : 1) * sizeof(i64));
    if (!v->pts) return -1;
    for (i = 0; i < n; i++) v->pts[i] = v->trk->s[i].cts * 1000000 / v->trk->timescale;
    qsort(v->pts, n, sizeof(i64), cmp_i64);
    for (i = n; i-- > 0;) v->pts[i] -= v->pts[0];
    v->npts = n; v->pi = 0;
    return 0;
}

static i64 vsrc_stamp(vsrc_t *v) {
    i64 t;
    if (v->trk) t = v->pi < v->npts ? v->pts[v->pi++] : v->last_pts + v->dur_us;
    else t = (i64)(v->nframes * 1e6 / v->fps);
    v->last_pts = t; v->nframes++;
    return t;
}

static int vsrc_next(vsrc_t *v, m264_frame *f, i64 *pts) {
    for (;;) {
        int r = 0;
        if (v->draining) {
            if (m264_next_frame(v->dec, f) == M264_FRAME) { *pts = vsrc_stamp(v); return 1; }
            v->draining = 0;
        }
        if (v->trk) {
            if (v->p >= v->end) {
                if (v->si >= v->trk->n) {
                    if (m264_flush(v->dec, f) == M264_FRAME) { *pts = vsrc_stamp(v); return 1; }
                    return 0;
                }
                {   const mmp4_sample *s = &v->trk->s[v->si++];
                    v->p = v->base + s->off; v->end = v->p + s->size;
                    if (v->si < v->trk->n) v->dur_us = (v->trk->s[v->si].dts - s->dts) * 1000000 / v->trk->timescale; }
            }
            {   size_t len = 0; int i, nl = v->trk->nal_len;
                if (v->p + nl > v->end) { v->p = v->end; continue; }
                for (i = 0; i < nl; i++) len = (len << 8) | v->p[i];
                v->p += nl;
                if (len > (size_t)(v->end - v->p)) { v->p = v->end; v->errors++; continue; }
                r = m264_decode_nal(v->dec, v->p, len, f); v->p += len;
            }
        } else {
            const uint8_t *nal; size_t n = m264_annexb_next(v->raw, v->rawsz, &v->rawpos, &nal);
            if (!n) {
                if (m264_flush(v->dec, f) == M264_FRAME) { *pts = vsrc_stamp(v); return 1; }
                return 0;
            }
            r = m264_decode_nal(v->dec, nal, n, f);
        }
        if (r == M264_FRAME) { v->draining = 1; *pts = vsrc_stamp(v); return 1; }
        if (r < 0) v->errors++;
    }
}

#define VQN 10
typedef struct {
    struct { uint8_t *buf; size_t cap; m264_frame f; i64 pts; } s[VQN];
    int head, tail, count, done, stop;
    pthread_mutex_t mu; pthread_cond_t cv; pthread_t th; vsrc_t *vs; int started;
} vq_t;

static void vq_finish(vq_t *q) { pthread_mutex_lock(&q->mu); q->done = 1; pthread_cond_broadcast(&q->cv); pthread_mutex_unlock(&q->mu); }
static void *vq_run(void *arg) {
    vq_t *q = (vq_t *)arg; m264_frame f; i64 p;
    for (;;) {
        int w, h, cw, ch, k, y; size_t need; uint8_t *b;
        pthread_mutex_lock(&q->mu);
        while (q->count == VQN && !q->stop) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) { pthread_mutex_unlock(&q->mu); break; }
        pthread_mutex_unlock(&q->mu);
        if (!vsrc_next(q->vs, &f, &p)) { vq_finish(q); break; }
        w = f.width; h = f.height; cw = (w + 1) / 2; ch = (h + 1) / 2;
        need = (size_t)w * h + 2 * (size_t)cw * ch;
        k = q->head;
        if (q->s[k].cap < need) {
            free(q->s[k].buf); q->s[k].buf = (uint8_t *)malloc(need); q->s[k].cap = q->s[k].buf ? need : 0;
            if (!q->s[k].buf) { vq_finish(q); break; }
        }
        b = q->s[k].buf;
        for (y = 0; y < h; y++) memcpy(b + (size_t)y * w, f.plane[0] + (size_t)y * f.stride[0], (size_t)w);
        for (k = 0; k < 2; k++) {
            uint8_t *d = b + (size_t)w * h + (size_t)k * cw * ch;
            for (y = 0; y < ch; y++) memcpy(d + (size_t)y * cw, f.plane[1 + k] + (size_t)y * f.stride[1 + k], (size_t)cw);
        }
        k = q->head;
        q->s[k].f.width = w; q->s[k].f.height = h;
        q->s[k].f.plane[0] = b; q->s[k].f.plane[1] = b + (size_t)w * h; q->s[k].f.plane[2] = b + (size_t)w * h + (size_t)cw * ch;
        q->s[k].f.stride[0] = w; q->s[k].f.stride[1] = q->s[k].f.stride[2] = cw;
        q->s[k].pts = p;
        pthread_mutex_lock(&q->mu);
        q->head = (q->head + 1) % VQN; q->count++; pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
    }
    return 0;
}
static int vq_start(vq_t *q, vsrc_t *vs) {
    memset(q, 0, sizeof *q); q->vs = vs;
    pthread_mutex_init(&q->mu, 0); pthread_cond_init(&q->cv, 0);
    q->started = pthread_create(&q->th, 0, vq_run, q) == 0;
    return q->started ? 0 : -1;
}
static int vq_peek(vq_t *q, m264_frame *f, i64 *pts, int *eof) {
    int r = 0; *eof = 0;
    pthread_mutex_lock(&q->mu);
    if (q->count) { *f = q->s[q->tail].f; *pts = q->s[q->tail].pts; r = 1; }
    else *eof = q->done;
    pthread_mutex_unlock(&q->mu);
    return r;
}
static void vq_pop(vq_t *q) {
    pthread_mutex_lock(&q->mu); q->tail = (q->tail + 1) % VQN; q->count--; pthread_cond_broadcast(&q->cv); pthread_mutex_unlock(&q->mu);
}
static void vq_stop(vq_t *q) {
    int i;
    if (!q->started) return;
    pthread_mutex_lock(&q->mu); q->stop = 1; pthread_cond_broadcast(&q->cv); pthread_mutex_unlock(&q->mu);
    pthread_join(q->th, 0); q->started = 0;
    for (i = 0; i < VQN; i++) free(q->s[i].buf);
}

typedef struct {
    maac *dec; const mmp4_track *trk; const uint8_t *base; const uint8_t *raw; size_t rawsz, rawpos, si;
    int16_t pcm[MAAC_FRAME_SAMPLES * MAAC_MAX_CHANNELS]; int errors;
} asrc_t;

static int asrc_next(asrc_t *a) {
    for (;;) {
        const uint8_t *data; size_t n; int r;
        if (a->trk) {
            const mmp4_sample *s; if (a->si >= a->trk->n) return 0;
            s = &a->trk->s[a->si++]; data = a->base + s->off; n = s->size;
        } else {
            int sr, cc; if (!maac_adts_next(a->raw, a->rawsz, &a->rawpos, &data, &n, &sr, &cc)) return 0;
            if (maac_set_config(a->dec, sr, cc)) { a->errors++; continue; }
        }
        r = maac_decode(a->dec, data, n, a->pcm);
        if (r > 0) return r;
        a->errors++;
    }
}

static void usage(void) {
    fputs("usage: m264play [options] file\n"
          "  file        .mp4/.m4v/.mov (H.264+AAC-LC), raw Annex-B .h264/.264, or ADTS .aac\n"
          "  -v MODE     video output: auto (default), x11, term, none\n"
          "  -a MODE     audio output: alsa (default), alsa:DEVICE, wav:FILE, none\n"
          "  -r FPS      frame rate for raw .h264 input (default 25)\n"
          "  -skiploopfilter  disable H.264 in-loop deblocking\n"
          "  -ignorecrop  output the uncropped coded frame\n"
          "  -m          mute (same as -a none)\n"
          "keys (x11/term): q or Esc quits\n", stderr);
}

static int downmix_ok(int ch) { return ch > 2; }
static void downmix(const int16_t *in, int ch, int n, int16_t *out) {
    int i;
    for (i = 0; i < n; i++) {
        const int16_t *s = in + i * ch; float l = s[0], r = s[ch > 1 ? 1 : 0];
        if (ch > 2) { l += 0.707f * s[2]; r += 0.707f * s[2]; }
        if (ch > 4) { l += 0.707f * s[4]; r += 0.707f * s[5 < ch ? 5 : 4]; }
        if (ch > 6) { l += 0.5f * s[6]; r += 0.5f * s[7]; }
        l *= 0.55f; r *= 0.55f;
        out[2 * i] = (int16_t)(l > 32767 ? 32767 : l < -32768 ? -32768 : l);
        out[2 * i + 1] = (int16_t)(r > 32767 ? 32767 : r < -32768 ? -32768 : r);
    }
}

int main(int argc, char **argv) {
    const char *file = 0, *vmode = "auto", *amode = "alsa"; double fps = 25.0; int i;
    unsigned decoder_flags = 0;
    uint8_t *map; size_t size;
    mmp4 mp; int have_mp4 = 0; const mmp4_track *vt = 0, *at = 0;
    vsrc_t vs; asrc_t as; vq_t vq; int have_v = 0, have_a = 0;
    vo_t vo; ao_t ao; int vo_open = 0, ao_open = 0, a_ch = 2, a_rate = 48000, a_down = 0;
    m264_frame fr; i64 pend_pts = 0; int pend = 0, vw = 0, vh = 0, csp = 0;
    long a_written = 0, a_pend_off = 0, a_pend_n = 0; int a_eof = 0;
    i64 t0, last_clk = 0, wall_off = 0, shown = 0, dropped = 0, st_late_max = 0, st_show_max = 0, st_show_sum = 0, st_late_n = 0; int stats = getenv("M264_STATS") != 0; int audio_clock_live = 0;
    int16_t dm[MAAC_FRAME_SAMPLES * 2];

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v") && i + 1 < argc) vmode = argv[++i];
        else if (!strcmp(argv[i], "-a") && i + 1 < argc) amode = argv[++i];
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) fps = atof(argv[++i]);
        else if (!strcmp(argv[i], "-skiploopfilter")) decoder_flags |= M264_FLAG_SKIP_LOOP_FILTER;
        else if (!strcmp(argv[i], "-ignorecrop")) decoder_flags |= M264_FLAG_IGNORE_CROP;
        else if (!strcmp(argv[i], "-m")) amode = "none";
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(); return 0; }
        else if (argv[i][0] == '-' && argv[i][1]) { usage(); return 1; }
        else file = argv[i];
    }
    if (!file || fps <= 0) { usage(); return 1; }

    {
        char ioerr[256];
        map = nio_slurp(file, &size, ioerr, sizeof ioerr);
        if (!map) { fprintf(stderr, "%s\n", ioerr); return 1; }
        if (size < 16) { fprintf(stderr, "%s: file too small\n", file); free(map); return 1; }
    }

    memset(&vs, 0, sizeof vs); memset(&as, 0, sizeof as); memset(&vq, 0, sizeof vq);
    if ((size > 12 && !memcmp(map + 4, "ftyp", 4)) ||
        (size > 8 && (!memcmp(map + 4, "moov", 4) ||
                      !memcmp(map + 4, "mdat", 4) ||
                      !memcmp(map + 4, "wide", 4)))) {
        const char *err = 0;
        if (mmp4_open(&mp, map, size, &err)) { fprintf(stderr, "%s: %s\n", file, err); return 1; }
        have_mp4 = 1; vt = mmp4_find(&mp, 1); at = mmp4_find(&mp, 2);
    }
    if (have_mp4) {
        if (vt) {
            const uint8_t *e = vt->extra; size_t k; int n, j, r; m264_frame dummy;
            vs.dec = m264_new(); vs.trk = vt; vs.base = map; vs.dur_us = 40000;
            if (vsrc_build_pts(&vs)) { fprintf(stderr, "out of memory\n"); return 1; }
            if (!vs.dec) { fprintf(stderr, "out of memory\n"); return 1; }
            if (m264_set_flags(vs.dec, decoder_flags) < 0) { fprintf(stderr, "invalid decoder flags\n"); return 1; }
            if (vt->extra_size < 7 || e[0] != 1) { fprintf(stderr, "bad avcC\n"); return 1; }
            n = e[5] & 31; k = 6;
            if (!n) { fprintf(stderr, "avcC has no SPS\n"); return 1; }
            for (j = 0; j < n; j++) {
                size_t l;
                if (vt->extra_size - k < 2) { fprintf(stderr, "truncated avcC SPS table\n"); return 1; }
                l = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
                if (!l || l > vt->extra_size - k) { fprintf(stderr, "truncated avcC SPS\n"); return 1; }
                r = m264_decode_nal(vs.dec, e + k, l, &dummy);
                if (r < 0) { fprintf(stderr, "avcC SPS: %s\n", m264_error(vs.dec)); return 1; }
                k += l;
            }
            if (k >= vt->extra_size) { fprintf(stderr, "avcC has no PPS count\n"); return 1; }
            n = e[k++];
            if (!n) { fprintf(stderr, "avcC has no PPS\n"); return 1; }
            for (j = 0; j < n; j++) {
                size_t l;
                if (vt->extra_size - k < 2) { fprintf(stderr, "truncated avcC PPS table\n"); return 1; }
                l = ((size_t)e[k] << 8) | e[k + 1]; k += 2;
                if (!l || l > vt->extra_size - k) { fprintf(stderr, "truncated avcC PPS\n"); return 1; }
                r = m264_decode_nal(vs.dec, e + k, l, &dummy);
                if (r < 0) { fprintf(stderr, "avcC PPS: %s\n", m264_error(vs.dec)); return 1; }
                k += l;
            }
            have_v = 1; vw = vt->width; vh = vt->height;
        }
        if (at) {
            as.dec = maac_new(); as.trk = at; as.base = map;
            if (maac_set_asc(as.dec, at->extra, at->extra_size)) { fprintf(stderr, "audio disabled: %s\n", maac_error(as.dec)); maac_free(as.dec); as.dec = 0; }
            else have_a = 1;
        }
    } else if (size > 3 && ((map[0] == 0xFF && (map[1] & 0xF6) == 0xF0))) {
        as.dec = maac_new(); as.raw = map; as.rawsz = size; have_a = 1;
    } else {
        vs.dec = m264_new(); vs.raw = map; vs.rawsz = size; vs.fps = fps; have_v = 1;
        if (!vs.dec || m264_set_flags(vs.dec, decoder_flags) < 0) { fprintf(stderr, "decoder configuration failed\n"); return 1; }
    }
    if (!have_v && !have_a) { fprintf(stderr, "%s: nothing playable\n", file); return 1; }
    if (!strcmp(vmode, "none") && !have_a && have_v) fprintf(stderr, "note: video-only file with -v none: decoding only\n");

    if (have_v) {
        i64 p;
        int eof = 0, got = 0;
        if (vq_start(&vq, &vs) == 0)
            for (;;) { got = vq_peek(&vq, &fr, &p, &eof); if (got || eof) break; sleep_us(1000); }
        if (got) { pend = 1; pend_pts = p; vw = fr.width; vh = fr.height; }
        else { vq_stop(&vq); fprintf(stderr, "no decodable video frames (%s)\n", vs.dec ? m264_error(vs.dec) : ""); have_v = 0; }
        {
            int matrix = M264_MATRIX_UNSPECIFIED, full = 0;
            if (vs.dec) m264_get_color_info(vs.dec, &matrix, &full);
            if (vt && vt->color_matrix_coeffs >= 0)
                matrix = vt->color_matrix_coeffs == 1 ? M264_MATRIX_BT709 :
                         (vt->color_matrix_coeffs == 5 || vt->color_matrix_coeffs == 6) ? M264_MATRIX_BT601 :
                         M264_MATRIX_UNSPECIFIED;
            if (vt && vt->color_full_range >= 0) full = vt->color_full_range;
            if (matrix == M264_MATRIX_UNSPECIFIED) matrix = vh >= 720 ? M264_MATRIX_BT709 : M264_MATRIX_BT601;
            csp = (matrix == M264_MATRIX_BT709 ? 1 : 0) | (full ? 2 : 0);
        }
    }
    if (have_a) {
        int n = asrc_next(&as);
        if (n > 0) { a_pend_n = n; a_pend_off = 0; a_rate = maac_get_info(as.dec)->sample_rate; a_ch = maac_get_info(as.dec)->channels; }
        else { fprintf(stderr, "audio disabled: no decodable frames (%s)\n", maac_error(as.dec)); have_a = 0; }
    }
    if (!have_v && !have_a) return 1;

    signal(SIGINT, on_sig); signal(SIGTERM, on_sig); signal(SIGPIPE, SIG_IGN);

    memset(&vo, 0, sizeof vo); vo.open = none_open; vo.show = none_show; vo.events = none_events; vo.close = none_close;
    if (have_v && strcmp(vmode, "none")) {
        int x11 = !strcmp(vmode, "x11") || (!strcmp(vmode, "auto") && (getenv("DISPLAY") || getenv("WAYLAND_DISPLAY")));
        if (!x11 && strcmp(vmode, "term") && strcmp(vmode, "auto")) { usage(); return 1; }
        if (x11) { vo.open = x11_open; vo.show = x11_show; vo.events = x11_events; vo.close = x11_close; }
        else { vo.open = term_open; vo.show = term_show; vo.events = term_events; vo.close = term_close; }
        if (vo.open(&vo, vw, vh) < 0) {
            if (x11 && !strcmp(vmode, "auto") && isatty(1)) {
                x11_close(&vo); memset(&vo, 0, sizeof vo); vo.open = term_open; vo.show = term_show; vo.events = term_events; vo.close = term_close;
                if (vo.open(&vo, vw, vh) < 0) return 1;
            } else return 1;
        }
        vo_open = 1;
    }

    memset(&ao, 0, sizeof ao);
    if (have_a && strcmp(amode, "none")) {
        ao.rate = a_rate; ao.ch = a_ch;
        if (!strncmp(amode, "alsa", 4) && (amode[4] == 0 || amode[4] == ':')) {
            alsa_t *s = (alsa_t *)calloc(1, sizeof *s); snprintf(s->dev, sizeof s->dev, "%s", amode[4] == ':' ? amode + 5 : "default");
            ao.p = s; ao.open = alsa_open; ao.write = alsa_write; ao.queued = alsa_queued; ao.close = alsa_close;
            if (ao.open(&ao, a_rate, a_ch) < 0 && downmix_ok(a_ch)) { fprintf(stderr, "ALSA: retrying as stereo downmix\n"); a_down = 1; ao.ch = 2; if (ao.open(&ao, a_rate, 2) < 0) ao.open = 0; }
            else if (ao.open == alsa_open && !((alsa_t *)ao.p)->pcm) ao.open = 0;
            if (!ao.open) { alsa_close(&ao); memset(&ao, 0, sizeof ao); }
        } else if (!strncmp(amode, "wav:", 4)) {
            virt_t *s = (virt_t *)calloc(1, sizeof *s); s->f = fopen(amode + 4, "wb");
            if (!s->f) { perror(amode + 4); return 1; }
            ao.p = s; ao.open = virt_open; ao.write = virt_write; ao.queued = virt_queued; ao.close = virt_close; ao.open(&ao, a_rate, a_ch);
        } else { usage(); return 1; }
        if (ao.write) ao_open = 1; else fprintf(stderr, "audio disabled (no usable output); video continues on system clock\n");
    }

    fprintf(stderr, "%s: %s%dx%d  %s%d Hz %d ch  [video %s, audio %s]\n", file,
            have_v ? "video " : "", vw, vh, have_a ? "audio " : "", have_a ? a_rate : 0, have_a ? a_ch : 0,
            vo_open ? (vo.show == x11_show ? "x11" : "term") : "none", ao_open ? amode : "off");

    t0 = now_us();
    for (;;) {
        i64 now = now_us() - t0, clk; long q;
        if (ao_open) {
            for (;;) {
                long w, left;
                if (a_pend_off >= a_pend_n) {
                    int n; if (a_eof) break;
                    n = asrc_next(&as); if (n <= 0) { a_eof = 1; break; }
                    a_pend_n = n; a_pend_off = 0;
                }
                left = a_pend_n - a_pend_off;
                if (a_down) { downmix(as.pcm + a_pend_off * a_ch, a_ch, (int)left, dm); w = ao.write(&ao, dm, left); }
                else w = ao.write(&ao, as.pcm + a_pend_off * a_ch, left);
                if (w < 0) { ao_open = 0; break; }
                if (w == 0) break;
                a_pend_off += w; a_written += w;
            }
        }
        if (ao_open && a_written > 0 && (q = ao.queued(&ao)) >= 0 && !(a_eof && a_pend_off >= a_pend_n && q == 0)) {
            i64 c = (i64)(a_written - q) * 1000000 / ao.rate, err; if (c < 0) c = 0;

            if (!audio_clock_live) wall_off = c - now;
            err = (c - now) - wall_off;
            if (err > 150000 || err < -150000) wall_off += err; else wall_off += err / 16;
            clk = now + wall_off; if (clk < last_clk) clk = last_clk;
            audio_clock_live = 1; last_clk = clk;
        } else if (ao_open && a_written == 0) { clk = 0; }
        else { clk = now + (audio_clock_live ? wall_off : 0); if (clk < last_clk) clk = last_clk; last_clk = clk; }

        if (g_quit || (vo_open && vo.events(&vo))) break;

        if (have_v) {
            for (;;) {
                if (!pend) {
                    i64 p; int eof;
                    if (vq_peek(&vq, &fr, &p, &eof)) { pend = 1; pend_pts = p; }
                    else { if (eof) have_v = 0; break; }
                }
                if (pend_pts > clk) break;
                if (clk - pend_pts > 120000) dropped++;
                else {
                    i64 ts = stats ? now_us() : 0, late = clk - pend_pts;
                    vo.show(&vo, &fr, csp); shown++;
                    if (stats) { i64 d = now_us() - ts; st_show_sum += d; if (d > st_show_max) st_show_max = d; if (late > st_late_max) st_late_max = late; if (late > 41708) st_late_n++; }
                }
                vq_pop(&vq); pend = 0;
            }
        }
        if (!have_v && !pend) {
            if (!ao_open || (a_eof && a_pend_off >= a_pend_n && ao.queued(&ao) <= 0)) break;
            if (!ao_open && !have_a) break;
        }
        {   i64 wait = 4000;
            if (pend && pend_pts > clk && pend_pts - clk < wait) wait = pend_pts - clk;
            if (wait < 500) wait = 500;
            sleep_us(wait);
        }
    }
    vq_stop(&vq);
    if (vo_open) vo.close(&vo);
    if (ao_open || ao.p) ao.close(&ao);
    if (stats) fprintf(stderr, "stats: show avg %.2f ms, max %.2f ms; lateness max %.1f ms; frames >1 frame late: %lld\n", shown ? st_show_sum / 1000.0 / shown : 0, st_show_max / 1000.0, st_late_max / 1000.0, st_late_n);
    fprintf(stderr, "shown %lld, dropped %lld frames, video errors %d, audio errors %d\n", shown, dropped, vs.errors, as.errors);
    if (vs.dec) m264_free(vs.dec);
    free(vs.pts);
    if (as.dec) maac_free(as.dec);
    if (have_mp4) mmp4_close(&mp);
    return 0;
}
