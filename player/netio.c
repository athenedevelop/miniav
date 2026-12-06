#define _POSIX_C_SOURCE 200809L
#include "netio.h"
#include <arpa/inet.h>
#include <netdb.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <errno.h>

struct nio { int fd; FILE *f; int close_fd; };

static int tcp_parse(const char *s, char *host, size_t hs, char *port, size_t ps) {
    const char *p = strstr(s, "://");
    const char *c;
    if (!p) p = s; else p += 3;
    c = strrchr(p, ':');
    if (!c) return -1;
    if ((size_t)(c-p) >= hs || strlen(c+1) >= ps) return -1;
    memcpy(host,p,(size_t)(c-p)); host[c-p]=0; strcpy(port,c+1);
    return 0;
}

static int tcp_connect(const char *spec) {
    char host[256], port[32]; struct addrinfo hints, *a, *it;
    int fd;
    if (tcp_parse(spec,host,sizeof host,port,sizeof port)) return -1;
    memset(&hints,0,sizeof hints); hints.ai_socktype=SOCK_STREAM;
    if (getaddrinfo(host,port,&hints,&a)) return -1;
    fd=-1;
    for (it = a; it; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, it->ai_addr, it->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(a); return fd;
}

static int tcp_accept(const char *spec) {
    char port[32];
    const char *p = strstr(spec, "://");
    int fd, one = 1;
    struct addrinfo hints, *a, *it;
    p = p ? p + 3 : spec;
    if (strlen(p) >= sizeof port) return -1;
    strcpy(port, p);
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    if (getaddrinfo(NULL, port, &hints, &a)) return -1;
    fd = -1;
    for (it = a; it; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(fd, it->ai_addr, it->ai_addrlen) == 0 && listen(fd, 1) == 0) break;
        close(fd);
        fd = -1;
    }
    if (fd >= 0) {
        int client = accept(fd, NULL, NULL);
        close(fd);
        fd = client;
    }
    freeaddrinfo(a);
    return fd;
}

static nio *nio_new_fd(int fd) { nio *n=(nio*)calloc(1,sizeof *n); if(!n){close(fd);return 0;}n->fd=fd;n->close_fd=1;return n; }

nio *nio_open_in(const char *spec,char *err,size_t es) {
    nio *n;
    if(!spec||!*spec){snprintf(err,es,"empty input");return 0;}
    if(!strcmp(spec,"-")) {n=(nio*)calloc(1,sizeof*n);if(n)n->fd=STDIN_FILENO;return n;}
    if(strncmp(spec,"tcp://",6)==0){int fd=tcp_connect(spec);if(fd<0){snprintf(err,es,"cannot connect %s",spec);return 0;}return nio_new_fd(fd);}
    if(strncmp(spec,"tcp-listen://",13)==0){int fd=tcp_accept(spec);if(fd<0){snprintf(err,es,"cannot listen %s",spec);return 0;}return nio_new_fd(fd);}
    if(strncmp(spec,"udp://",6)==0){
        char port[32]; int fd, one = 1; struct sockaddr_in a;
        const char*p=strstr(spec,"://")+3;snprintf(port,sizeof port,"%s",p);
        fd=socket(AF_INET,SOCK_DGRAM,0);memset(&a,0,sizeof a);a.sin_family=AF_INET;a.sin_addr.s_addr=htonl(INADDR_ANY);a.sin_port=htons((unsigned short)atoi(port));
        setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one);
        if(bind(fd,(struct sockaddr*)&a,sizeof a)<0){close(fd);snprintf(err,es,"cannot bind UDP port %s",port);return 0;}
        return nio_new_fd(fd);
    }
    n=(nio*)calloc(1,sizeof*n);if(!n)return 0;
    n->f=fopen(spec,"rb");if(!n->f){free(n);snprintf(err,es,"cannot open %s",spec);return 0;}n->fd=fileno(n->f);return n;
}

long nio_read(nio *n, void *buf, size_t size) {
    if (!n) return -1;
    if (n->f) {
        size_t got = fread(buf, 1, size, n->f);
        return got || feof(n->f) ? (long)got : -1;
    }
    for (;;) {
        ssize_t got = read(n->fd, buf, size);
        if (got < 0 && errno == EINTR) continue;
        return got < 0 ? -1 : (long)got;
    }
}
void nio_close(nio*n){if(!n)return;if(n->f)fclose(n->f);else if(n->close_fd)close(n->fd);free(n);}

static uint8_t *http_slurp(const char *spec, size_t *out, char *err, size_t es) {
    const char *p = spec + 7, *slash;
    char host[256], port[32] = "80", path[1024], req[1400], buf[4096];
    char tcp[300];
    uint8_t *data = 0, *q;
    size_t cap = 0, len = 0, n, host_len;
    int fd;
    slash = strchr(p, '/');
    host_len = slash ? (size_t)(slash - p) : strlen(p);
    if (host_len >= sizeof host) { snprintf(err, es, "host too long"); return 0; }
    memcpy(host, p, host_len); host[host_len] = 0;
    if (slash) snprintf(path, sizeof path, "%s", slash); else strcpy(path, "/");
    {
        char *colon = strrchr(host, ':');
        if (colon) { snprintf(port, sizeof port, "%s", colon + 1); *colon = 0; }
    }
    snprintf(req, sizeof req, "GET %s HTTP/1.0\r\nHost: %s\r\nConnection: close\r\n\r\n", path, host);
    snprintf(tcp, sizeof tcp, "tcp://%s:%s", host, port);
    fd = tcp_connect(tcp);
    if (fd < 0) { snprintf(err, es, "cannot connect HTTP host"); return 0; }
    send(fd, req, strlen(req), 0);
    while ((n = recv(fd, buf, sizeof buf, 0)) > 0) {
        if (len + n > cap) {
            cap = cap ? cap * 2 : 8192;
            while (cap < len + n) cap *= 2;
            q = (uint8_t *)realloc(data, cap);
            if (!q) { close(fd); free(data); snprintf(err, es, "out of memory"); return 0; }
            data = q;
        }
        memcpy(data + len, buf, n); len += n;
    }
    close(fd);
    if (len < 4 || memcmp(data, "HTTP", 4)) { free(data); snprintf(err, es, "invalid HTTP response"); return 0; }
    for (q = data; q + 4 <= data + len; q++) {
        if (q[0] == '\r' && q[1] == '\n' && q[2] == '\r' && q[3] == '\n') {
            size_t body = len - (size_t)(q + 4 - data);
            memmove(data, q + 4, body); *out = body; return data;
        }
    }
    free(data); snprintf(err, es, "HTTP response has no header terminator"); return 0;
}

uint8_t *nio_slurp(const char *spec, size_t *out, char *err, size_t es) {
    nio *n;
    uint8_t *data = 0;
    size_t cap = 0, len = 0;
    if (strncmp(spec, "http://", 7) == 0) return http_slurp(spec, out, err, es);
    n = nio_open_in(spec, err, es);
    if (!n) return 0;
    for (;;) {
        long got;
        if (len == cap) {
            size_t next = cap ? cap * 2 : 65536;
            uint8_t *p;
            if (next < cap) { nio_close(n); free(data); snprintf(err, es, "input too large"); return 0; }
            p = (uint8_t *)realloc(data, next);
            if (!p) { nio_close(n); free(data); snprintf(err, es, "out of memory"); return 0; }
            data = p;
            cap = next;
        }
        got = nio_read(n, data + len, cap - len);
        if (got < 0) { nio_close(n); free(data); snprintf(err, es, "input read failed"); return 0; }
        if (got == 0) break;
        len += (size_t)got;
    }
    nio_close(n);
    if (!len) { free(data); snprintf(err, es, "empty input"); return 0; }
    *out = len;
    return data;
}
