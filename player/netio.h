#ifndef NETIO_H
#define NETIO_H
#include <stddef.h>
#include <stdint.h>

typedef struct nio nio;
nio *nio_open_in(const char *spec, char *err, size_t err_size);
nio *nio_open_out(const char *spec, char *err, size_t err_size);
long nio_read(nio *n, void *buf, size_t size);
void nio_close(nio *n);
uint8_t *nio_slurp(const char *spec, size_t *size, char *err, size_t err_size);
#endif
