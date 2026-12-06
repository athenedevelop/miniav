#!/bin/sh
set -e
CC=${CC:-cc}
make --no-print-directory -f Makefile.host CC="$CC" all
if [ ! -f src/m264.c ]; then
  echo "NOTE: src/m264.c missing. m264_to_yuv and m264play not built"
fi
