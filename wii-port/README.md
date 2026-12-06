# Wii player

This devkitPro/libogc homebrew loads `sd:/video.mp4`, demuxes it with mmp4, decodes H.264 with m264, and sends AAC-LC audio to ASND.

The Makefile uses the miniav source tree in the parent directory. Override `MINIAV_ROOT` if it is somewhere else:

```sh
make MINIAV_ROOT=/path/to/m264-maac
```

Build both Wii variants from the repository root with devkitPro's toolchain:

```sh
export DEVKITPRO=/opt/devkitpro
export DEVKITPPC="$DEVKITPRO/devkitPPC"
export PATH="$DEVKITPPC/bin:$DEVKITPRO/tools/bin:$PATH"

make -C tmp clean
make -C tmp
make -C tmp DEBUG=1 clean
make -C tmp DEBUG=1
```

`make -C tmp` creates `tmp/wii-player.dol` (release); `make -C tmp DEBUG=1` creates `tmp/wii-player-debug.dol` with the on-screen timing overlay. Each `clean` removes only that variant, so clean and rebuild both when you want to ensure neither DOL is stale.

Build the host tools and run their tests from the repository root with:

```sh
./build.sh
./tests/run.sh
```

