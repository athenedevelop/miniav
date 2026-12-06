# miniav

(WIP, pre-alpha) monorepo for m264, maac, and mmp4: small, simple, public domain (CC0) and easily portable decoder and demuxer libraries.

More decoder settings, profiles, and additional H.264 and AAC features are planned. The project is still in pre-alpha, these features are not all available yet.

## Build

The decoder and demuxer libraries are written in C99. The build script accepts a C compiler through `CC`:

```sh
./build.sh
```

For Clang, run `CC=clang ./build.sh`.

The executables are created in `build/`.
The host build reuses shared object files and only recompiles changed sources, changing `CC` also triggers a rebuild.

The libraries avoid operating-system APIs. The player and network input use POSIX/Linux facilities and are not currently portable to every platform. Only Linux builds are tested.

## Libraries

- **m264** decodes progressive, 8-bit, 4:2:0 H.264.
- **maac** decodes AAC-LC.
- **mmp4** demuxes non-fragmented MP4 files containing AVC video and AAC audio.

The libraries can be used separately. `m264play` combines them in a small player.

## Tools

- `m264_to_yuv input.h264` writes decoded I420 video to stdout.
- `maac_to_pcm input.aac` writes decoded interleaved signed 16-bit PCM to stdout.
- `mmp4_demux info input.mp4` lists supported tracks. The `video` and `audio` commands extract H.264 and AAC tracks.
- `mp4_to_raw probe input.mp4` prints stream parameters; its `video` and `audio` commands decode to I420 and PCM.
- `m264play input` plays MP4, Annex-B H.264, or ADTS AAC. Run `m264play -h` for options.

File input is supported throughout. The player also accepts standard input, TCP, and plain HTTP input.

## Tests

Run `./tests/run.sh` after building. The tests cover H.264 color metadata, AAC stereo downmix, and exact Wii RGB565 conversion alongside the decoder suites. The reference tests require FFmpeg and Python 3. The PCM comparison uses NumPy.

## License

The project is dedicated to the public domain under CC0 1.0. See [LICENSE](LICENSE).
