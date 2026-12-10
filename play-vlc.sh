#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
    printf 'Usage: %s <input.mp4>\n' "$0" >&2
    exit 2
fi

input=$1
if [[ ! -r "$input" || ! -f "$input" ]]; then
    printf 'Error: not a readable file: %s\n' "$input" >&2
    exit 1
fi
if ! command -v vlc >/dev/null 2>&1; then
    printf 'Error: VLC command not found: vlc\n' >&2
    exit 127
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
decoder="$script_dir/build/mp4_to_raw"
if [[ ! -x "$decoder" ]]; then
    printf 'Error: %s is missing; run ./build.sh first\n' "$decoder" >&2
    exit 127
fi

metadata=$("$decoder" probe "$input")
read -r width height fps sample_rate channels <<<"$metadata"
if [[ ! "$width" =~ ^[0-9]+$ || ! "$height" =~ ^[0-9]+$ ||
      ! "$fps" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    printf 'Error: could not read supported video parameters from %s\n' "$input" >&2
    exit 1
fi

vlc_fps=$(awk -v f="$fps" 'BEGIN {
    n = int(f * 1001 + 0.5)
    if (n % 1000 == 0 && n / 1001 - f < 1e-6 && f - n / 1001 < 1e-6) { printf "%d/1001", n; exit }
    printf "%d/1000", int(f * 1000 + 0.5)
}')

tmp=$(mktemp -d)
audio_pipe=$tmp/audio.pcm
if ((sample_rate > 0 && channels > 0)); then
    mkfifo "$audio_pipe"
fi

audio_pid=
cleanup() {
    [[ -z "$audio_pid" ]] || kill "$audio_pid" 2>/dev/null || true
    rm -f "$audio_pipe"
    rmdir "$tmp"
}
trap cleanup EXIT

vlc_args=(
    --no-one-instance
    --play-and-exit
    --demux=rawvid
    "--rawvid-width=$width"
    "--rawvid-height=$height"
    "--rawvid-fps=$vlc_fps"
    --rawvid-chroma=I420
)
if ((sample_rate > 0 && channels > 0)); then
    "$decoder" audio "$input" "$audio_pipe" &
    audio_pid=$!
    vlc_args+=(
        "--rawaud-samplerate=$sample_rate"
        "--rawaud-channels=$channels"
        --rawaud-fourcc=s16l
        "--input-slave=file/rawaud://$audio_pipe"
    )
fi

printf 'Playing %s (%sx%s @ %s fps)\n' "$input" "$width" "$height" "$fps" >&2
"$decoder" video "$input" - | vlc "${vlc_args[@]}" -
if [[ -n "$audio_pid" ]]; then
    wait "$audio_pid"
    audio_pid=
fi
