#!/bin/sh
set -e; T=$(mktemp -d)
gcc -std=c99 -O2 tests/cabac_core.c src/cabac.c src/cabac_tables.c -o $T/cabac_core
$T/cabac_core
gcc -std=c99 -O2 tests/audio_mix_test.c -o $T/audio_mix_test
$T/audio_mix_test
gcc -std=c99 -O2 tests/yuv_test.c -o $T/yuv_test
$T/yuv_test >/dev/null
gcc -std=c99 -O2 -Iinclude tests/m264_color_test.c src/m264.c src/cabac.c src/cabac_tables.c -o $T/m264_color_test
ffmpeg -v error -y -f lavfi -i color=c=black:s=176x144:r=1 -frames:v 1 -c:v libx264 -pix_fmt yuv420p -x264-params 'fullrange=on:colormatrix=bt709' -f h264 $T/color709.h264
$T/m264_color_test $T/color709.h264 1 1
ffmpeg -v error -y -f lavfi -i color=c=black:s=176x144:r=1 -frames:v 1 -c:v libx264 -pix_fmt yuv420p -x264-params 'fullrange=off:colormatrix=smpte170m' -f h264 $T/color601.h264
$T/m264_color_test $T/color601.h264 0 0
gcc -std=c99 -O2 -Iinclude tests/mmp4_color_test.c src/mmp4.c -o $T/mmp4_color_test
ffmpeg -v error -y -f lavfi -i color=c=black:s=176x144:r=1 -frames:v 1 -c:v libx264 -pix_fmt yuv420p -color_range pc -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +write_colr $T/color709.mp4
$T/mmp4_color_test $T/color709.mp4 1 1
v(){ n=$1; size=$2; src=$3; xa=$4; prof=${5:-baseline}; W=${size%x*}; H=${size#*x}
  ffmpeg -v error -y -f lavfi -i "$src" -s $size -t 3 -c:v libx264 -profile:v $prof -pix_fmt yuv420p -x264-params "$xa" $T/$n.h264
  ffmpeg -v error -y -i $T/$n.h264 -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $T/$n.ref
  build/m264_to_yuv $T/$n.h264 > $T/$n.out 2>/dev/null; printf "%-8s " $n; python3 tests/cmp_yuv.py $T/$n.out $T/$n.ref $W $H; }
v intra 176x144 testsrc=rate=15 keyint=1
ffmpeg -v error -skip_loop_filter all -y -i $T/intra.h264 -f rawvideo -pix_fmt yuv420p $T/intra.nofilter.ref
build/m264_to_yuv -skiploopfilter $T/intra.h264 > $T/intra.nofilter.out 2>/dev/null
cmp $T/intra.nofilter.out $T/intra.nofilter.ref
v p_ref4 176x144 testsrc2=rate=15 keyint=30:ref=4
v crop 170x130 testsrc2=rate=15 keyint=30
ffmpeg -v error -apply_cropping 0 -y -i $T/crop.h264 -f rawvideo -pix_fmt yuv420p $T/crop.uncropped.ref
build/m264_to_yuv -ignorecrop $T/crop.h264 > $T/crop.uncropped.out 2>/dev/null
cmp $T/crop.uncropped.out $T/crop.uncropped.ref
v slices 176x144 testsrc2=rate=15 keyint=30:slices=4
v main 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=0:no-8x8dct=1:weightp=0 main
v hi_i8 176x144 testsrc=rate=15 keyint=1:cabac=0:bframes=0:weightp=0:8x8dct=1 high
v hi_p8 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=0:weightp=0:8x8dct=1:ref=4:subme=7 high
v hi_cqm 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=0:weightp=0:8x8dct=1:cqm=jvt high
v hi_weight 176x144 "color=c=red:size=176x144:rate=15,fade=t=in:st=0:d=2" keyint=30:cabac=0:bframes=0:weightp=2:ref=4:8x8dct=1 high
ffmpeg -v error -y -f lavfi -i testsrc2=size=176x144:rate=15 -frames:v 2 -c:v libx264 -profile:v high -pix_fmt yuv420p -x264-params 'cabac=0:bframes=0:8x8dct=1' $T/mp4.mp4
build/m264play -v none -a none -skiploopfilter $T/mp4.mp4 >/dev/null 2>&1
build/mp4_to_raw probe $T/mp4.mp4 >$T/mp4.info
grep -q '^176 144 15\.000000000 0 0$' $T/mp4.info
build/mp4_to_raw video $T/mp4.mp4 $T/mp4.raw
ffmpeg -v error -y -i $T/mp4.mp4 -frames:v 2 -f rawvideo -pix_fmt yuv420p $T/mp4.ref
cmp $T/mp4.raw $T/mp4.ref
ffmpeg -v error -y -f lavfi -i testsrc2=size=176x144:rate=15 -f lavfi -i sine=sample_rate=44100 -frames:v 2 -c:v libx264 -profile:v high -pix_fmt yuv420p -x264-params 'cabac=0:bframes=0:8x8dct=1' -c:a aac -shortest $T/mp4_av.mp4
build/mp4_to_raw probe $T/mp4_av.mp4 >$T/mp4_av.info
grep -q '^176 144 15\.000000000 44100 1$' $T/mp4_av.info
build/mp4_to_raw audio $T/mp4_av.mp4 $T/mp4_av.pcm
test -s $T/mp4_av.pcm
v c_intra 176x144 testsrc=rate=15 keyint=1:bframes=0:8x8dct=0 main
v c_i8 176x144 testsrc=rate=15 keyint=1:bframes=0:8x8dct=1 high
v c_p 176x144 testsrc2=rate=15 keyint=30:bframes=0:8x8dct=0:ref=3 main
v cv_b_sp 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=3:b-pyramid=none:weightb=0:direct=spatial:ref=3 main
v cv_b_tmp 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=3:b-pyramid=none:weightb=0:direct=temporal:ref=3 main
v cv_b_wb 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=3:weightb=1:8x8dct=0 main
v cv_b_hi 176x144 testsrc2=rate=15 keyint=30:cabac=0:bframes=3:8x8dct=1 high
v cb_sp 176x144 testsrc2=rate=15 keyint=30:bframes=3:b-pyramid=none:weightb=0:direct=spatial:ref=3 main
v cb_tmp 176x144 testsrc2=rate=15 keyint=30:bframes=3:b-pyramid=none:weightb=0:direct=temporal:ref=3 main
v cb_wb 176x144 testsrc2=rate=15 keyint=30:bframes=3:weightb=1:8x8dct=0 main
v cb_hi 176x144 testsrc2=rate=15 keyint=30:bframes=3:8x8dct=1 high
v cb_pyr 176x144 testsrc2=rate=15 keyint=60:bframes=5:b-pyramid=normal:ref=4:8x8dct=1 high
v cb_slices 176x144 testsrc2=rate=15 keyint=30:bframes=3:slices=4:8x8dct=1 high
v cb_crop 170x130 testsrc2=rate=15 keyint=30:bframes=3 high
v cb_cqm 352x288 testsrc2=rate=15 keyint=30:bframes=3:cqm=jvt:8x8dct=1 high
v cb_wp 352x288 "color=c=red:size=352x288:rate=15,fade=t=in:st=0:d=2" keyint=30:bframes=3:weightp=2:weightb=1:ref=4 high
mb(){ n=$1; xa=$2
  ffmpeg -v error -y -f lavfi -i testsrc2=size=320x240:rate=25 -t 3 -c:v libx264 -profile:v high -pix_fmt yuv420p -x264-params "$xa" $T/$n.mp4
  ffmpeg -v error -y -i $T/$n.mp4 -fps_mode passthrough -f rawvideo -pix_fmt yuv420p $T/$n.mref
  build/mp4_to_raw video $T/$n.mp4 $T/$n.mraw; cmp $T/$n.mraw $T/$n.mref; build/m264play -v none -a none $T/$n.mp4 >/dev/null 2>&1; printf "%-8s mp4 B-frames IDENTICAL\n" $n; }
mb mp4_cb bframes=3:8x8dct=1:ref=3
mb mp4_cv cabac=0:bframes=3:8x8dct=1
mb mp4_pyr bframes=5:b-pyramid=normal:ref=4
a(){ n=$1; lay=$2; shift 2; ffmpeg -v error -y -f lavfi -i "anoisesrc=d=3:c=pink:r=44100:seed=1,aformat=channel_layouts=$lay" -c:a aac -b:a 128k $T/$n.aac
  ffmpeg -v error -y -i $T/$n.aac -f s16le $T/$n.ref; build/maac_to_pcm $T/$n.aac > $T/$n.out 2>/dev/null; printf "%-8s " $n; python3 tests/cmp_pcm.py $T/$n.out $T/$n.ref; }
a mono mono; a stereo stereo; a six 5.1
