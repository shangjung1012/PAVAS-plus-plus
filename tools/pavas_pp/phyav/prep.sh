#!/bin/bash
# $1 = silent mp4 path; muxes GT wav, pads (clone last frame / silence) or trims to 8 s, 360p 30 fps.
v=$1; stem=$(basename $v .mp4); part=$(basename $(dirname $v) | sed 's/videos_gt_silent_//')
a=data/audio_gt_$part/$stem.wav; o=prep/video/pa_$stem.mp4
[ -s $o ] && exit 0
ffmpeg -nostdin -v error -y -i $v -i $a -filter_complex "[0:v]scale=-2:360,fps=30,tpad=stop_mode=clone:stop_duration=8[v];[1:a]aresample=44100,apad[a]" \
  -map "[v]" -map "[a]" -t 8 -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 192k $o
d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $v); echo -e "pa_$stem\t$d" >> prep/dur_$$.txt
