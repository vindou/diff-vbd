#!/bin/sh
# side.sh LEFT.mp4 RIGHT.mp4 "left label" "right label" OUT_STEM : labelled side-by-side, real time and 4x slow motion
FF=~/nedo-runs/viz/env/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
printf "%s" "$3" > "$5.left.txt"; printf "%s" "$4" > "$5.right.txt"; printf "4x slow motion" > "$5.slow.txt"
$FF -y -loglevel error -i "$1" -i "$2" -filter_complex \
 "[0:v]drawtext=fontfile=$FONT:textfile=$5.left.txt:fontsize=56:fontcolor=0x222222:x=(w-text_w)/2:y=60[a];[1:v]drawtext=fontfile=$FONT:textfile=$5.right.txt:fontsize=56:fontcolor=0x222222:x=(w-text_w)/2:y=60[b];[a][b]hstack=inputs=2[s]" \
 -map "[s]" -c:v libx264 -pix_fmt yuv420p "$5.mp4" &&
$FF -y -loglevel error -i "$5.mp4" -vf "setpts=4*PTS,drawtext=fontfile=$FONT:textfile=$5.slow.txt:fontsize=40:fontcolor=0x777777:x=w-text_w-40:y=h-text_h-40" -r 30 -c:v libx264 -pix_fmt yuv420p "$5_slow4x.mp4" && echo "LABELLED $5"
