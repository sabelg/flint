#!/bin/bash
# enc.sh hd|sd|std NAME FIRST COUNT
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
case $1 in hd) S=1920:1896; A="-c:v libsvtav1 -preset 5 -crf ${Q:-36} -g 30 -svtav1-params tune=0:film-grain=0";; sd) S=1280:1264; A="-c:v libsvtav1 -preset 5 -crf ${Q:-37} -g 30 -svtav1-params tune=0";; std) S=1280:1264; A="-c:v libx264 -preset slow -crf ${Q:-25} -profile:v high -g 30 -bf 2 -x264-params aq-mode=3:aq-strength=0.8";; esac
nice -n 12 $FF -v error -y -framerate 30 -start_number $3 -i bikepack/%04d.jpg -frames:v $4 -vf "scale=$S:in_range=full:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p" $A -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -movflags +faststart enc/$2.mp4; ls -l enc/$2.mp4
