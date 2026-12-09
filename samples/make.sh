#!/bin/sh
# Draw the sample gallery. These pictures are not photographs.
# Re-run this script to rebuild samples/photos. The library database is not stored in git.
set -eu
cd "$(dirname "$0")"
out=photos
mkdir -p "$out"
convert() { magick "$@" 2>/dev/null || command convert "$@"; }

# Sunrise over a hill.
convert -size 960x640 xc:'#7ec8e3' \
  -fill '#f4d35e' -draw 'circle 700,150 700,40' \
  -fill '#2d6a4f' -draw 'polygon 0,640 0,420 280,300 520,460 960,340 960,640' \
  "$out/sunrise.png"

# Sailboat.
convert -size 960x640 xc:'#4ea8de' \
  -fill '#caf0f8' -draw 'rectangle 0,360 960,640' \
  -fill '#1d3557' -draw 'polygon 470,430 470,180 250,340' \
  -fill '#e9c46a' -draw 'polygon 480,430 480,220 690,360' \
  -fill '#6d4c41' -draw 'rectangle 455,420 495,470' \
  "$out/sailboat.png"

# House.
convert -size 960x640 xc:'#90e0ef' \
  -fill '#2a9d8f' -draw 'rectangle 0,400 960,640' \
  -fill '#f4a261' -draw 'polygon 180,400 480,160 780,400' \
  -fill '#e9c46a' -draw 'rectangle 260,400 700,620' \
  -fill '#264653' -draw 'rectangle 430,470 560,620' \
  -fill '#f1faee' -draw 'rectangle 300,450 380,530' \
  "$out/house.png"

# Red apple.
convert -size 960x640 xc:'#f8f9fa' \
  -fill '#e63946' -draw 'circle 480,360 480,160' \
  -fill '#2d6a4f' -draw 'polygon 470,200 500,80 540,190' \
  "$out/apple.png"

# Tree.
convert -size 960x640 xc:'#bde0fe' \
  -fill '#95d5b2' -draw 'rectangle 0,480 960,640' \
  -fill '#6f4e37' -draw 'rectangle 440,340 520,560' \
  -fill '#2d6a4f' -draw 'circle 480,300 480,120' \
  "$out/tree.png"

# Night moon.
convert -size 960x640 xc:'#1b263b' \
  -fill '#f8f9fa' -draw 'circle 680,160 680,70' \
  -fill '#1b263b' -draw 'circle 640,140 640,70' \
  -fill '#e9c46a' -draw 'circle 180,120 180,116' \
  -fill '#e9c46a' -draw 'circle 260,200 260,197' \
  -fill '#e9c46a' -draw 'circle 140,240 140,237' \
  "$out/moon.png"

# Flower.
convert -size 960x640 xc:'#fff3b0' \
  -fill '#fb8500' -draw 'circle 400,300 400,210' \
  -fill '#fb8500' -draw 'circle 560,300 560,210' \
  -fill '#fb8500' -draw 'circle 480,220 480,130' \
  -fill '#fb8500' -draw 'circle 480,380 480,290' \
  -fill '#ffb703' -draw 'circle 480,300 480,240' \
  -fill '#2d6a4f' -draw 'rectangle 468,380 492,620' \
  "$out/flower.png"

# Lighthouse.
convert -size 960x640 xc:'#8ecae6' \
  -fill '#219ebc' -draw 'rectangle 0,460 960,640' \
  -fill '#fefae0' -draw 'polygon 430,500 530,500 500,180 460,180' \
  -fill '#e63946' -draw 'rectangle 455,180 505,230' \
  -fill '#ffb703' -draw 'circle 480,150 480,130' \
  "$out/lighthouse.png"

# Sample receipt. The number is for text search, not a real document.
convert -size 960x640 xc:'#f8f4e8' \
  -fill '#1d3557' -gravity north -pointsize 42 -annotate +0+80 'Sample receipt' \
  -pointsize 64 -annotate +0+220 '1042' \
  -pointsize 28 -annotate +0+340 'Not a real purchase' \
  "$out/receipt-1042.png"
