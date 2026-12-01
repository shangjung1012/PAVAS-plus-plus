#!/usr/bin/env bash
V=/project/data/vggsound; D=/tmp/shangjung/vggsound
mkdir -p $D/clip_patches
for i in 1 2 3; do
  rsync -a $V/mmaudio_cache $D/ && rsync -a $V/clip_patches/val $V/clip_patches/test $D/clip_patches/ && rsync -a $V/av_benchmark_cache $D/ && break
  sleep 300
done
rsync -a --dry-run --itemize-changes $V/mmaudio_cache $V/av_benchmark_cache $D/ | head; rsync -a -n -i $V/clip_patches/val $V/clip_patches/test $D/clip_patches/ | head
echo COPY_DONE $(date)
