#!/usr/bin/env bash
# Copy PPE outputs (mass, velocity, segmentation) to gpu3 local NVMe with 8 parallel rsyncs.
V=/project/data/vggsound/ppe; D=/tmp/shangjung/vggsound/ppe; T=/tmp/shangjung/copy_ppe; mkdir -p $D $T
for k in mass velocity segmentation; do
  mkdir -p $D/$k; ls $V/$k > $T/$k.all
  split -n l/8 -d $T/$k.all $T/$k.part.
  for p in $T/$k.part.*; do rsync -a -r --files-from=$p $V/$k/ $D/$k/ & done; wait
  echo "[$(date +%T)] $k copied: $(ls $D/$k | wc -l) / $(wc -l < $T/$k.all)"
done
# second pass catches anything a NAS glitch made rsync skip
for k in mass velocity segmentation; do rsync -a $V/$k/ $D/$k/ || echo "rsync pass 2 $k rc=$?"; done
echo "COPY_PPE_DONE $(date)"
