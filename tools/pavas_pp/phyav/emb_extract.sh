#!/bin/bash
# Audio embeddings (PANN, VGGish, PaSST, LAION-CLAP, MS-CLAP via av-benchmark) of PhyAV sources, raw and
# loudness-normalised (every clip set to -25 dBFS RMS over its real duration, so only level-free structure
# and timbre remain).   GPU=<id> SRCS="name=dir ..." bash emb_extract.sh
set -u
source /home_nfs/shangjung/env.sh >/dev/null 2>&1; conda activate pavas
export CUDA_VISIBLE_DEVICES=${GPU:?} NUMBA_CACHE_DIR=/tmp/shangjung/numba_cache OMP_NUM_THREADS=4
G=/tmp/shangjung/phyav; W=$G/emb; mkdir -p $W/norm $W/raw
for s in ${SRCS:?}; do n=${s%%=*}; d=${s#*=}
  [ -f $W/raw/$n/passt_features_embed.pth ] && [ -f $W/norm/$n/passt_features_embed.pth ] && { echo "$n: done"; continue; }
  python - "$d" "$W/wav_norm/$n" <<'PY'
import csv, sys, numpy as np, soundfile as sf
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for r in csv.DictReader(open('/tmp/shangjung/phyav/pa-meta.tsv'), delimiter='\t'):
    p = next((src / f"{r['id']}{e}" for e in ('.flac', '.wav') if (src / f"{r['id']}{e}").exists()), None)
    if p is None or (out / f"{r['id']}.wav").exists(): continue
    y, sr = sf.read(p, dtype='float32'); y = y.mean(1) if y.ndim > 1 else y
    rms = np.sqrt((y[:int(min(8, float(r['dur'])) * sr)] ** 2).mean() + 1e-12)
    sf.write(out / f"{r['id']}.wav", y * (10 ** (-25 / 20) / rms), sr, subtype='FLOAT')
PY
  cd /project/shangjung/av-benchmark
  for k in raw norm; do a=$d; [ $k = norm ] && a=$W/wav_norm/$n
    python -c "
from pathlib import Path
from av_bench.extract import extract
extract(audio_path=Path('$a'), output_path=Path('$W/$k/$n'), device='cuda', batch_size=${BS:-32}, num_workers=8, audio_length=8.0, skip_video_related=True)
" > $W/log_${k}_$n.txt 2>&1 && echo "$n $k: ok" || echo "$n $k: FAILED"
  done
  cd $G
done
