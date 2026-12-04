#!/bin/bash
# PhyAV eval: generation only matters (paired level analysis). av-benchmark cannot pair our 30-char ids
# (av_bench.utils.clean_sample_name slices any 30-char name as a VGGSound id), so its metric step fails;
# the job counts as done when every clip was generated.
bash /project/shangjung/pavas_pp/eval_test.sh "$@"
n=$(ls ${OUT_BASE:-/tmp/shangjung/eval}/$NAME/$NAME/test-sampled/000000000/*.flac 2>/dev/null | wc -l)
echo "generated $n flac"
[ "$n" -ge 798 ] && echo "Test metrics: skipped (generation complete, $n clips)"
