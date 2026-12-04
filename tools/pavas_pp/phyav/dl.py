import csv
from huggingface_hub import snapshot_download
g=[r['gid'] for r in csv.DictReader(open('groups.tsv'),delimiter='\t')]
pats=[f'{p}/{x}_*' for x in g for p in ('videos_gt_silent_part_0','videos_gt_silent_part_1','audio_gt_part_0','audio_gt_part_1')]
snapshot_download('imxtx/PhyAV-Sound-11K',repo_type='dataset',allow_patterns=pats,local_dir='data',max_workers=8)
print('done')
