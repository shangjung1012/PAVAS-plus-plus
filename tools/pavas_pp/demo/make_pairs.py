# Mux the picked PhyAV pairs: every version's audio onto both silent source videos, cut to the real clip length,
# raw levels (no normalisation). Writes out/<files> and out/pairs.json for the page.
import json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D = Path(__file__).parent
VID = D.parent / 'phyav' / 'prep' / 'video'
OUT = D / 'out'; OUT.mkdir(exist_ok=True)
NOTES = {  # gid suffix: (title, a, b)
    'g062': ('塑膠垃圾桶落地', '輕輕放開', '用力丟'),
    'g013': ('書落到桌上', '輕輕放下', '從 10 cm 落下'),
    'g008': ('瓶子落地', '從 10 cm 落下', '輕輕放下'),
    'g063': ('東西丟進水槽', '輕輕丟', '用力丟'),
    'g068': ('打水球', '輕拍', '用力打'),
    'g003': ('東西落到桌上', '一張 A4 紙', '一本厚書'),
    'g041': ('面紙包丟到桌上', '空的', '滿的'),
    'g002': ('紙箱從 30 cm 落下', '小紙箱', '大紙箱'),
}
FACT = {'velocity': '力道', 'mass': '重量', 'size': '大小'}
VERS = [('GT', '原聲'), ('MMAudio', 'MMAudio'), ('PAVAS', 'PAVAS'), ('PAVAS++', 'PAVAS++ 自動'), ('knob', '旋鈕 v10'), ('knob11', '旋鈕 v11')]
picks = json.load(open(D / 'demo_pairs' / 'picks.json'))
groups = {l.split('\t')[0]: l.rstrip('\n').split('\t') for l in open(D.parent / 'phyav' / 'groups.tsv')}
jobs, out = [], []
for p in picks:
    g = p['gid'][-4:]
    title, la, lb = NOTES[g]
    item = dict(gid=p['gid'], title=title, factor=FACT[groups[p['gid']][1]], side={'a': la, 'b': lb},
                strong='a' if g == 'g008' else 'b', n=p['n'], versions=[])
    for key, name in VERS:
        files = {}
        for side in 'ab':
            cid, dur = p[side], p[f'dur_{side}']
            aud = next(D / 'demo_pairs' / f'{key}__{cid}{e}' for e in ('.flac', '.wav') if (D / 'demo_pairs' / f'{key}__{cid}{e}').exists())
            f = f'pa_{g}_{side}_{key.replace("+", "p")}.mp4'
            files[side] = f
            jobs.append(['ffmpeg', '-y', '-v', 'error', '-i', str(VID / f'{cid}.mp4'), '-i', str(aud), '-t', f'{dur:.3f}',
                         '-map', '0:v:0', '-map', '1:a:0', '-vf', 'scale=-2:240', '-c:v', 'libx264', '-crf', '30',
                         '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart', str(OUT / f)])
        pa, pb = p['peak'][key]
        item['versions'].append(dict(key=key, name=name, files=files, pair=pb - pa, group=p['group'][key]))
    out.append(item)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda c: subprocess.run(c, check=True), jobs))
(OUT / 'pairs.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(len(jobs), 'videos')
