# Build cf_dist10/phyav.html from phyav.tpl.html: scatter of per-group deltas, summary table, pair cards.
#   python build_phyav.py <cf_dist dir>
import json, re, shutil, sys
from pathlib import Path
import numpy as np
D = Path(__file__).parent
dist = Path(sys.argv[1])
res = json.load(open(D / 'pair_level_knob.json'))
res['PP11_knob'] = json.load(open(D / 'pair_level_v11.json'))['PP11_knob']
strong_a = {'m01_c03_t08_s02_g008'}
gt = res['GT']['groups']
flip = lambda gid, x: -x if gid in strong_a else x
X = lambda v: 60 + (v + 10) * 470 / 45
Y = lambda v: 300 - (v + 10) * 270 / 45
p = ['<svg viewBox="0 0 560 350" role="img" aria-label="每組真實差距對生成差距的散佈圖" class="scatter">']
for v in (-10, 0, 10, 20, 30):
    p.append(f'<line x1="60" x2="530" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/><text x="52" y="{Y(v)+4:.1f}" class="tick" text-anchor="end">{v:+d}</text>')
    p.append(f'<line y1="30" y2="300" x1="{X(v):.1f}" x2="{X(v):.1f}" class="grid"/><text y="318" x="{X(v):.1f}" class="tick" text-anchor="middle">{v:+d}</text>')
p.append(f'<line x1="{X(-10):.1f}" y1="{Y(-10):.1f}" x2="{X(35):.1f}" y2="{Y(35):.1f}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>')
p.append('<text x="295" y="342" class="axis" text-anchor="middle">真實錄音的差距 (dB)</text>'
         '<text x="14" y="165" class="axis" text-anchor="middle" transform="rotate(-90 14 165)">生成聲音的差距 (dB)</text>')
for run, color in (('MMAudio', 'var(--line-strong)'), ('PP11_knob', 'var(--accent)')):
    for gid, g in gt.items():
        x, y = flip(gid, g['peak']), flip(gid, res[run]['groups'][gid]['peak'])
        p.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5" fill="{color}" fill-opacity=".85"><title>{gid[-4:]}: 真實 {x:+.1f} dB, 生成 {y:+.1f} dB</title></circle>')
p.append('</svg>')
floor = lambda n: float(np.mean([abs(g['floor']) for g in res[n]['groups'].values() if 'floor' in g]))
rows = []
for n, label in [('GT', '真實錄音'), ('MMAudio', 'MMAudio'), ('PAVAS', 'PAVAS'), ('PAVAS++', 'PAVAS++ 自動'),
                 ('MM_gain_s4', 'MMAudio 直接放大 ×4'), ('PP_s4w1', 'PAVAS++ v10 旋鈕'), ('PP11_knob', 'PAVAS++ v11 旋鈕')]:
    s = res[n]['summary']['peak']
    cells = ['—'] * 4 if n == 'GT' else [f'{s["sign_agree"]}/{s["n_sig"]}', f'{s["r"]:.2f}', f'{s["slope"]:.2f}', f'{s["abs_err"]:.1f} dB']
    c = res[n]['summary']['contrast']
    cells += ['—'] if n == 'GT' else [f'{c["sign_agree"]}/{c["n_sig"]} · {c["slope"]:.2f}']
    rows.append(f'<tr{" class=\"hl\"" if n == "PP11_knob" else ""}><td>{label}</td>' + ''.join(f'<td class="n">{c}</td>' for c in cells) + f'<td class="n">{floor(n):.1f} dB</td></tr>')
tpl10 = open(D.parent / 'compare_page_v10.tpl.html').read()
style = re.search(r'<link[^>]*>\s*<style>.*?</style>', tpl10, re.S).group(0)
pairs = json.load(open(D / 'out' / 'pairs.json'))
html = (open(D / 'phyav.tpl.html').read().replace('__STYLE__', style).replace('__SCATTER__', '\n'.join(p))
        .replace('__ROWS__', '\n'.join(rows)).replace('__DATA__', json.dumps(pairs, ensure_ascii=False)))
(dist / 'pairs').mkdir(exist_ok=True)
for c in pairs:
    for v in c['versions']:
        for f in v['files'].values():
            shutil.copy(D / 'out' / f, dist / 'pairs')
(dist / 'phyav.html').write_text('<!doctype html>\n<html lang="zh-Hant">\n<meta charset="utf-8">\n'
                                 '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                                 '<meta name="robots" content="noindex, nofollow">\n' + html)
print('ok', len(pairs), 'pairs')
