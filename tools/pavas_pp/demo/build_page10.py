# Fill compare_page_v10.tpl.html with the manifest and the impulse-knob curve, write cf_dist10/index.html.
#   python build_page10.py <compare10 dir> <out dir> <PAVAS v1 v x2 dB> <PAVAS v1 m x2 dB>
import json, math, shutil, sys
from pathlib import Path

S = Path(__file__).parent
src, out = Path(sys.argv[1]), Path(sys.argv[2])
v1_v2, v1_m2 = float(sys.argv[3]), float(sys.argv[4])
X = lambda s: 298 + 123 * math.log2(s)
Y = lambda db: 139 - db * 103.75 / 12

parts = ['<svg viewBox="0 0 560 300" role="img" aria-label="響度變化對速度或質量倍數的曲線" class="curve">']
for db in (-12, -6, 0, 6, 12):
    parts.append(f'<line x1="52" x2="544" y1="{Y(db):.1f}" y2="{Y(db):.1f}" class="grid"/>'
                 f'<text x="44" y="{Y(db) + 4:.1f}" class="tick" text-anchor="end">{db:+d}</text>')
for s, t in [(.25, '×¼'), (.5, '×½'), (1, '×1'), (2, '×2'), (4, '×4')]:
    parts.append(f'<text x="{X(s):.1f}" y="278" class="tick" text-anchor="middle">{t}</text>')
parts.append('<text x="298" y="296" class="axis" text-anchor="middle">推論時的速度或質量倍數</text>'
             '<text x="14" y="139" class="axis" text-anchor="middle" transform="rotate(-90 14 139)">響度變化 (dB)</text>')


def series(pts, color, width, dash='', r=3.5):
    d = ' '.join(f'{"M" if k == 0 else "L"}{X(s):.1f},{Y(v):.1f}' for k, (s, v) in enumerate(pts))
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    for s, v in pts:
        if r:
            parts.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="{r}" fill="{color}"/>')


series([(s, 20 * math.log10(s)) for s in (.25, .5, 1, 2, 4)], 'var(--muted)', 1.5, '5 4', 0)
series([(1, 0), (2, v1_v2)], 'var(--line-strong)', 1.5, '2 4', 3)
series([(.25, -11.27), (.5, -5.77), (1, 0), (2, 4.54), (4, 7.31)], 'var(--accent)', 2.5)
series([(.25, -11.50), (1, 0), (4, 7.38)], 'var(--series-b)', 2.5, '', 4.5)
parts.append('</svg>')

man = json.load(open(src / 'manifest.json'))
v1 = f'{v1_v2:+.2f} dB（速度 ×2）、{v1_m2:+.2f} dB（質量 ×2）'.replace('+-', '−').replace('-', '−')
html = (open(S / 'compare_page_v10.tpl.html').read().replace('__CURVE__', '\n'.join(parts))
        .replace('__V1__', v1).replace('__DATA__', json.dumps(man, ensure_ascii=False)))
if out.exists():
    shutil.rmtree(out)
(out / 'compare').mkdir(parents=True)
for c in man:
    shutil.copy(src / c['spec'], out / 'compare')
    for v in c['videos']:
        shutil.copy(src / v['file'], out / 'compare')
(out / 'index.html').write_text('<!doctype html>\n<html lang="zh-Hant">\n<meta charset="utf-8">\n'
                                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                                '<meta name="robots" content="noindex, nofollow">\n' + html)
(out / 'robots.txt').write_text('User-agent: *\nDisallow: /\n')
print('ok', len(man), 'clips')
