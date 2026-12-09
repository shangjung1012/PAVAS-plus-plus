"""Final results page (tables + selected listening examples) for the Greatest Hits event-conditioning experiments: the clearest examples only.

The clips come from pick_gh_demo.py (largest per-clip objective differences), so the page says they are selected.
Generated audio is muxed onto the test videos (peak-normalised).

  python tools/pavas_pp/demo/pick_gh_demo.py --feas <feas> --out <feas>/demo_picks.json
  python tools/pavas_pp/demo/build_gh_best.py --feas <feas> --picks <feas>/demo_picks.json --out <dist dir>
"""
import argparse
import html
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument('--feas', required=True)
ap.add_argument('--picks', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
F, OUT = Path(a.feas).expanduser(), Path(a.out).expanduser()
(OUT / 'v').mkdir(parents=True, exist_ok=True)
(OUT / 'p').mkdir(parents=True, exist_ok=True)
CACHE = OUT.parent / (OUT.name + '_vidcache')
CACHE.mkdir(exist_ok=True)
G7, G = F / 'gen7', F / 'gen'
picks = json.load(open(Path(a.picks).expanduser()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gh_onset_metrics as om   # noqa: E402
_hits = {c: [e[0] for e in r['events']] for c, r in json.load(open(F / 'gh-test-events.json')).items()}


def clip_f1(d, cid):
    """Onset F1 at +-50 ms of one clip (same detector settings as gh_eval.py)."""
    det = om.detect_dir(d, [cid], 0.03, 0.07).get(cid)
    if det is None:
        return None
    ref = np.asarray(_hits[cid]); tp = om.match(det, ref, 0.05)
    p, r = tp / max(len(det), 1), tp / max(len(ref), 1)
    return 2 * p * r / max(p + r, 1e-9)


# PAVAS: the GH fine-tuned run when it exists (gen7/gh_pavas_ft), else the VGGSound-trained checkpoint
PAVAS_DIR, PAVAS_FT = (G7 / 'gh_pavas_ft', True) if (G7 / 'gh_pavas_ft').exists() else (G / 'gh_pavas', False)
PAVAS_NAME = 'PAVAS（GH fine-tune）' if PAVAS_FT else 'PAVAS（未在 GH 訓練）'
jobs, clips = {}, set()


def item(cid, key, src):
    p = F / 'gt_audio' / f'{cid}.wav' if src == 'gt' else next(
        (Path(src) / f'{cid}{e}' for e in ('.flac', '.wav') if (Path(src) / f'{cid}{e}').exists()), None)
    if p is None or not p.exists():
        return None
    name = f'{cid}__{key}.mp4'
    jobs[name] = (cid, p)
    clips.add(cid)
    return f'v/{name}'


def base_video(cid):
    dst = CACHE / f'{cid}.mp4'
    if not dst.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(F / 'video' / f'{cid}.mp4'), '-an',
                        '-c:v', 'libx264', '-crf', '25', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(dst)], check=True)
    p = OUT / 'p' / f'{cid}.jpg'
    if not p.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', '1.0', '-i', str(dst), '-frames:v', '1',
                        '-q:v', '5', str(p)], check=True)


def mux(args):
    name, (cid, p) = args
    dst = OUT / 'v' / name
    if dst.exists():
        return
    w, _ = sf.read(str(p), dtype='float32', always_2d=True)
    pk = float(np.abs(w).max())
    gain = 0.7 / pk if pk > 1e-4 else 1.0
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(CACHE / f'{cid}.mp4'), '-i', str(p),
                    '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', f'volume={gain:.4f}', '-c:a', 'aac', '-b:a', '128k',
                    '-ac', '1', '-t', '8', '-movflags', '+faststart', str(dst)], check=True)


def cell(url, cid, cap, strong=False):
    if url is None:
        return ''
    cls = ' class="ours"' if strong else ''
    return (f'<figure{cls}><video controls preload="none" poster="p/{cid}.jpg" src="{url}"></video>'
            f'<figcaption>{cap}</figcaption></figure>')


def row(title, cells):
    return f'<section class="ex"><h3>{title}</h3><div class="row">{"".join(cells)}</div></section>'



J = lambda n: json.load(open(F / n))
R = {s: J(f'final_passt_{s}.json') for s in ('all', 'single', 'multi')}
C = {s: J(f'final_clap_{s}.json') for s in ('all', 'single', 'multi')}


def fmt(x, pct=False, d=3):
    return '—' if x is None else (f'{100 * x:.1f}%' if pct else f'{x:.{d}f}')


def trow(name, cells, ours=False):
    c = ' class="ours"' if ours else ''
    return f'<tr{c}><th>{name}</th>' + ''.join(f'<td>{x}</td>' for x in cells) + '</tr>'


AVB = {'mmaudio_ft': (223.9, 1.430, 0.302), 'pavas_ft': (266.4, 1.648, 0.346), 'pavaspp_nolab': (220.5, 1.551, 0.343)}
r, cl = R['all']['runs'], C['all']['runs']
main = ''.join(trow(lab_, [fmt(r[k]['f1_50']), fmt(r[k]['f1_100']), fmt(r[k]['material_acc'], True), fmt(cl[k]['material_acc'], True),
                         f'{AVB[k][0]:.1f}', f'{AVB[k][2]:.3f}'], k == 'pavaspp_nolab')
               for k, lab_ in (('mmaudio_ft', 'MMAudio'), ('pavas_ft', 'PAVAS'), ('pavaspp_nolab', 'PAVAS++（ours）')))
main = trow('真實錄音', ['0.845', '0.865', '57.4%', '48.3%', '0', '0.490']) + main
sub = ''
for s, n in (('single', '單一材質 139 段'), ('multi', '多材質 105 段')):
    rr, cc = R[s]['runs'], C[s]['runs']
    sub += trow(n, [f'{fmt(rr[k]["f1_50"])} / {fmt(rr[k]["material_acc"], True)} / {fmt(cc[k]["material_acc"], True)}'
                    for k in ('mmaudio_ft', 'pavas_ft', 'pavaspp_nolab')])
sw, swc = R['all']['swap_net_mean'], C['all']['swap_net_mean']
ctrl = (trow('給定敲擊時間的 F1@50', ['不能指定', '不能指定', fmt(r['pavaspp_given']['f1_50'])], False) +
        trow('換材質淨翻轉（PaSST / CLAP）', [f'+{100*sw["mmaudio_ft_txt"]:.1f} / +{100*swc["mmaudio_ft_txt"]:.1f}<br><span>只改 caption</span>',
                                       f'+{100*sw["pavas_ft_txt"]:.1f} / +{100*swc["pavas_ft_txt"]:.1f}<br><span>只改 caption</span>',
                                       f'<b>+{100*sw["pavaspp_video_w12"]:.1f} / +{100*swc["pavaspp_video_w12"]:.1f}</b><br><span>只看影片，guidance w=12</span>']))
paired = open(F / 'final_paired.log').read().strip().split('\n')


def pr(line, a_, b_):
    for l in paired:
        if l.startswith(a_ + ' ') and f' vs {b_} ' in l:
            return l.split(': ', 1)[1].split('  P(')[0]
    return '—'


pairs = (f'<li>PAVAS++ vs MMAudio：{pr(0, "pavaspp_nolab", "mmaudio_ft")}（顯著）</li>'
         f'<li>PAVAS++ vs PAVAS：{pr(0, "pavaspp_nolab", "pavas_ft")}（信賴區間略含 0，未達顯著）</li>'
         f'<li>PAVAS vs MMAudio：{pr(0, "pavas_ft", "mmaudio_ft")}</li>')

sec_t = ''
for t in picks['timing']:
    c = t['clip']
    sec_t += row(f'{html.escape(t["material"])}，{t["n"]} 次接觸', [
        cell(item(c, 'gt', 'gt'), c, '真實錄音'),
        cell(item(c, 'mm', G7 / 'gh_b1cap'), c, f'MMAudio<br><span>F1 {t["mm"]:.2f}</span>'),
        cell(item(c, 'pv', G7 / 'gh_pavas_ft'), c, f'PAVAS<br><span>F1 {t["pv"]:.2f}</span>'),
        cell(item(c, 'pp', G7 / 'gh_m3s_v_nolab'), c, f'PAVAS++（ours）<br><span>F1 {t["pp"]:.2f}</span>', True),
        cell(item(c, 'given', G7 / 'gh_m3b'), c, f'PAVAS++ 給定敲擊時間<br><span>F1 {t["given"]:.2f}</span>', True)])
sec_s = ''
for t in picks['shift']:
    c = t['clip']
    sec_s += row(f'{html.escape(t["material"])}，{t["n"]} 次接觸', [
        cell(item(c, 'gt', 'gt'), c, '真實錄音'),
        cell(item(c, 'm3', G7 / 'gh_m3'), c, 'PAVAS++，原本的時間', True),
        cell(item(c, 'shift', G7 / 'gh_m3_shift25'), c, 'PAVAS++，全部延後 0.25 秒', True)])
sec_m = ''
for t in picks['swap']:
    c, tg = t['clip'], t['target']
    sec_m += row(f'{html.escape(t["source"])} → <b>{html.escape(tg)}</b>', [
        cell(item(c, 'gt', 'gt'), c, f'真實錄音（{html.escape(t["source"])}）'),
        cell(item(c, f'mm_{tg}', G7 / f'gh_b1cap_txt_{tg}'), c, 'MMAudio，caption 改成目標'),
        cell(item(c, f'pv_{tg}', G7 / f'gh_pavas_ft_txt_{tg}'), c, 'PAVAS，caption 改成目標'),
        cell(item(c, f'pp_{tg}', G7 / f'gh_m3s_v_w12_evtxt_{tg}'), c, 'PAVAS++，事件材質改成目標', True)])

with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(base_video, sorted(clips)))
    list(ex.map(mux, sorted(jobs.items())))

PAGE = open(Path(__file__).with_name('gh_final.tpl.html')).read()
for k, v in {'__MAIN__': main, '__SUB__': sub, '__CTRL__': ctrl, '__PAIRS__': pairs, '__T__': sec_t, '__S__': sec_s, '__M__': sec_m}.items():
    PAGE = PAGE.replace(k, v)
(OUT / 'index.html').write_text(PAGE)
(OUT / '_headers').write_text('/*\n  X-Robots-Tag: noindex, nofollow\n')
(OUT / 'robots.txt').write_text('User-agent: *\nDisallow: /\n')
print(f'{len(jobs)} videos, {len(clips)} clips')
