"""Listening page for the Greatest Hits event-conditioning experiments (final project).

Muxes generated audio onto the test videos (video re-encoded small once per clip, audio peak-normalised) and
writes a static page: timing, contact-shift, material swap, guidance strength, known weak spots.
Clips are drawn with a fixed random seed, not hand-picked.

  python tools/pavas_pp/demo/build_gh_demo.py --feas ~/datasets/greatest_hits/feas --out <dist dir>
"""
import argparse
import html
import json
import random
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument('--feas', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--workers', type=int, default=8)
a = ap.parse_args()
F, OUT = Path(a.feas).expanduser(), Path(a.out).expanduser()
(OUT / 'v').mkdir(parents=True, exist_ok=True)
(OUT / 'p').mkdir(parents=True, exist_ok=True)
CACHE = OUT.parent / (OUT.name + '_vidcache')
CACHE.mkdir(exist_ok=True)
G7, G = F / 'gen7', F / 'gen'
events = json.load(open(F / 'gh-test-events.json'))
rng = random.Random(a.seed)

DIRS = {
    'mmaudio': G / 'gh_mmaudio', 'b1': G7 / 'gh_b1', 'b1cap': G7 / 'gh_b1cap', 'm3b': G7 / 'gh_m3b',
    'm3b_mg12': G7 / 'gh_m3b_mg12', 'm3s': G7 / 'gh_m3s', 'r1': G / 'r1_gt', 'r1_pred': G / 'r1_pred',
    'm3': G7 / 'gh_m3', 'shift': G7 / 'gh_m3_shift25',
}
jobs, posters = {}, set()


def find(d, cid):
    return next((Path(d) / f'{cid}{e}' for e in ('.flac', '.wav') if (Path(d) / f'{cid}{e}').exists()), None)


def item(cid, key, src):
    """Register a (clip, variant) video; returns its relative url or None if the audio is missing."""
    if src == 'gt':
        ap_ = F / 'gt_audio' / f'{cid}.wav'
    else:
        ap_ = find(src, cid)
    if ap_ is None:
        return None
    name = f'{cid}__{key}.mp4'
    jobs[name] = (cid, ap_)
    posters.add(cid)
    return f'v/{name}'


def base_video(cid):
    dst = CACHE / f'{cid}.mp4'
    if not dst.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(F / 'video' / f'{cid}.mp4'), '-an',
                        '-c:v', 'libx264', '-crf', '27', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(dst)], check=True)
    p = OUT / 'p' / f'{cid}.jpg'
    if not p.exists():
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', '1.0', '-i', str(dst), '-frames:v', '1',
                        '-q:v', '6', str(p)], check=True)


def mux(args):
    name, (cid, ap_) = args
    dst = OUT / 'v' / name
    if dst.exists():
        return
    w, _ = sf.read(str(ap_), dtype='float32', always_2d=True)
    pk = float(np.abs(w).max())
    gain = 0.7 / pk if pk > 1e-4 else 1.0
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(CACHE / f'{cid}.mp4'), '-i', str(ap_),
                    '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-af', f'volume={gain:.4f}', '-c:a', 'aac', '-b:a', '96k',
                    '-ac', '1', '-t', '8', '-movflags', '+faststart', str(dst)], check=True)


def mats_of(cid):
    return Counter(e[1] for e in events[cid]['events'] if e[1] != 'None')


def cell(url, cid, note=''):
    if url is None:
        return '<td class="na">—</td>'
    n = f'<div class="note">{html.escape(note)}</div>' if note else ''
    return f'<td><video controls preload="none" poster="p/{cid}.jpg" src="{url}"></video>{n}</td>'


def table(head, rows):
    h = ''.join(f'<th>{x}</th>' for x in head)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def label(cid):
    m = mats_of(cid)
    desc = '、'.join(f'{k}×{v}' for k, v in m.most_common(3)) or '未標註'
    return f'<td class="lab">{html.escape(desc)}<br><span>{len(events[cid]["events"])} 次接觸</span></td>'


ids = sorted(events)
# 1. timing: 8 random clips with >= 8 events
pool = [c for c in ids if len(events[c]['events']) >= 8]
timing = rng.sample(pool, 8)
rows = []
for c in timing:
    r = label(c) + cell(item(c, 'gt', 'gt'), c)
    for k in ('mmaudio', 'b1', 'm3s', 'm3b', 'r1'):
        r += cell(item(c, k, DIRS[k]), c)
    rows.append(f'<tr>{r}</tr>')
sec_timing = table(['片段', '真實錄音', 'MMAudio', 'B1（只 fine-tune）', 'M3s（只用影片）', 'M3b（給接觸時間）', 'Retrieval（給接觸時間）'], rows)

# 2. contact shift: first 4 of the timing clips
rows = []
for c in timing[:4]:
    r = label(c) + cell(item(c, 'gt', 'gt'), c) + cell(item(c, 'm3', DIRS['m3']), c) + cell(item(c, 'shift', DIRS['shift']), c)
    rows.append(f'<tr>{r}</tr>')
sec_shift = table(['片段', '真實錄音', 'M3（原本的接觸時間）', 'M3（全部接觸往後移 0.25 秒）'], rows)

# 3. material swap: one random single-material clip per source material
single = {}
for c in ids:
    m = mats_of(c)
    if len(m) == 1 and sum(m.values()) >= 6:
        single.setdefault(next(iter(m)), []).append(c)
sources = [(s, rng.choice(single[s])) for s in ('wood', 'metal', 'rock', 'plastic', 'dirt', 'cloth') if s in single]
targets = ['metal', 'wood', 'cloth', 'rock', 'water']
sec_swap = ''
for s, c in sources:
    rows = [f'<tr><td class="lab">原始（{s}）</td>' + cell(item(c, 'gt', 'gt'), c, '真實錄音') + cell(item(c, 'b1cap', DIRS['b1cap']), c, 'B1+caption')
            + cell(item(c, 'm3b', DIRS['m3b']), c, 'M3b') + cell(item(c, 'm3b_mg12', DIRS['m3b_mg12']), c, 'M3b w=12') + '<td class="na"></td><td class="na"></td></tr>']
    for t in targets:
        if t == s:
            continue
        r = f'<td class="lab">換成 <b>{t}</b></td>'
        r += cell(item(c, f'txt_{t}', G7 / f'gh_b1cap_txt_{t}'), c)
        r += cell(item(c, f'ev0_{t}', G7 / f'gh_m3b_evtxt_{t}'), c)
        r += cell(item(c, f'ev12_{t}', G7 / f'gh_m3b_mg12_evtxt_{t}'), c)
        r += cell(item(c, f'ev18_{t}', G7 / f'gh_m3b_mg18_evtxt_{t}'), c)
        r += cell(item(c, f'evonly18_{t}', G7 / f'gh_m3bg_mg18_ev_{t}'), c)
        r += cell(item(c, f'r1_{t}', G / f'r1_{t}'), c)
        rows.append(f'<tr>{r}</tr>')
    sec_swap += f'<h3>原始材質：{s}（{c}）</h3>' + table(
        ['', '只改 caption（B1+cap）', 'M3b 事件+caption<br>不加 guidance', 'M3b 事件+caption<br>guidance w=12',
         'M3b 事件+caption<br>guidance w=18', 'M3b-g 只改事件<br>guidance w=18', 'Retrieval<br>（貼真實聲音）'], rows)

# 4. guidance strength: 3 of the swap sources -> cloth / metal
rows = []
for s, c in sources[:3]:
    t = 'cloth' if s != 'cloth' else 'metal'
    r = f'<td class="lab">{s} → <b>{t}</b></td>' + cell(item(c, f'ev0_{t}', G7 / f'gh_m3b_evtxt_{t}'), c)
    for w in (6, 12, 18, 24):
        r += cell(item(c, f'ev{w}_{t}', G7 / f'gh_m3b_mg{w}_evtxt_{t}'), c)
    rows.append(f'<tr>{r}</tr>')
sec_w = table(['換材質', 'w=0', 'w=6', 'w=12（主設定）', 'w=18', 'w=24（過強）'], rows)

# 5. weak spot: leaf
rows = []
for s, c in sources[:3]:
    r = f'<td class="lab">{s} → <b>leaf</b></td>' + cell(item(c, 'txt_leaf', G7 / 'gh_b1cap_txt_leaf'), c)
    r += cell(item(c, 'ev12_leaf', G7 / 'gh_m3b_mg12_evtxt_leaf'), c) + cell(item(c, 'ev18_leaf', G7 / 'gh_m3b_mg18_evtxt_leaf'), c)
    r += cell(item(c, 'r1_leaf', G / 'r1_leaf'), c)
    rows.append(f'<tr>{r}</tr>')
sec_leaf = table(['換材質', '只改 caption', 'M3b w=12', 'M3b w=18', 'Retrieval'], rows)

with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(base_video, sorted(posters)))
    list(ex.map(mux, sorted(jobs.items())))

PAGE = '''<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>事件條件化 V2A：Greatest Hits 試聽</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#6b6b70;--line:#e2dfd8;--acc:#b4532a;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161617;--fg:#eceae6;--mut:#a09d97;--line:#34322f;--acc:#e08a5f;--card:#1f1f21}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 -apple-system,"Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif}
main{max-width:1500px;margin:0 auto;padding:28px 20px 80px}h1{font-size:28px;margin:0 0 6px}h2{font-size:21px;margin:44px 0 8px;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:26px 0 8px;color:var(--mut);font-weight:600}p,li{max-width:920px}.sub{color:var(--mut);margin:0 0 18px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}table{border-collapse:collapse;min-width:100%}
th,td{padding:8px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left}th{font-size:13px;font-weight:600;white-space:nowrap;color:var(--mut)}
tr:last-child td{border-bottom:0}video{width:228px;height:128px;display:block;background:#000;border-radius:6px}
.lab{font-size:13px;min-width:120px;max-width:170px}.lab span{color:var(--mut)}.note{font-size:12px;color:var(--mut);margin-top:3px}.na{color:var(--mut);text-align:center}
.nums{border:1px solid var(--line);border-radius:10px;background:var(--card);overflow-x:auto;display:inline-block;max-width:100%}.nums td,.nums th{padding:6px 12px;font-variant-numeric:tabular-nums;white-space:nowrap}
b{color:var(--acc)}code{font-size:13px}
</style></head><body><main>
<h1>事件條件化 V2A：Greatest Hits 試聽</h1>
<p class="sub">IVG 期末專題 Group 4．測試集 244 段影片．片段以固定亂數種子抽選，不是挑選過的例子．所有音訊都做了峰值正規化．建議戴耳機。</p>
<p>模型在 MMAudio-small 上加入「事件軌跡」：每一下接觸的<b>時間</b>、動作與<b>材質</b>。下面依序是：敲擊時間準不準、能不能把敲擊移到指定時間、能不能換材質、guidance 強度的影響，以及目前做不到的例子。</p>
<div class="nums"><table>
<tr><th>方法</th><th>敲擊時間 F1@50ms</th><th>材質辨識率（PaSST / CLAP）</th><th>換材質淨翻轉（PaSST / CLAP）</th><th>FD-PaSST</th></tr>
<tr><td>真實錄音</td><td>0.845</td><td>57.4% / 48.3%</td><td>—</td><td>—</td></tr>
<tr><td>MMAudio</td><td>0.240</td><td>19.4% / 13.2%</td><td>+4.6 / +4.8（只改 caption）</td><td>329.9</td></tr>
<tr><td>B1+caption</td><td>0.577</td><td>40.6% / 38.8%</td><td>+7.9 / +6.3（只改 caption）</td><td>223.9</td></tr>
<tr><td>M3s（只用影片）</td><td>0.684</td><td>47.9% / 37.2%</td><td>—</td><td>223.6</td></tr>
<tr><td>M3b（給接觸時間）+ guidance w=12</td><td>0.924</td><td>52.2% / 43.0%</td><td>+41.8 / +34.4</td><td>220.4</td></tr>
<tr><td>Retrieval（給接觸時間與材質）</td><td>0.909</td><td>69.8% / 46.7%</td><td>+80 / +62</td><td>207.3</td></tr>
</table></div>

<h2>1. 敲擊時間</h2>
<p>看畫面上棒子碰到物體的瞬間，聲音有沒有同時出現。MMAudio 常常慢半拍或漏掉；B1 好一些；M3s 只看影片（由偵測器預測接觸機率）；M3b 與 Retrieval 直接拿到標註的接觸時間。</p>
__TIMING__

<h2>2. 把敲擊移到指定時間</h2>
<p>同一段影片，把所有接觸時間往後移 0.25 秒再生成。右邊那欄的聲音應該明顯比畫面晚四分之一秒，表示聲音跟著指定的時間走，而不是跟著畫面。這是只做 fine-tune 或只改 caption 做不到的事。</p>
__SHIFT__

<h2>3. 換材質</h2>
<p>畫面不變，把每一下敲擊的材質換成目標材質。第一列是原始材質的各種版本，之後每一列是一個目標材質。比較重點：只改 caption（第一欄）幾乎聽不出變化；M3b 加上材質 guidance 後變化明顯；Retrieval 是直接貼上真實錄音，材質最像，但沒有背景聲、和畫面的搭配也比較生硬。</p>
__SWAP__

<h2>4. guidance 強度</h2>
<p>同一個換材質設定，材質 guidance 由 0 調到 24。w=12 是主設定（音質指標沒有變差）；w=24 材質更強烈，但開始出現不自然的聲音。</p>
__W__

<h2>5. 做不到的例子：leaf</h2>
<p>換成 leaf 幾乎沒有效果（兩個分類器的淨翻轉都是 0）。Retrieval 貼真實的樹葉聲可以做到。</p>
__LEAF__
</main>
<script>
document.addEventListener('play',e=>{document.querySelectorAll('video').forEach(v=>{if(v!==e.target)v.pause()})},true);
</script></body></html>'''
page = (PAGE.replace('__TIMING__', sec_timing).replace('__SHIFT__', sec_shift).replace('__SWAP__', sec_swap)
        .replace('__W__', sec_w).replace('__LEAF__', sec_leaf))
(OUT / 'index.html').write_text(page)
(OUT / '_headers').write_text('/*\n  X-Robots-Tag: noindex, nofollow\n')
(OUT / 'robots.txt').write_text('User-agent: *\nDisallow: /\n')
print(f'{len(jobs)} videos, {len(posters)} clips; timing {timing}; swap sources {sources}')
