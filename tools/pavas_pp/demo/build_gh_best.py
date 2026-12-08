"""Short listening page for the Greatest Hits event-conditioning experiments: the clearest examples only.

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


sec_t = ''
for t in picks['timing']:
    c = t['clip']
    fp = clip_f1(PAVAS_DIR, c)
    sec_t += row(f'{html.escape(t["material"])}，{t["n"]} 次接觸', [
        cell(item(c, 'gt', 'gt'), c, '真實錄音'),
        cell(item(c, 'mmaudio', G / 'gh_mmaudio'), c, f'MMAudio（原版）<br><span>F1 {t["mmaudio"]:.2f}</span>'),
        cell(item(c, 'b1', G7 / 'gh_b1cap'), c, f'MMAudio（GH fine-tune）<br><span>F1 {clip_f1(G7 / "gh_b1cap", c):.2f}</span>'),
        cell(item(c, 'pavas', PAVAS_DIR), c, f'{PAVAS_NAME}<br><span>F1 {fp:.2f}</span>' if fp is not None else PAVAS_NAME),
        cell(item(c, 'm3s', G7 / 'gh_m3s'), c, f'PAVAS++（ours），只看影片<br><span>F1 {t["m3s"]:.2f}</span>', True),
        cell(item(c, 'm3b', G7 / 'gh_m3b'), c, f'PAVAS++（ours），給接觸時間<br><span>F1 {t["m3b"]:.2f}</span>', True)])
sec_s = ''
for t in picks['shift']:
    c = t['clip']
    sec_s += row(f'{html.escape(t["material"])}，{t["n"]} 次接觸', [
        cell(item(c, 'gt', 'gt'), c, '真實錄音'),
        cell(item(c, 'm3', G7 / 'gh_m3'), c, 'PAVAS++（ours），原本的接觸時間', True),
        cell(item(c, 'shift', G7 / 'gh_m3_shift25'), c, 'PAVAS++（ours），全部往後移 0.25 秒', True)])
sec_m = ''
for t in picks['swap']:
    c, tg = t['clip'], t['target']
    sec_m += row(f'{html.escape(t["source"])} → <b>{html.escape(tg)}</b>', [
        cell(item(c, 'gt', 'gt'), c, f'真實錄音（{html.escape(t["source"])}）'),
        cell(item(c, f'txt_{tg}', G7 / f'gh_b1cap_txt_{tg}'), c, 'MMAudio（GH fine-tune），只改 caption'),
        cell(item(c, f'ev12_{tg}', G7 / f'gh_m3b_mg12_evtxt_{tg}'), c, 'PAVAS++（ours），w=12', True),
        cell(item(c, f'ev18_{tg}', G7 / f'gh_m3b_mg18_evtxt_{tg}'), c, 'PAVAS++（ours），w=18', True),
        cell(item(c, f'r1_{tg}', G / f'r1_{tg}'), c, 'Retrieval（貼真實聲音）')])

with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(base_video, sorted(clips)))
    list(ex.map(mux, sorted(jobs.items())))

PAGE = '''<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow"><title>事件條件化 V2A：精選試聽</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1d1f;--mut:#6b6b70;--line:#e2dfd8;--acc:#b4532a;--card:#fff;--tint:#fbefe8}
@media(prefers-color-scheme:dark){:root{--bg:#161617;--fg:#eceae6;--mut:#a09d97;--line:#34322f;--acc:#e08a5f;--card:#1f1f21;--tint:#2b211c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 -apple-system,"Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif}
main{max-width:1420px;margin:0 auto;padding:28px 20px 80px}h1{font-size:28px;margin:0 0 6px}
h2{font-size:21px;margin:44px 0 4px;padding-top:18px;border-top:1px solid var(--line)}h3{font-size:15px;margin:0 0 8px;font-weight:600}
p{max-width:860px;margin:6px 0 14px}.sub{color:var(--mut)}.ex{margin:14px 0 22px}
.row{display:flex;gap:10px;overflow-x:auto;padding-bottom:4px}figure{margin:0;flex:0 0 256px;padding:6px;border:1px solid var(--line);border-radius:10px;background:var(--card)}
figure.ours{border-color:var(--acc);background:var(--tint)}video{width:100%;aspect-ratio:16/9;display:block;background:#000;border-radius:6px}
figcaption{font-size:13px;margin-top:5px;line-height:1.4}figcaption span{color:var(--mut);font-variant-numeric:tabular-nums}b{color:var(--acc)}
</style></head><body><main>
<h1>事件條件化 V2A：精選試聽</h1>
<p class="sub">IVG 期末專題 Group 4．Greatest Hits 測試集．<b>以下是挑選過的例子</b>：從 244 段測試影片中，依每段的客觀分數選出差異最大的片段，不代表平均表現。平均數字見頁尾。建議戴耳機。有底色的是 PAVAS++（ours）。</p>

<h2>1. 敲擊時間對不對得上畫面</h2>
<p>看棒子碰到物體的瞬間，聲音有沒有同時出現。F1 是這一段的敲擊時間準確度（±50 ms）。</p>
__T__

<h2>2. 把敲擊移到指定時間</h2>
<p>同一段影片，把所有接觸時間往後移 0.25 秒再生成。最右邊的聲音應該明顯比畫面晚，表示聲音跟著指定的時間走。</p>
__S__

<h2>3. 換材質</h2>
<p>畫面不變，把每一下敲擊的材質換成目標材質。只改 caption 幾乎聽不出變化；PAVAS++ 會變成目標材質；Retrieval 是直接貼上真實錄音，材質最像，但沒有背景聲。</p>
__M__

<h2>平均數字（244 段，未挑選）</h2>
<p class="sub">敲擊時間 F1@50ms：MMAudio 原版 0.24，MMAudio（GH fine-tune）0.58，PAVAS（未在 GH 訓練）0.23，PAVAS++ 只看影片 0.68，PAVAS++ 給接觸時間 0.93，真實錄音 0.85。<br>
換材質成功率（淨翻轉，兩個分類器）：只改 caption +8 / +6，PAVAS++ w=12 +42 / +34，Retrieval +80 / +62。<br>
<b>注意</b>：目前頁面上的 PAVAS 是用 VGGSound 訓練的版本，沒有看過 Greatest Hits，和其他幾欄不是公平比較。在 Greatest Hits 上重新訓練的 PAVAS 正在準備中，完成後會換上。<br>
做不到的：換成 leaf 幾乎無效；water 偏弱。</p>
</main>
<script>document.addEventListener('play',e=>{document.querySelectorAll('video').forEach(v=>{if(v!==e.target)v.pause()})},true);</script>
</body></html>'''
(OUT / 'index.html').write_text(PAGE.replace('__T__', sec_t).replace('__S__', sec_s).replace('__M__', sec_m))
(OUT / '_headers').write_text('/*\n  X-Robots-Tag: noindex, nofollow\n')
(OUT / 'robots.txt').write_text('User-agent: *\nDisallow: /\n')
print(f'{len(jobs)} videos, {len(clips)} clips')
