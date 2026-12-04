"""Automatic impact strength for PAVAS++: ask Qwen2.5-VL (the VLM that already estimates the mass in PPE) how
fast the object / striker is moving at the moment of impact, and turn it into a per-clip velocity factor.

The PPE speed comes from 3D object centroids sampled at 8 fps, which cannot resolve a fast impact: a bin
placed gently and one thrown hard get the same speed. The VLM sees the whole motion (wind-up, throw, fall
height) and answers in m/s. Fixed mapping, no audio involved:
    factor = clip(v_vlm / V_REF, 1/4, 4),  V_REF = 1.4 m/s  (an object dropped from 10 cm)
written as {video_id: factor} for object_cond.velocity_scale_json (data/extracted_vgg.py).
  python vlm_impact_speed.py --ids ids.txt --video_dir DIR --out speeds.json --scale_out scale.json [--shard i/n]
"""
import argparse
import json
import re
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

V_REF, LO, HI = 1.4, 0.25, 4.0
PROMPT = (
    "Watch this video. Something makes an impact in it: an object falls, is dropped, placed, thrown, kicked or "
    "struck, or a hand or tool hits something. Estimate the speed (in meters per second) of the moving object, "
    "hand or tool at the moment of the main impact. For reference: placed down gently = 0.1 to 0.3 m/s; "
    "dropped from 10 cm = 1.4 m/s; dropped from 1 m = 4.4 m/s; a firm knock or tap = 1 to 2 m/s; "
    "thrown or kicked hard = 6 to 15 m/s; a hard hit with a hand = 5 to 10 m/s. Look carefully at how fast the "
    "motion is just before contact. Answer only with JSON: "
    '{"action": "<short description>", "impact_speed_mps": <number>}'
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--video_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale_out')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--fps', type=float, default=4.0)
    ap.add_argument('--max_pixels', type=int, default=256 * 28 * 28)
    a = ap.parse_args()
    si, sn = map(int, a.shard.split('/'))
    ids = [l.strip() for l in open(a.ids) if l.strip()][si::sn]
    out = Path(a.out)
    res = json.load(open(out)) if out.exists() else {}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        'Qwen/Qwen2.5-VL-7B-Instruct', torch_dtype=torch.bfloat16, device_map='cuda').eval()
    proc = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct')
    for n, vid in enumerate(ids):
        if vid in res:
            continue
        msgs = [{'role': 'user', 'content': [
            {'type': 'video', 'video': str(Path(a.video_dir) / f'{vid}.mp4'), 'fps': a.fps, 'max_pixels': a.max_pixels},
            {'type': 'text', 'text': PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        im, vi = process_vision_info(msgs)
        inp = proc(text=[text], images=im, videos=vi, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            o = model.generate(**inp, max_new_tokens=96, do_sample=False)
        ans = proc.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'"impact_speed_mps"\s*:\s*([0-9.]+)', ans)
        res[vid] = {'speed_mps': float(m.group(1)) if m else None, 'raw': ans.strip()}
        if n % 10 == 0:
            out.write_text(json.dumps(res, indent=1))
            print(n, len(ids), vid, res[vid]['speed_mps'], flush=True)
    out.write_text(json.dumps(res, indent=1))
    if a.scale_out:
        sc = {k: min(HI, max(LO, v['speed_mps'] / V_REF)) for k, v in res.items() if v['speed_mps']}
        Path(a.scale_out).write_text(json.dumps(sc, indent=1))
    print('done', len(res))


if __name__ == '__main__':
    main()
