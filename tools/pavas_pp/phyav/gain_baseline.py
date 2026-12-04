# Trivial baseline for the user-knob result: MMAudio output with the stronger side simply amplified x4
# (+12 dB, float wav so nothing clips). Same side marking as knob_compose.py.
import csv, os, soundfile as sf
G, E = '/tmp/shangjung/phyav', '/tmp/shangjung/eval'
src = f'{E}/pa_mmaudio/pa_mmaudio/test-sampled/000000000'
strong_a = {'m01_c03_t08_s02_g008'}
d = f'{G}/gain_mm_s4'; os.makedirs(d, exist_ok=True)
for r in csv.DictReader(open(f'{G}/pa-meta.tsv'), delimiter='\t'):
    y, sr = sf.read(f"{src}/{r['id']}.flac", dtype='float32')
    strong = (r['side'] == 'a') == (r['gid'] in strong_a)
    sf.write(f"{d}/{r['id']}.wav", y * (4.0 if strong else 1.0), sr, subtype='FLOAT')
print(len(os.listdir(d)))
