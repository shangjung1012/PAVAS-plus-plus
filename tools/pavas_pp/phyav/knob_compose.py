# User-specified impulse: the user marks which side of each pair is the harder / heavier one (from the
# group description: b, except g008 where a is the dropped bottle) and sets one fixed knob for it.
# Builds composite run dirs of symlinks: stronger side from run S, weaker side from run W.
import csv, os
G, E = '/tmp/shangjung/phyav', '/tmp/shangjung/eval'
gen = lambda n: f'{E}/{n}/{n}/test-sampled/000000000'
strong_a = {'m01_c03_t08_s02_g008'}
meta = list(csv.DictReader(open(f'{G}/pa-meta.tsv'), delimiter='\t'))
for name, S, W in [('knob_s4_w1', 'pa_pavaspp10_m4', 'pa_pavaspp10'),
                   ('knob_s4_w025', 'pa_pavaspp10_m4', 'pa_pavaspp10_m025'),
                   ('knob_s1_w025', 'pa_pavaspp10', 'pa_pavaspp10_m025')]:
    d = f'{G}/{name}'; os.makedirs(d, exist_ok=True)
    for r in meta:
        strong = (r['side'] == 'a') == (r['gid'] in strong_a)
        src = f"{gen(S if strong else W)}/{r['id']}.flac"
        dst = f"{d}/{r['id']}.flac"
        if os.path.exists(src) and not os.path.lexists(dst):
            os.symlink(src, dst)
    print(name, len(os.listdir(d)))
