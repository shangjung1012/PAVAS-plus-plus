import csv, os, sys
G, E = "/tmp/shangjung/phyav", "/tmp/shangjung/eval"
gen = lambda n: f"{E}/{n}/{n}/test-sampled/000000000"
meta = list(csv.DictReader(open(f"{G}/pa-meta.tsv"), delimiter="\t"))
name, S, W = sys.argv[1:4]
d = f"{G}/{name}"; os.makedirs(d, exist_ok=True)
for r in meta:
    strong = (r["side"] == "a") == (r["gid"] == "m01_c03_t08_s02_g008")
    src = f"{gen(S if strong else W)}/{r['id']}.flac"
    if os.path.exists(src) and not os.path.lexists(f"{d}/{r['id']}.flac"):
        os.symlink(src, f"{d}/{r['id']}.flac")
print(name, len(os.listdir(d)))
