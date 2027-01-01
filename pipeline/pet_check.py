"""Train and test the 'dog, cat or neither' check on the encoder's 64 numbers.

Whole, uncropped photos (what a visitor sends) plus cropped ones. Split by photographer,
so no one's photos sit on both sides.  python -I pet_check.py <manifest> <cache> <sharp> <out.json>
"""
import sys, os, io, csv, json, random, urllib.request, concurrent.futures as cf
import numpy as np, onnxruntime as ort
from PIL import Image
from sklearn.linear_model import LogisticRegression
man, cache, sharp, out = sys.argv[1:5]; os.makedirs(cache, exist_ok=True)
SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stage_f", "open_shard")
pets = json.load(open(f"{SH}/meta.json", encoding="utf8"))["pets"]; row = {p["ln"]: p for p in pets}
has = {r["ImageID"] for s in ("val", "test") for r in csv.DictReader(open(f"{man}/{s}_bbox.csv", encoding="utf8")) if r["LabelName"] in ("/m/0bt9lr", "/m/01yrx")}
rows = [r for s in ("val", "test") for r in csv.DictReader(open(f"{man}/{s}_img.csv", encoding="utf8")) if r["Thumbnail300KURL"] and r["License"].endswith("/by/2.0/")]
random.Random(7).shuffle(rows)
none = [(r, 0) for r in rows if r["ImageID"] not in has][:800]
whole = [(r, row[r["OriginalLandingURL"]]["sp"]) for r in rows if r["OriginalLandingURL"] in row][:800]
def prep(im):
    s = min(im.size) * .875; a, b = (im.width - s) / 2, (im.height - s) / 2
    v = np.asarray(im.resize((224, 224), Image.BILINEAR, box=(a, b, a + s, b + s)), np.float32) / 255
    return ((v - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1).astype(np.float32)
def get(x):
    r, k = x; p = f"{cache}/{r['ImageID']}.jpg"
    try:
        if not os.path.exists(p):
            raw = urllib.request.urlopen(urllib.request.Request(r["Thumbnail300KURL"], headers={"User-Agent": "twinpaws-index-builder/1.0"}), timeout=20).read(5_000_000)
            im = Image.open(io.BytesIO(raw)).convert("RGB"); im.thumbnail((500, 500)); im.save(p, quality=88)
        return p, k, r["Author"], "whole" if k else "none"
    except Exception: return None
with cf.ThreadPoolExecutor(6) as ex: got = [g for g in ex.map(get, none + whole) if g]
crops = random.Random(8).sample(pets, 500); got += [(f"{sharp}/{p['i']:06d}.jpg", p["sp"], p["au"], "crop") for p in crops]
o = ort.SessionOptions(); o.intra_op_num_threads = 1; s = ort.InferenceSession(f"{SH}/folded_int8.onnx", o); nm = s.get_inputs()[0].name
q = np.concatenate([s.run(None, {nm: prep(Image.open(g[0]).convert("RGB"))[None]})[0] for g in got]); q /= np.linalg.norm(q, axis=1, keepdims=True)
k = np.array([g[1] for g in got]); kind = np.array([g[3] for g in got]); au = [g[2] for g in got]
side = np.array([random.Random(a).random() for a in au]); tr, va, te = side < .5, (side >= .5) & (side < .7), side >= .7
m = LogisticRegression(C=30, max_iter=3000).fit(q[tr], k[tr]); P = m.predict_proba(q)
pet = k > 0; cand = np.sort(P[va & pet, 0]); stop = float(cand[int(np.ceil(.97 * len(cand))) - 1])   # keep 97% of pets on the middle split
print({n: int((kind[te] == n).sum()) for n in ("none", "whole", "crop")}, "stop %.3f" % stop)
res = {"test_pets": int((te & pet).sum()), "test_none": int((te & ~pet).sum()),
       "pets_kept": float((P[te & pet, 0] <= stop).mean()), "whole_kept": float((P[te & (kind == "whole"), 0] <= stop).mean()),
       "none_refused": float((P[te & ~pet, 0] > stop).mean()),
       "species_right": float((np.where(P[:, 1] >= P[:, 2], 1, 2)[te & pet] == k[te & pet]).mean())}
print({a: round(b, 3) for a, b in res.items()})
json.dump({"weights": m.coef_.round(3).tolist(), "bias": m.intercept_.round(3).tolist(), "stop": round(stop, 3), "test": res}, open(out, "w"))
