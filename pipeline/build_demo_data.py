"""Assemble demo_open's data files from the open shard, sharp photos and the two small models.

    python -I stage_g/build_demo_data.py <sharp folder> <sample ids, comma separated>
Needs stage_g/pet_check.json and stage_g/need_points.json (printed by the notebook).
"""
import sys, os, json, gzip, html, re, random, shutil
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(H, "..", "stage_f", "open_shard"); D = os.path.join(H, "..", "demo_open"); OUT = os.path.join(D, "shard")
sharp, ids = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
need = json.load(open(f"{H}/need_points.json")); pet = json.load(open(f"{H}/pet_check.json"))
names = [k for k in need if k != "base"]   # this order is the bit order in meta.json
bit = {n: 1 << i for i, n in enumerate(names)}
meta = json.load(open(f"{SRC}/meta.json", encoding="utf8"))

def author(a):
    a = re.sub(r"\s+", " ", html.unescape(html.unescape(a))).strip()
    return "Flickr contributor" if re.search(r"[\w.+-]+@[\w-]+\.\w+", a) else a

# The stand-in photos have no real listing, so each gets a made-up one, fixed by its
# number. Facts a viewer could check against the photo (coat, size) are left unset.
def listing(p):
    r = random.Random(f"sample-{p['i']}"); on = []
    on.append(r.choices(["7 to 12 months old", "1 to 3 years old", "over 3 years old"], [25, 42, 33])[0])
    on.append(r.choices(["only one photo", None, "five or more photos"], [22, 45, 33])[0])
    if p["sp"] == 2: on.append("cat")
    if r.random() < .5: on.append("male")
    if r.random() < .12: on.append("short or no description")
    if r.random() < .15: on.append("adoption fee")
    return sum(bit[n] for n in on if n)

# A few source photos are mislabelled (a tattoo tagged as a cat). Species 0 is never searched.
codes = np.fromfile(f"{SRC}/codes.u8.bin", np.uint8).reshape(-1, 32); book = np.fromfile(f"{SRC}/codebook.f16.bin", np.float16).astype(np.float32).reshape(32, 256, 2)
db = np.concatenate([book[i][codes[:, i]] for i in range(32)], 1); db /= np.linalg.norm(db, axis=1, keepdims=True)
z = db @ np.array(pet["weights"]).T + np.array(pet["bias"]); none = np.exp(z[:, 0]) / np.exp(z).sum(1)
screened = [p["i"] for p in meta["pets"] if none[p["i"]] > 0.5]
for i in screened: meta["pets"][i]["sp"] = 0
print("screened out", len(screened), screened[:60])

P = f"{OUT}/photos"; os.makedirs(P, exist_ok=True); pets = []
for p in meta["pets"]:
    if p["sp"]: shutil.copyfile(f"{sharp}/{p['i']:06d}.jpg", f"{P}/{p['i']:06d}.jpg")
    pets.append({"i": p["i"], "sp": p["sp"], "au": author(p["au"]), "ln": p["ln"], "f": listing(p)})
meta["pets"] = pets; meta["listing_note"] = "f is a made-up sample listing (not real), one bit per fact in model.json need.points order."
json.dump(meta, open(f"{OUT}/meta.json", "w", encoding="utf8"), separators=(",", ":"), ensure_ascii=False)
raw = open(f"{SRC}/folded_int8.onnx", "rb").read(); gz = gzip.compress(raw, 9, mtime=0); assert gzip.decompress(gz) == raw
open(f"{OUT}/folded_int8.onnx.gz", "wb").write(gz)
SAY = {"over 3 years old": "being over 3 years old", "1 to 3 years old": "being 1 to 3 years old", "7 to 12 months old": "being 7 to 12 months old", "3 to 6 months old": "being 3 to 6 months old",
       "only one photo": "having only one photo", "short or no description": "having little or no description", "adoption fee": "having an adoption fee", "ill or injured": "being ill or injured"}
json.dump({"need": {"base": need["base"], "points": [[n, need[n]] for n in names], "say": SAY}, "pet": {k: pet[k] for k in ("weights", "bias", "stop")}}, open(f"{D}/model.json", "w"), separators=(",", ":"))
probes = []
for i in ids:
    dst = f"{D}/probe/{i:06d}.jpg"
    if not os.path.exists(dst): shutil.copy(f"{sharp}/{i:06d}.jpg", dst)
    probes.append({"i": i, "sp": meta["pets"][i]["sp"], "photo": f"probe/{i:06d}.jpg"})
json.dump({"probes": probes}, open(f"{D}/probes.json", "w"), indent=1)
bad = [p["au"] for p in pets if re.search(r"&#?\w+;|@\w+\.", p["au"])]
print("pets", len(pets), "bad credits", len(bad), bad[:3])
g = lambda f: len(gzip.compress(open(f, "rb").read(), 9))
parts = {"encoder gz": len(gz), "codes": os.path.getsize(f"{OUT}/codes.u8.bin"), "codebook": os.path.getsize(f"{OUT}/codebook.f16.bin"), "meta gz": g(f"{OUT}/meta.json"), "page files gz": sum(g(f"{D}/{f}") for f in ("index.html", "app.js", "give.js", "style.css", "model.json")), "runtime br": 2493249 + 13813 + 8857}
print(parts, "TOTAL", sum(parts.values()))
