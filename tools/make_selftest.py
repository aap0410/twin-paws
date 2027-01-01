"""Reference ranking for the browser to reproduce.

The page's scoring is a rewrite of Stage E's NumPy in JavaScript, and a rewrite
that indexes the codebook slightly wrong still returns plausible looking pets.
This writes a fixed query and the ranking NumPy gives for it, so the page can
prove it agrees rather than merely looking reasonable.

Scoring is copied from Stage E: product quantisation was applied to the RAW
folded vectors, so the L2 normalisation happens after decoding.
"""
import json

import numpy as np

SHARD = "shard"
SEED = 99
K = 20
DEDUP = 0.999

meta = json.load(open(f"{SHARD}/meta.json", encoding="utf-8"))
m, ncent, dim = meta["m"], meta["ncent"], meta["dim"]
sub = dim // m
n = len(meta["pets"])

codes = np.fromfile(f"{SHARD}/codes.u8.bin", dtype=np.uint8).reshape(n, m)
book = np.fromfile(f"{SHARD}/codebook.f16.bin", dtype=np.float16)
book = book.astype(np.float32).reshape(m, ncent, sub)

# pq_decode: concatenate the chosen centroid of every subspace.
dec = np.concatenate([book[i][codes[:, i]] for i in range(m)], axis=1)
assert dec.shape == (n, dim)

norms = np.linalg.norm(dec, axis=1, keepdims=True)
decn = dec / np.maximum(norms, 1e-12)

rng = np.random.default_rng(SEED)
q = rng.normal(size=dim).astype(np.float32)
q /= np.linalg.norm(q)

species = 1
sp = np.asarray([p["sp"] for p in meta["pets"]])

scores = decn @ q
ok = (sp == species) & (scores <= DEDUP)
idx = np.flatnonzero(ok)
order = idx[np.argsort(-scores[idx], kind="stable")][:K]

out = {
    "note": "Reference ranking from NumPy. The page must reproduce this exactly.",
    "seed": SEED,
    "species": species,
    "query": [float(v) for v in q],
    "top": [[int(j), float(scores[j])] for j in order],
}
with open("selftest.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh)

print(f"index {n:,} pets, {sp.sum() == 0 and 0 or int((sp == species).sum()):,} of species {species}")
print(f"wrote selftest.json, top {K}, best {scores[order[0]]:.4f}, worst {scores[order[-1]]:.4f}")
print("first five:", [(int(j), round(float(scores[j]), 4)) for j in order[:5]])
