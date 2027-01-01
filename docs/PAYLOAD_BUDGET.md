> **SUPERSEDED IN PART, 2026-12-31 (Stage C/C2, measured on Kaggle).** The encoder
> line in this document assumes int8. That assumption is now disproven. Static int8
> post-training quantization of MobileNetV3-Small reduces its embeddings to noise:
> raw cosine 0.0948 against the fp32 reference, retrieval at the random baseline,
> and percentile calibration does not rescue it. A control run (unquantized ONNX vs
> Torch, cosine 1.000000, top-1 identical for 100% of queries) proves the fault is
> quantization and not the export. Measured sizes: fp32 1024-d **5.80 MB**, int8
> 1024-d **1.77 MB** (not the 1.52 MB predicted from parameter count), fp32 576-d
> 3.54 MB, int8 576-d **1.18 MB** (not 0.93 MB). With 1.86 MB of ORT Web runtime and
> 0.047 MB of codebook plus projection, only **3.09 MB** remains for encoder and
> index together, so the fp32 encoder is over budget before a single pet is indexed
> and every total below is wrong. See `stage_c/RESULTS.md`. The fix under test in
> Stage D is a quantization-friendly backbone (`mobilenetv2_100`,
> `efficientnet_lite0`), not a different quantizer.

> **RESOLVED, 2026-12-31 (Stage D, measured on Kaggle).** It was the backbone, not
> int8. `mobilenetv2_100` under the identical static-int8 recipe retains **93%** of
> its fp32 lift on same-breed precision (0.526 against 0.532 fp32 and a 0.443 random
> baseline), versus 3% for MobileNetV3-Small. Control arm cosine 1.000000 on all
> three backbones. **Shipping configuration: `mobilenetv2_100`, static int8, MinMax
> calibration, PQ-32.** Measured int8 encoder **2.47 MB**, so with 1.86 MB ORT Web
> and 0.047 MB codebook the payload is **4.79 MB at 13,652 pets** with 0.21 MB of
> headroom, and the index ceiling is **~20,400 pets per shard** at a 5 MB target.
> `efficientnet_lite0` is eliminated on size: its int8 encoder alone is 3.61 MB
> against 3.09 MB available, so it cannot ship one indexed pet. Every encoder and
> total below this banner refers to MobileNetV3 and is superseded. See
> `stage_d/RESULTS.md`.

> **CORRECTED AGAIN, 2026-12-31 (Stage E, every byte written and measured).** The
> Stage D banner above is itself wrong on size. The shipping encoder is not the bare
> backbone: folding the 1280x64 PCA basis into its final layer costs **0.084 MB**, so
> the real encoder is **2,676,927 B**, not 2.47 MB. The 0.047 MB extras constant used
> throughout this document assumed the rotation ships free and **left metadata out
> entirely**. Per-pet cost is **43.7 B**, not 32 B, because a result list cannot render
> without `meta.json` (159,291 B gzipped at 13,652 pets). Measured total at 13,652 pets
> is **5.19 MB against a 5.0 MB budget, 0.19 MB over**, and the true ceiling is
> **~9,396 pets per shard**, not ~20,400. Quality is not the problem: the folded int8
> encoder matches the float-PCA control at cosine 0.9999 with 95.6% identical top-1,
> and the fold reproduces `(f - mu) @ W` to 9.5e-07 in fp32. **Recommendation: two
> shards of ~9,000 pets.** Finding 2 below should read "folding roughly halves the cost
> of the rotation and removes it from the client", not "costs nothing at all". See
> `stage_e/RESULTS.md`.

# Twin Paws payload budget test

Date: 2026-12-31. Machine: LAPTOP-FA8SV2FT. Cost: $0.
Scripts: `payload/pq_budget.py`, `payload/run_sweep.py`, `payload/run_scale.py`, `payload/encoder_size.py`.
Raw output: `payload/sweep_results.json`, `payload/scale_results.json`.

> **Updated 2026-12-31, after Stage A ran on real embeddings.** The verdict holds and
> the geometry assumption was correct: real pet embeddings have effective dimension
> 20.5, inside the 4.1 to 57.8 range swept below. Two numbers here are wrong and are
> corrected in place: the encoder is about 1.52 MB rather than 0.93 MB, and finding 2
> overstates the rotation. See `stage_a/RESULTS.md`.

## The question

`CONCEPT.md` named one technical risk: can an embedding model plus a compressed
index of shelter pets fit under about 5 MB without wrecking retrieval quality?
That decides whether the Budget Deployment story holds up.

## Verdict

It fits, and the thing we were worried about was not the thing that costs money.

Wire bytes a visitor downloads, brotli where brotli helps:

| Item | MB | Note |
|---|---|---|
| ONNX Runtime Web, WASM SIMD + threads | 1.86 | 11.27 MB raw, brotli from jsDelivr |
| ONNX Runtime Web, JS glue | 0.02 | |
| Encoder: MobileNetV3-Small backbone int8 + 64-d head | ~~0.93~~ **1.52** | see correction below |
| PQ codebook, 256 x 64 fp16 | 0.03 | |
| Rotation matrix, 64 x 64 fp32 | 0.02 | or 0, see finding 2 |
| **Fixed subtotal** | ~~2.86~~ **3.45** | |
| Index, 32 bytes per pet | 0.03 per 1,000 | incompressible, see finding 4 |

So: 15,000 pets = **3.91 MB**. 50,000 pets = **4.98 MB**. The 5 MB ceiling lands
at about **50,000 pets**.

**Encoder correction.** The 0.93 MB figure assumed both the ImageNet classifier and
`conv_head` were deleted, leaving a 576-d backbone. `timm` with `num_classes=0`
keeps `conv_head` and returns 1024-d features, which is what Stage A actually
measured retrieval on. That is 590,848 more parameters, so about 1.52 MB at int8.
Stage C can try dropping `conv_head` and projecting from 576, but that changes the
embedding and the retrieval numbers would have to be re-measured, so it is a test
and not a saving yet.

Retrieval quality at that setting (D=64, 32 bytes per vector, rotated), measured
against exact float32 search over the same vectors:

| N | recall@1 | recall@10 | ratio@1 | ratio@1 p95 |
|---|---|---|---|---|
| 15,000 | 0.890 | 0.922 | 1.003 | 1.017 |
| 50,000 | 0.863 | 0.914 | 1.004 | 1.030 |

`ratio@1` is cosine distance from the query to the match we actually serve, divided
by the distance to the true nearest neighbour. It is the metric that matters for
this product: a user cannot tell that match #2 was served instead of match #1, but
they can tell if the served match does not look like their pet. At 1.004 the served
match is on average four tenths of one percent further away than the best possible
one. Recall@1 of 0.86 sounds lossy and is not, for this use.

## Findings

**1. The index was never the problem.** Going in, the fear was index size. At
32 bytes per pet, 50,000 pets is 1.53 MB. The ONNX Runtime WASM binary alone is
1.86 MB and is 56% of the fixed cost. Effort spent squeezing the index below
32 bytes buys almost nothing; effort spent on runtime choice buys a megabyte.

**2. The rotation helps and is free.** *(Softened 2026-12-31. As originally written
this finding said the rotation was mandatory and that PQ collapses without it. That
is true of raw correlated features and false of the pipeline we ship, which PCA
projects to 64 dimensions before quantizing and so banks most of the benefit first.
On real embeddings the gain is recall@1 0.837 to 0.882, worth having but not a
rescue. The paragraph below describes the raw-feature case.)* Plain product
quantization collapses on raw embedding-shaped data. At D=256 and 32 bytes per vector, recall@1
is 0.143 and the served match is 53% further away than the true one. Add a PCA
rotation with variance balanced across subspaces and the same 32 bytes give
recall@1 0.823 and ratio@1 1.009. The rotation costs 16 KB at D=64, and can cost
nothing at all by folding it into the encoder's final projection layer, since both
are linear. This is the single highest-leverage line in the whole design and it is
invisible in the byte budget.

**3. Low intrinsic dimension helps, once rotated.** Sweeping the eigenspectrum
decay from flat (effective dimension 58) to steep (effective dimension 4), rotated
PQ at 32 bytes improves from recall@1 0.437 to 0.890. Unrotated it degrades, from
0.200 to 0.080. Real image embeddings sit at the low-intrinsic-dimension end, so
the real case should land at the favourable end of this bracket rather than the
hostile one. The sweep was run precisely so the real-data result has a curve to
land on instead of a single guess to be compared against.

**4. PQ codes do not compress.** Measured on 50,000 x 32 real codes: symbol entropy
7.988 bits of a possible 8, gzip -9 returns 100.0% of the raw size. k-means
balances centroid occupancy, so the codes are near-uniform by construction. Budget
the raw byte count with no compression discount. Only the WASM and the JS compress.

**5. Dimensionality should be 64, not 256.** At a fixed 32 bytes per vector, D=64
beats D=256 on quality (recall@1 0.890 vs 0.823) because fewer dimensions share the
same bit budget, and it shrinks the codebook from 128 KB to 32 KB and the rotation
from 256 KB to 16 KB. Smaller is better on both axes at once, which is rare enough
to be worth stating.

**6. First paint does not need the index.** Runtime plus encoder is 2.81 MB and is
all that is required to show the page and accept a photo. The index can arrive
after, and can be sharded by species so a dog owner never downloads the cat index.
This matters more for the judges' experience of the demo than the total does.

## What this test does not show

It was run on surrogate embeddings, not pet photos. There are no pet embeddings on
this laptop and the 3.52 GB of competition data sits in Kaggle, where the free
notebook that will produce them also sits. The surrogate is controlled by one knob,
the eigenspectrum decay, and the sweep brackets the plausible range rather than
asserting a point. Stage B re-runs exactly this harness on real embeddings and
checks where on the curve they land.

Two separate losses are in play and this test measures only one. It measures what
compressing the *index* costs, holding the embedding fixed. It says nothing about
what quantizing the *encoder* to int8 costs the embedding itself. Stage C has to
measure that separately, against the fp32 model, before the 0.93 MB figure can be
trusted as a quality claim rather than a size claim.

One open item outside the budget: matched pets' thumbnails are remote URLs, not
payload. Hotlinking terms for the demo's image hosting still need checking.

## Decisions this settles

- Embedding dimension 64, not 128 or 256.
- 32 bytes per vector, 256 centroids, 32 subspaces.
- Rotation folded into the encoder's projection layer.
- Codebook in fp16.
- Ship the CPU WASM build. The WebGPU build costs 3.12 MB on the wire, +1.26 MB,
  and should only be taken if measured latency on a mid-range phone demands it.
- Index up to roughly 70,000 pets and no more, or shard by species if the live
  catalogue is larger.
