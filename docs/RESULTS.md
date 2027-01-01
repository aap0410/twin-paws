# Stage E: the artifact set we actually ship

Run: Kaggle interactive CPU session, notebook `aaronpeterson0410/notebookda8cf6ceb2`,
13 minutes, 2026-12-31. Real PetFinder data, 14,652 profiles with a photo 1 on disk,
13,652 indexed, 1,000 held-out queries. Backbone `mobilenetv2_100`, the Stage D winner.
Draft saved with outputs, no version committed.

## Why this stage existed

Stages C, C2 and D measured backbones. They exported the encoder at its native feature
width and applied the PCA projection afterwards, in float, on the host. That is not
what ships. The shipping design folds the projection into the encoder's final linear
layer, which means the projection gets quantized along with everything else, and
nothing had tested whether PCA directions survive int8.

The budget document also claimed the rotation "can cost nothing at all by folding it
into the encoder's final projection layer". That claim had never been measured.

## The fold works, and the quality claim holds

```
arm                      same_species  same_breed  colour_overlap  age_close  visual_match
int8_1280_floatpca              1.000       0.525           0.840      0.473         0.912
int8_folded64                   1.000       0.522           0.842      0.480         0.913
int8_folded64_pq                1.000       0.535           0.843      0.494         0.911
random_same_species             1.000       0.431           0.638      0.325         0.781
```

`int8_1280_floatpca` is Stage D's winner exactly as measured, the control.
`int8_folded64` is the shipping encoder. `int8_folded64_pq` adds PQ-32, and is the end
of the real pipeline.

Checks that had to pass before any of this meant anything:

* Control arm, unquantized ONNX against torch on 8 images: cosine **1.000000**.
* Fold check in fp32, the exported folded model against `(f - mu) @ W` computed on the
  host: max absolute error **9.54e-07**. The folded layer is the projection, not
  something that resembles it.
* Folded encoder against the float-PCA control after quantization: cosine **0.9999**,
  top-1 identical **95.6%**.

Folding survives quantization. The shipping path is indistinguishable from the control
it was measured against.

## One number not to overclaim

The run printed "share of the control's lift kept by the full shipping path: 111%",
because the PQ arm scored 0.535 on same-breed against the control's 0.525.

That is not PQ improving retrieval. On 1,000 queries the standard error of a proportion
near 0.5 is about 0.016, so a 0.010 difference is inside the noise. The honest reading
is that the full shipping path, folded projection and 32-byte codes included, is
**indistinguishable from the unquantized-projection control**, not better than it.
Stage D's P10 applies in the other direction here: a number above 100% deserves the
same suspicion as one below it.

The downloaded `stage_e_results.json` settles it. At larger k the PQ arm is marginally
**below** the control, not above:

```
same_breed@k      k=1     k=5     k=10
control          0.525   0.527   0.519
folded64         0.522   0.526   0.520
folded64_pq      0.535   0.523   0.517
```

One arm leading at k=1 and trailing at k=5 and k=10 is what noise looks like. There is
no PQ gain here, and there is no meaningful PQ loss either, which is the result that
matters.

## The payload misses the target

Every byte below was measured by writing the file, not estimated from a parameter count.

```
item                        bytes
encoder_int8            2,676,927   folded, static int8, MinMax
codebook                   32,768   32 subspaces x 256 centroids x 2 dims, fp16
codes                     436,864   13,652 x 32 B, exactly
meta.json                 811,307   raw
meta.json, gzip           159,291   what actually goes on the wire
ORT Web wasm            1,860,000   brotli, from Stage B
ORT Web js                 20,000

total at 13,652 pets       5.19 MB   against a 5.0 MB budget
headroom                  -0.19 MB
per pet                      43.7 B
ceiling                    ~9,396 pets per shard
```

**The shipping configuration is 0.19 MB over budget at the full dataset.** It was
reported in Stage D as 4.79 MB with 0.21 MB of headroom. That figure was wrong in three
separate ways, each of which this stage measured:

1. It used the bare backbone, 2.47 MB, not the folded encoder, 2.68 MB. Folding the
   1280x64 basis costs **0.084 MB**.
2. It used a fixed extras figure of 0.047 MB that assumed the rotation ships free and
   ignored metadata entirely.
3. It counted 32 B per pet. The real figure is **43.7 B per pet**, because `meta.json`
   adds 11.7 B per pet after gzip, and a result list cannot be rendered without it.

The ceiling is not ~20,400 pets. It is **~9,396**.

## What the budget document got right and wrong about folding

Right in substance, wrong in wording. Folding does not cost nothing: it costs 0.084 MB.
But shipping the basis separately would cost 1280 x 64 x 2 = 163 KB as fp16 or 327 KB as
fp32, so folding is still the cheaper option by roughly half, and it removes a file and a
matrix multiply from the client. The line should read "folding roughly halves the cost of
the rotation and removes it from the client", not "costs nothing at all".

## Closing the 0.19 MB

Four levers, in order of how much they cost elsewhere:

1. **Load metadata lazily.** Search needs the encoder, codebook and codes. Rendering a
   result list needs `meta.json`. Deferring it takes first-paint-plus-search to
   **5.03 MB** and is nearly free, but still does not fit, and the budget document's
   finding 6 already anticipated this split.
2. **Shard at ~9,000 pets.** Fits with headroom, needs no quality trade, and matches a
   shelter-facing deployment, which is regional anyway. Two shards cover the dataset.
3. **Trim `meta.json`.** The `PetID` strings dominate it. Dropping fields the result card
   does not display would recover a few tens of KB.
4. **Shorten the codes to 24 bytes.** Saves 0.11 MB at 13,652 pets. Untested, and Stage B
   chose 32 bytes on measured quality, so this one needs its own run before it is used.

Sharding is the recommendation. It is the only lever that does not trade away quality or
depend on an untested change.

## What Stage E did not test

Whether 24-byte codes hold up. Whether a narrower backbone (`mobilenetv2_050`) would buy
back the encoder megabyte without repeating the MobileNetV3 collapse, which would need
the full Stage D treatment again. Neither is needed to build the demo.


## Artifacts, retrieved and verified

The first run's `/kaggle/working` was lost to a 40-minute idle timeout before the files
could be pulled down, exactly the failure the writeup warned about. The notebook now
bundles the shipping artifacts into a single zip as the last step of `run_stage_e`, so
the bundle exists the moment the run ends rather than being assembled by hand afterwards.

Rerun, downloaded, and unpacked to `stage_e/shard/`, 5,116,983 B zipped:

```
folded_int8.onnx        2,676,927 B   the shipping encoder
bare_int8.onnx          2,592,618 B   the control encoder, kept for comparison
codes.u8.bin              436,864 B   13,652 x 32 B exactly
codebook.f16.bin           32,768 B   32 subspaces x 256 centroids x 2 dims, fp16
meta.json                 811,307 B   13,652 rows, keys: i, id, sp, b1, c1, age
stage_e_results.json        2,485 B
```

Every size matches what the run reported, to the byte. Structural checks pass offline:
code length is exactly 32 B per pet, the codebook is exactly 64 dims over 256 centroids,
all codes are in range and every codebook value is finite.

The rerun also reproduced the first run's precision table to the digit, which confirms
`SEED = 11` controls the held-out query split, the basis sample and the k-means
initialisation end to end.
