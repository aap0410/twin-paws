# Twin Paws

Find the shelter pets that look like yours, entirely in the browser.

Upload a photo, and the page ranks a shelter index by visual similarity without
sending the photo anywhere. The encoder, the index and the search all run as
WebAssembly on the visitor's own device, so serving a search costs the shelter
nothing beyond static hosting.

Built for the Kaggle hackathon
[PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).

## Why client side

The hackathon asks for fundraising tools that shelters and individual rescuers
can actually afford to keep running. A lookalike search is a natural donation
hook: people give to the animal that reminds them of their own. But the usual
shape of that feature is an image model behind an API, which bills per request
and scales with attention rather than with donations, exactly backwards for a
rescue.

So the whole thing ships to the client:

| stage | where it runs | marginal cost |
| --- | --- | --- |
| photo to embedding | int8 MobileNetV2 in ONNX Runtime Web | 0 |
| index lookup | quantised vectors in a typed array | 0 |
| ranking | a dot product per candidate | 0 |

A visitor downloads the index once and searches it as often as they like. The
server is a static file host.

## Measured, not estimated

All numbers from a desktop browser on a 2017 laptop, against an index of
13,652 pets. Full detail in [docs/RESULTS.md](docs/RESULTS.md).

```
encode one photo          157 to 189 ms
search 7,362 candidates    2 to 12 ms
encoder ready (cold)        2,975 ms
encoder ready (warm)          707 ms
server cost per search         $0.00
```

The index is product quantised to 32 bytes per pet: 64 dimensions stored as 32
subspace codes of one byte each. At that density a 5 MB download covers roughly
9,400 pets including the encoder and the runtime.

### Retrieval quality

1,000 held out queries, precision at 10, against a random same-species baseline:

| arm | same breed | colour overlap | age close |
| --- | --- | --- | --- |
| float PCA control | 0.525 | 0.840 | 0.473 |
| folded int8 | 0.522 | 0.842 | 0.480 |
| folded int8 + PQ | 0.535 | 0.843 | 0.494 |
| random, same species | 0.431 | 0.638 | 0.325 |

Quantising to 32 bytes per pet costs nothing measurable against the float
control. The differences between the three arms are inside the noise, which
[docs/RESULTS.md](docs/RESULTS.md) shows by reporting k = 1, 5 and 10 rather
than the single k that flattered the result most.

### The check that matters

Browser preprocessing is a rewrite of what the Python pipeline did, and the
resampling differs: bicubic there, bilinear on canvas. Rather than argue about
whether that matters, the page can encode a photo that is already in the index
and report where its own row lands. Six photos spanning the index, all six at
rank 1, self scores 0.916 to 0.981. The quantisation and the resampling are
both real and both too small to move a photo off its own row.

There is also a self test at load: the page reproduces a reference ranking
computed in NumPy, worst score error 4.7e-8, which pins the JavaScript scoring
rewrite to the code that produced the table above.

## About the data

**No competition data is published in this repository, and none is served by
the demo.**

The PetFinder.my hackathon rules (section B.4.b) forbid making the competition
data available to anyone not participating in the competition. The thumbnails
and the pet table behind the measured numbers are derived directly from it, so
they are not committed here and not deployed. `.gitignore` excludes them.

The reproducible analysis runs on Kaggle, where the data lives and where
participants may use it. The public demo builds its index from an openly
licensed pet photo set instead. The pipeline is identical either way: point
`find_data_root` at a directory of photos with a CSV beside it.

## Building an index

1. Run `pipeline/stage_e_shipping.py` to train the projection, quantise the
   encoder, fit the product quantiser and write the shard.
2. Run `pipeline/export_demo_assets.py` for result card thumbnails and label
   names.
3. Drop the outputs into `shard/` and `thumbs/` beside `index.html`.
4. Serve the directory. Any static host will do.

`tools/make_selftest.py` writes the reference ranking the page checks itself
against at load.

## Layout

```
index.html                     the page
app.js                         preprocessing, ONNX encoder, PQ search
style.css
pipeline/twinpaws_core.py      shared loading, PQ, metrics
pipeline/stage_e_shipping.py   builds the shipped shard
pipeline/export_demo_assets.py thumbnails and label names
tools/make_selftest.py         reference ranking for the load time self test
docs/RESULTS.md                full measurements and what is not verified
docs/PAYLOAD_BUDGET.md         how the download budget was got wrong, twice
```

## Licence

MIT, see [LICENSE](LICENSE). The PetFinder.my data is not covered by this
licence and is not distributed here.
