# %% [markdown]
# # Stage F: a public index from photos that may be redistributed
#
# Stage E built the shipping shard from the competition data and measured it. That
# index cannot be deployed. Competition rules section B.4.b forbids making the
# competition data available to anyone not participating, and an index of
# thumbnails plus a record table is that data.
#
# The submission still requires a public project link that judges can test on
# fresh inputs. So the two requirements are satisfied separately: the measured
# analysis stays here on Kaggle where the data lives, and the public demo gets an
# index built from photos carrying an explicit redistribution grant.
#
# **Source.** Open Images, cat and dog boxes from the validation and test splits.
# Every row is kept only if its own `License` field is exactly CC BY 2.0, which
# permits redistribution and derivative works with attribution. Google's own
# instruction is to verify the licence per image rather than trust a blanket
# claim, so that is what the filter does. Author and landing URL ride along in the
# manifest because CC BY 2.0 requires attribution wherever the photo is shown.
#
# Oxford-IIIT Pet was the obvious candidate and was rejected: it offers CC BY-SA
# 4.0 but also states that copyright remains with the original owners of the
# images, and never resolves whether the grant covers the image files. Ambiguous
# resolves to no.
#
# Everything from the encoder down is Stage E's code, unchanged.

# %%
# INLINE FILE: stage_e/stage_e_shipping.py

# %%
import concurrent.futures as cf
import io
import shutil
import urllib.request
import urllib.error

from PIL import Image

# Stage E imports shutil inside run_stage_e and PIL inside the loader, so neither
# is bound at module level once this file is inlined after it. Stage C died seven
# minutes into a run over exactly this, so the names Stage F needs are imported
# here rather than assumed.

# Stage E's paths are inlined above. Point them somewhere else so a Stage F run can
# never overwrite a Stage E artifact.
OPEN_DIR = f"{OUT}/open_pets"
SHIP_DIR = f"{OUT}/open_shard"
ONNX_DIR = f"{OUT}/onnx_f"

UA = "twinpaws-index-builder/1.0"
CCBY2 = "https://creativecommons.org/licenses/by/2.0/"
SPECIES = {"/m/0bt9lr": 1, "/m/01yrx": 2}   # Dog 1, Cat 2, as the page already expects
MIN_BOX = 0.08        # the animal has to be the subject, not a speck in a landscape
BOX_PAD = 0.15        # a little room around the box, so ears and tails survive
STORE_PX = 400        # enough for a 224 encode and a 64 thumbnail
MAX_PETS = 7500
DL_WORKERS = 16
THUMB_PX = 64
THUMB_Q = 72

CSVS = {
    "classes":   "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "val_bbox":  "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test_bbox": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "val_img":   "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test_img":  "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
}


# %% [markdown]
# ## The manifest: every row carries its own licence

# %%
def fetch(url, path, tries=3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as fh:
                shutil.copyfileobj(r, fh)
            return os.path.getsize(path)
        except Exception as exc:
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} for {os.path.basename(path)}: {exc}", flush=True)
            time.sleep(2 * (attempt + 1))


def build_manifest():
    """Cat and dog photos that carry an explicit CC BY 2.0 grant, with attribution."""
    mdir = f"{OUT}/oi_meta"
    os.makedirs(mdir, exist_ok=True)
    for name, url in CSVS.items():
        p = f"{mdir}/{name}.csv"
        if not os.path.exists(p):
            n = fetch(url, p)
            print(f"  {name:10s} {n:>12,} B", flush=True)

    parts = []
    for split in ("val", "test"):
        bb = pd.read_csv(f"{mdir}/{split}_bbox.csv",
                         usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax"])
        bb = bb[bb["LabelName"].isin(SPECIES)].copy()
        bb["sp"] = bb["LabelName"].map(SPECIES)
        bb["area"] = (bb["XMax"] - bb["XMin"]) * (bb["YMax"] - bb["YMin"])
        # One row per photo: the biggest animal in it is the subject.
        bb = bb.sort_values("area", ascending=False).drop_duplicates("ImageID")
        im = pd.read_csv(f"{mdir}/{split}_img.csv",
                         usecols=["ImageID", "License", "Author", "OriginalLandingURL",
                                  "Thumbnail300KURL"])
        parts.append(bb.merge(im, on="ImageID", how="inner"))

    df = pd.concat(parts, ignore_index=True).drop_duplicates("ImageID")
    before = len(df)

    # The whole point of this stage. A row without its own grant does not ship.
    df = df[df["License"] == CCBY2]
    licensed = len(df)
    df = df[df["Thumbnail300KURL"].notna() & df["Author"].notna()
            & df["OriginalLandingURL"].notna()]
    df = df[df["area"] >= MIN_BOX].reset_index(drop=True)

    print(f"\ncat and dog photos found:        {before:,}")
    print(f"  carrying CC BY 2.0 explicitly: {licensed:,}")
    print(f"  with attribution and a subject:{len(df):,}")
    if licensed != before:
        print(f"  DROPPED for licence: {before - licensed:,}")

    if len(df) > MAX_PETS:
        df = df.sample(n=MAX_PETS, random_state=SEED).reset_index(drop=True)
        print(f"  sampled down to {len(df):,}")
    print(df["sp"].map({1: "Dog", 2: "Cat"}).value_counts().to_string())
    return df


# %% [markdown]
# ## Fetch the photos, cropped to the animal
#
# The index photos have to look like what a visitor uploads. A PetFinder photo is
# already a pet portrait; an Open Images photo is a whole scene that happens to
# contain a dog. Cropping to the box, padded and squared, puts both on the same
# footing, and it is the box the dataset already gives us.

# %%
def _one(rec):
    i, url, x0, x1, y0, y1 = rec
    path = f"{OPEN_DIR}/{i:06d}.jpg"
    if os.path.exists(path):
        return i, True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        W, H = im.size
        cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
        side = max((x1 - x0) * W, (y1 - y0) * H) * (1 + 2 * BOX_PAD)
        side = min(side, min(W, H)) if side > min(W, H) else side
        l, t = cx - side / 2, cy - side / 2
        l = max(0, min(l, W - side))
        t = max(0, min(t, H - side))
        im = im.crop((int(l), int(t), int(l + side), int(t + side)))
        if im.width > STORE_PX:
            im = im.resize((STORE_PX, STORE_PX), Image.LANCZOS)
        im.save(path, "JPEG", quality=88, optimize=True)
        return i, True
    except Exception:
        return i, False


def download_photos(df):
    os.makedirs(OPEN_DIR, exist_ok=True)
    jobs = [(i, r["Thumbnail300KURL"], r["XMin"], r["XMax"], r["YMin"], r["YMax"])
            for i, r in df.iterrows()]
    good, t0 = {}, time.time()
    with cf.ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        for n, (i, ok) in enumerate(ex.map(_one, jobs), 1):
            good[i] = ok
            if n % 500 == 0:
                rate = n / max(time.time() - t0, 1e-9)
                print(f"  {n}/{len(jobs)}  {rate:.0f} img/s  "
                      f"{sum(good.values())} ok", flush=True)
    df = df[df.index.map(good.get).fillna(False).astype(bool)].copy()
    df["photo"] = [f"{OPEN_DIR}/{i:06d}.jpg" for i in df.index]
    df = df.reset_index(drop=True)
    tot = sum(os.path.getsize(p) for p in df["photo"])
    print(f"\ndownloaded {len(df):,} photos in {time.time() - t0:.0f}s, "
          f"{tot:,} B on disk")
    return df


# %% [markdown]
# ## Pack the thumbnails into one range served file
#
# 7,000 loose thumbnails is 7,000 files to host and 7,000 requests to make. One
# packed file with a byte offset per pet is a single upload, and a browser asks
# for just the twelve ranges it needs, so a search still moves about 16 kB of
# pictures.

# %%
def pack_thumbs(df):
    blob, offsets = bytearray(), []
    for p in df["photo"]:
        im = Image.open(p).convert("RGB").resize((THUMB_PX, THUMB_PX), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=THUMB_Q, optimize=True)
        b = buf.getvalue()
        offsets.append((len(blob), len(b)))
        blob += b
    path = f"{SHIP_DIR}/thumbs.bin"
    with open(path, "wb") as fh:
        fh.write(blob)
    print(f"packed {len(offsets):,} thumbnails -> {len(blob):,} B "
          f"({len(blob) / max(len(offsets), 1):.0f} B each)")
    return offsets


def write_open_shard(df, codes, books, offsets, extra):
    """Same artifact shapes as Stage E, with attribution instead of breed labels."""
    os.makedirs(SHIP_DIR, exist_ok=True)
    sizes = {}

    p = f"{SHIP_DIR}/codes.u8.bin"
    codes.astype(np.uint8).tofile(p)
    sizes["codes"] = os.path.getsize(p)

    p = f"{SHIP_DIR}/codebook.f16.bin"
    np.asarray(books, dtype=np.float16).tofile(p)
    sizes["codebook"] = os.path.getsize(p)

    pets = []
    for i, (_, r) in enumerate(df.iterrows()):
        o, n = offsets[i]
        pets.append({"i": i, "sp": int(r["sp"]), "au": str(r["Author"]),
                     "ln": str(r["OriginalLandingURL"]), "o": o, "n": n})
    meta = {
        "pets": pets,
        "license": CCBY2,
        "license_name": "CC BY 2.0",
        "source": "Open Images, validation and test splits",
        "note": ("Every photo carries an explicit CC BY 2.0 grant in its own Open "
                 "Images License field. Author and landing URL are included "
                 "because CC BY 2.0 requires attribution."),
        **extra,
    }
    p = f"{SHIP_DIR}/meta.json"
    with open(p, "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    sizes["meta_json"] = os.path.getsize(p)
    import gzip
    sizes["meta_json_gz"] = len(gzip.compress(open(p, "rb").read(), 9))
    sizes["thumbs_bin"] = os.path.getsize(f"{SHIP_DIR}/thumbs.bin")
    return sizes


# %% [markdown]
# ## Run

# %%
def _check_names():
    """Every module level name Stage F needs, checked before any work starts."""
    need = ["io", "shutil", "Image", "np", "pd", "cf", "urllib",
            "make_encoder", "export_onnx", "quantize_int8", "ort_session",
            "fit_basis", "embed_shipping", "bare_backbone", "folded_backbone",
            "pq_train", "pq_encode", "ensure_onnx", "photo_loader"]
    missing = [n for n in need if n not in globals()]
    if missing:
        raise NameError(f"Stage F is missing {missing}; the inline order changed")
    print(f"all {len(need)} required names bound")


def run_stage_f():
    _check_names()
    ensure_onnx()
    import torch
    from onnxruntime.quantization import quantize_static  # noqa: F401

    df = build_manifest()
    df = download_photos(df)
    if len(df) < 500:
        raise SystemExit(f"only {len(df)} photos survived; not building an index")

    model, tf, cfg, dev = make_encoder(BACKBONE)
    size = cfg["input_size"][1]
    print(f"\npreprocessing: {tf}")
    os.makedirs(ONNX_DIR, exist_ok=True)

    # quantize_int8 wants real decoded batches, not a dataframe. Stage E builds
    # them from the first CALIB_N photos and so does this.
    calib = []
    for xb, _h, _ok in photo_loader(df.head(CALIB_N), tf):
        for i in range(0, len(xb), CALIB_BATCH):
            calib.append(xb[i:i + CALIB_BATCH].numpy().astype(np.float32))
    print(f"calibration: {CALIB_N} real photos in {len(calib)} batches")

    idx_pos = np.arange(len(df))
    bare_fp32 = f"{ONNX_DIR}/bare.onnx"
    bare_int8 = f"{ONNX_DIR}/bare_int8.onnx"
    n_fp32 = export_onnx(bare_backbone(model), bare_fp32, size)
    n_int8 = quantize_int8(bare_fp32, bare_int8, calib)
    print(f"bare: fp32 {n_fp32 / 1e6:.2f} MB, int8 {n_int8 / 1e6:.2f} MB "
          f"({n_int8 / n_fp32:.0%} of fp32)")
    sess_bare = ort_session(bare_int8)

    mu, W = fit_basis(df, idx_pos, sess_bare, tf)
    folded_fp32 = f"{ONNX_DIR}/folded.onnx"
    folded_int8 = f"{ONNX_DIR}/folded_int8.onnx"
    g_fp32 = export_onnx(folded_backbone(model, mu, W), folded_fp32, size)
    g_int8 = quantize_int8(folded_fp32, folded_int8, calib)
    print(f"folded: fp32 {g_fp32 / 1e6:.2f} MB, int8 {g_int8 / 1e6:.2f} MB")
    sess_folded = ort_session(folded_int8)

    _b, ship, keep = embed_shipping(df, sess_bare, sess_folded, tf)
    df = df[keep.astype(bool)].reset_index(drop=True)
    ship = ship[keep.astype(bool)]
    print(f"\nembedded {len(df):,} photos")

    # Exactly Stage E's quantisation: train and encode on the raw folded vectors,
    # normalise only after decoding, so the browser's two table scoring matches.
    books = pq_train(ship, PQ_M, PQ_NCENT, RNG)
    codes = pq_encode(ship, books)
    print(f"pq: {PQ_M} bytes per pet over {PQ_NCENT} centroids")

    os.makedirs(SHIP_DIR, exist_ok=True)
    shutil.copy(folded_int8, f"{SHIP_DIR}/folded_int8.onnx")
    offsets = pack_thumbs(df)
    sizes = write_open_shard(df, codes, books, offsets, {
        "dim": EMB_DIM, "m": PQ_M, "ncent": PQ_NCENT, "backbone": BACKBONE,
    })
    sizes["encoder_int8"] = os.path.getsize(f"{SHIP_DIR}/folded_int8.onnx")

    print("\n=== measured payload ===")
    for k in ("encoder_int8", "codebook", "codes", "meta_json", "meta_json_gz",
              "thumbs_bin"):
        print(f"  {k:16s} {sizes[k]:>12,} B")
    wire = (sizes["encoder_int8"] + sizes["codebook"] + sizes["codes"]
            + sizes["meta_json_gz"]) / 1048576 + WASM_MB + JSGLUE_MB
    print(f"\n  search payload over the wire: {wire:.2f} MB of a {BUDGET_MB} MB budget")
    print(f"  thumbnails are range served, about "
          f"{sizes['thumbs_bin'] / max(len(df), 1) * 12 / 1024:.0f} kB per search")

    # Six probes spread across the index, so the deployed page can be checked.
    probe_rows = sorted(RNG.choice(len(df), size=6, replace=False).tolist())
    probes = [{"i": int(i), "sp": int(df.iloc[i]["sp"]),
               "photo": f"probe/{i:06d}.jpg"} for i in probe_rows]
    pdir = f"{SHIP_DIR}/probe"
    os.makedirs(pdir, exist_ok=True)
    for i in probe_rows:
        shutil.copy(df.iloc[i]["photo"], f"{pdir}/{i:06d}.jpg")
    with open(f"{SHIP_DIR}/probes.json", "w") as fh:
        json.dump({"probes": probes}, fh, indent=1)
    print(f"\nprobe rows: {probe_rows}")

    zpath = shutil.make_archive(f"{OUT}/open_shard", "zip", SHIP_DIR)
    print(f"\nbundled -> {zpath} ({os.path.getsize(zpath):,} B)")
    for name in sorted(os.listdir(SHIP_DIR)):
        fp = f"{SHIP_DIR}/{name}"
        if os.path.isfile(fp):
            print(f"  {name:24s} {os.path.getsize(fp):>12,} B")
    return sizes


# %%
if __name__ == "__main__":
    run_stage_f()
