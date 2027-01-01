# %% [markdown]
# # Twin Paws demo assets
#
# The shard carries what the search needs. This carries what a human needs to
# look at: a thumbnail per pet, the breed and colour names, and a handful of
# full size dataset photos.
#
# The probe photos matter more than they look. The demo page's image
# preprocessing is a browser rewrite of what timm did on Kaggle, and nothing
# has ever checked it. Encoding a photo that is already in the index and
# confirming it retrieves its own row is the only test that covers
# preprocessing, the int8 encoder and the product quantisation search at once.
#
# Thumbnails are requested one per result card, twelve per search, so they never
# touch the 5 MB search budget. They only have to exist on the host.

# %%
import glob
import json
import os
import shutil

import pandas as pd

from twinpaws_core import *   # INLINE

# %%
THUMB = 64
QUALITY = 72
BUDGET_MB = 32.0          # approved ceiling; shrink rather than exceed it
FALLBACK = (48, 65)       # (pixels, quality) if the first pass is over budget

# PetIDs taken from the shipped meta.json, with the index position each one
# occupies. Hardcoded rather than recomputed here, so the probe check compares
# against the artifact that actually shipped and not a fresh derivation of it.
PROBES = []  # (PetID, index row, species). Competition rules bar publishing
             # records, so pick your own from the index you build.

OUTDIR = f"{OUT}/demo_assets"
THUMBDIR = f"{OUTDIR}/thumbs"
PROBEDIR = f"{OUTDIR}/probe"


# %% [markdown]
# ## Labels
#
# Breed and colour names live in their own CSVs next to the training data.

# %%
def build_labels(root):
    """Breed and colour names, keyed by the ids meta.json already carries."""
    out = {"breed": {}, "colour": {}}

    hits = glob.glob(os.path.join(root, "**", "breed_labels.csv"), recursive=True)
    if hits:
        b = pd.read_csv(hits[0])
        for _, r in b.iterrows():
            out["breed"][str(int(r["BreedID"]))] = str(r["BreedName"])
    else:
        print("  no breed_labels.csv found; cards will keep showing ids")

    hits = glob.glob(os.path.join(root, "**", "color_labels.csv"), recursive=True)
    if hits:
        c = pd.read_csv(hits[0])
        for _, r in c.iterrows():
            out["colour"][str(int(r["ColorID"]))] = str(r["ColorName"])
    else:
        print("  no color_labels.csv found; cards will keep showing ids")

    print(f"  labels: {len(out['breed'])} breeds, {len(out['colour'])} colours")
    return out


# %% [markdown]
# ## Thumbnails
#
# Square centre crop then resize, because the cards are square and a squashed
# pet reads as a broken image.

# %%
def write_thumbs(df, px, quality):
    """One thumbnail per pet, from the SAME photo the index was built from."""
    from PIL import Image

    shutil.rmtree(THUMBDIR, ignore_errors=True)
    os.makedirs(THUMBDIR)

    made = 0
    failed = 0
    for n, (_, r) in enumerate(df.iterrows()):
        try:
            im = Image.open(r["photo"]).convert("RGB")
            side = min(im.size)
            left = (im.width - side) // 2
            top = (im.height - side) // 2
            im = im.crop((left, top, left + side, top + side))
            im = im.resize((px, px), Image.LANCZOS)
            im.save(f"{THUMBDIR}/{r['PetID']}.jpg", "JPEG",
                    quality=quality, optimize=True)
            made += 1
        except Exception:
            # A handful of the starter photos are truncated. A missing thumbnail
            # degrades to a placeholder in the page, so it is not worth stopping.
            failed += 1
        if n and n % 4000 == 0:
            print(f"  {n}/{len(df)}")

    total = sum(os.path.getsize(f"{THUMBDIR}/{f}") for f in os.listdir(THUMBDIR))
    print(f"  {made} thumbnails at {px}px q{quality}, {failed} unreadable, "
          f"{total:,} B ({total / 1048576:.1f} MB), mean {total / max(made, 1):.0f} B")
    return total


# %% [markdown]
# ## Run

# %%
def run_export():
    root = find_data_root()
    df = load_profiles(root)

    print("labels:")
    labels = build_labels(root)
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/labels.json", "w", encoding="utf-8") as fh:
        json.dump(labels, fh, separators=(",", ":"), ensure_ascii=False)

    print(f"thumbnails at {THUMB}px:")
    px, q = THUMB, QUALITY
    total = write_thumbs(df, px, q)
    if total / 1048576 > BUDGET_MB:
        px, q = FALLBACK
        print(f"over the {BUDGET_MB:.0f} MB ceiling, redoing at {px}px q{q}:")
        total = write_thumbs(df, px, q)

    # Probe photos, full size, exactly as the index saw them.
    print("probes:")
    shutil.rmtree(PROBEDIR, ignore_errors=True)
    os.makedirs(PROBEDIR)
    by_id = dict(zip(df["PetID"], df["photo"]))
    probes = []
    for pid, i, sp in PROBES:
        src = by_id.get(pid)
        if not src or not os.path.exists(src):
            print(f"  MISSING {pid}, skipping")
            continue
        dst = f"{PROBEDIR}/{pid}.jpg"
        shutil.copy(src, dst)
        probes.append({"id": pid, "i": i, "sp": sp,
                       "bytes": os.path.getsize(dst)})
        print(f"  {pid} -> index row {i}, species {sp}, "
              f"{os.path.getsize(dst):,} B")
    with open(f"{OUTDIR}/probes.json", "w", encoding="utf-8") as fh:
        json.dump({"note": "each photo is already in the index at row i; "
                           "encoding it should retrieve row i near the top",
                   "thumb_px": px, "thumb_quality": q,
                   "probes": probes}, fh, indent=1)

    z = shutil.make_archive(f"{OUT}/demo_assets", "zip", OUTDIR)
    print(f"\nbundled -> {z} ({os.path.getsize(z):,} B, "
          f"{os.path.getsize(z) / 1048576:.1f} MB)")


# %%
if __name__ == "__main__":
    run_export()
