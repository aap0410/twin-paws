"""Shared core for the Twin Paws Kaggle notebooks.

Single source of truth for data loading, the product quantizer, the label ground
truth, the baselines and the encoder. Stage A and Stage B both use it, so a fix
lands in one place. `build_notebook.py` inlines this file into each notebook, since
Kaggle notebooks cannot import a local module.

Do not duplicate anything from here into a stage file.
"""
import os, sys, json, time, glob, math
import numpy as np
import pandas as pd

SEED = 11
RNG = np.random.default_rng(SEED)

EMB_DIM = 64          # settled in PAYLOAD_BUDGET.md finding 5
PQ_M = 32             # bytes per vector
PQ_NCENT = 256
N_QUERIES = 1000      # held out from the index
IMG_SIZE = 224
BATCH = 64
MAX_PETS = None       # set to e.g. 3000 for a fast smoke run

# Corrected 2026-12-31: timm with num_classes=0 keeps conv_head and returns 1024-d,
# so the deployed int8 encoder is ~1.52 MB, not the 0.93 MB first costed.
ENCODER_MB = 1.52
WASM_MB = 1.86

SELFTEST = os.environ.get("TWINPAWS_SELFTEST") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."


def find_data_root():
    """Locate the adoption-prediction tree without hard-coding the mount path.

    The hackathon mounts the two starter competitions as subfolders, but the exact
    parent name has changed before and this notebook should not break when it does.
    """
    if SELFTEST:
        return os.environ["TWINPAWS_FAKE_ROOT"]
    cands = sorted(set(
        os.path.dirname(p) for p in
        glob.glob("/kaggle/input/**/train/train.csv", recursive=True)
    ))
    cands = [os.path.dirname(c) for c in cands]
    cands = [c for c in cands if os.path.isdir(os.path.join(c, "train_images"))]
    if not cands:
        listing = "\n".join(sorted(glob.glob("/kaggle/input/*"))) or "(nothing mounted)"
        raise SystemExit(
            "Could not find train/train.csv next to train_images/ under /kaggle/input.\n"
            "Add the PetFinder.my AI Fur Good competition data to this notebook.\n"
            f"Currently mounted:\n{listing}"
        )
    if len(cands) > 1:
        print("Several candidates, taking the first:", cands)
    return cands[0]


def load_profiles(root):
    """Return one row per pet that has at least one photo, with its first photo path."""
    df = pd.read_csv(os.path.join(root, "train", "train.csv"))
    img_dir = os.path.join(root, "train_images")

    # Photos are named {PetID}-{n}.jpg, 1-indexed, several per pet. Take photo 1,
    # which PetFinder shows as the profile photo, so the index matches what a visitor
    # would have seen on the listing.
    first = {}
    for p in glob.glob(os.path.join(img_dir, "*-1.jpg")):
        pid = os.path.basename(p)[:-6]
        first[pid] = p
    df["photo"] = df["PetID"].map(first)
    before = len(df)
    df = df[df["photo"].notna()].reset_index(drop=True)
    print(f"profiles: {before} rows, {len(df)} with a photo 1 on disk")

    if MAX_PETS:
        df = df.sample(n=min(MAX_PETS, len(df)), random_state=SEED).reset_index(drop=True)
        print(f"  subsampled to {len(df)} for a fast run")
    return df


#
# Copied from `payload/pq_budget.py` so this notebook is self-contained on Kaggle.
# Same code, so the real-embedding numbers are comparable to the surrogate sweep
# line for line.


def kmeans(x, k, iters, rng):
    n = x.shape[0]
    idx = [int(rng.integers(n))]
    d2 = ((x - x[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        p = d2 / max(d2.sum(), 1e-12)
        j = int(rng.choice(n, p=p))
        idx.append(j)
        d2 = np.minimum(d2, ((x - x[j]) ** 2).sum(1))
    c = x[idx].copy()
    for _ in range(iters):
        a = np.argmin((c ** 2).sum(1)[None, :] - 2.0 * (x @ c.T), axis=1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def pq_train(x, m, ncent, rng, iters=12, sample=8000):
    n, d = x.shape
    assert d % m == 0, f"D={d} must divide by m={m}"
    sub = d // m
    s = x[rng.choice(n, size=min(sample, n), replace=False)]
    return [kmeans(s[:, i * sub:(i + 1) * sub], ncent, iters, rng) for i in range(m)]


def pq_encode(x, books, chunk=4096):
    m = len(books)
    sub = x.shape[1] // m
    out = np.empty((x.shape[0], m), dtype=np.uint8)
    for i, c in enumerate(books):
        cn = (c ** 2).sum(1)
        for a in range(0, x.shape[0], chunk):
            xs = x[a:a + chunk, i * sub:(i + 1) * sub]
            out[a:a + chunk, i] = np.argmin(cn[None, :] - 2.0 * (xs @ c.T), axis=1)
    return out


def pq_decode(codes, books):
    return np.concatenate([books[i][codes[:, i]] for i in range(len(books))], axis=1)


def pca_rotation(x, m):
    """Parametric OPQ: PCA, then round-robin dimensions into subspaces by descending
    variance so each subspace carries comparable variance. Finding 2 of the budget
    test: without this, PQ collapses on embedding-shaped data.

    Note for anyone tempted to delete the eigendecomposition as redundant here: the
    input has already been PCA-projected in run(), so the rotation found below is
    close to the identity and it is the round-robin PERMUTATION that does the work.
    Both are needed if this function is ever called on unprojected features."""
    xc = x - x.mean(0)
    ev, V = np.linalg.eigh(np.cov(xc.T))
    V = V[:, np.argsort(-ev)]
    d = x.shape[1]
    sub = d // m
    perm = np.empty(d, dtype=int)
    slot = 0
    for i in range(sub):
        for j in range(m):
            perm[j * sub + i] = slot
            slot += 1
    return V[:, perm].astype(np.float32)


def intrinsic_dim(x):
    ev = np.clip(np.linalg.eigvalsh(np.cov(x.T)), 0, None)
    return float((ev.sum() ** 2) / (ev ** 2).sum())


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


#
# Retrieval has objective ground truth here, which is the whole reason this concept
# was chosen over predicting Pawpularity. Every profile already carries species,
# breed, colour and age. So "did we return a pet that looks like the query" is
# measurable without any new annotation.
#
# Each criterion is reported separately rather than rolled into one score. A single
# composite number would hide which part of the similarity the model learned, and
# the species signal is easy enough that it would flatter the result.
#
# Three baselines, because a retrieval number with nothing to beat says nothing:
#
# - `random`: any pet. Floor.
# - `same_species`: a random pet of the same species. This is the baseline that
#   matters. Beating `random` only proves the model tells cats from dogs.
# - `colour_hist`: nearest neighbour on a 4x4x4 RGB histogram. A real visual
#   baseline that costs nothing, since it is computed in the same image pass.


def build_labels(df):
    """Colour columns use 0 for 'no colour recorded', so drop zeros rather than
    treating 0 as a shared colour, which would make every sparse profile match."""
    colours = [set(c for c in row if c != 0) for row in
               df[["Color1", "Color2", "Color3"]].to_numpy()]
    return dict(
        species=df["Type"].to_numpy(),
        breed=df["Breed1"].to_numpy(),
        colours=colours,
        age=df["Age"].to_numpy().astype(float),
    )


def relevance(lab, qi, ci):
    """Is candidate ci a plausible lookalike for query qi, per criterion."""
    same_species = lab["species"][qi] == lab["species"][ci]
    qb, cb = lab["breed"][qi], lab["breed"][ci]
    same_breed = bool(qb == cb and qb != 0)
    colour = bool(lab["colours"][qi] & lab["colours"][ci])
    qa, ca = lab["age"][qi], lab["age"][ci]
    age_close = abs(math.log1p(max(qa, 0)) - math.log1p(max(ca, 0))) < 0.5
    return dict(
        same_species=bool(same_species),
        same_breed=same_breed,
        colour_overlap=colour,
        age_close=bool(age_close),
        visual_match=bool(same_species and (same_breed or colour)),
    )


CRITERIA = ["same_species", "same_breed", "colour_overlap", "age_close", "visual_match"]


def precision_at_k(ranking, q_idx, lab, ks=(1, 5, 10)):
    """ranking[i] is candidate indices for query q_idx[i], best first, self excluded."""
    out = {}
    for k in ks:
        acc = {c: [] for c in CRITERIA}
        for i, qi in enumerate(q_idx):
            hits = {c: 0 for c in CRITERIA}
            for ci in ranking[i][:k]:
                r = relevance(lab, qi, ci)
                for c in CRITERIA:
                    hits[c] += r[c]
            for c in CRITERIA:
                acc[c].append(hits[c] / k)
        for c in CRITERIA:
            out[f"{c}@{k}"] = float(np.mean(acc[c]))
    return out


def rank_by_scores(scores, kmax):
    """Top-kmax column indices per row, descending score."""
    part = np.argpartition(-scores, kth=min(kmax, scores.shape[1] - 1), axis=1)[:, :kmax]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def baseline_random(n_db, q_idx, kmax, rng, species=None, q_species=None):
    r = []
    for i in range(len(q_idx)):
        if species is None:
            pool = np.arange(n_db)
        else:
            pool = np.flatnonzero(species == q_species[i])
        r.append(rng.choice(pool, size=min(kmax, len(pool)), replace=False))
    return np.array(r)


#
# MobileNetV3-Small backbone, ImageNet weights, classifier head removed. The budget
# test priced this at 0.93 MB as int8 with a 64-d projection, so it is the model the
# payload numbers assume.
#
# These are frozen ImageNet features with PCA on top. That is deliberate for Stage A:
# it establishes the geometry and a floor for retrieval quality. Stage B learns a
# supervised metric on top of these same frozen features, which is where the
# retrieval numbers should actually improve, and reuses this cache so the photos are
# only ever decoded once.


DEFAULT_BACKBONE = "mobilenetv3_small_100"


def make_encoder(name=DEFAULT_BACKBONE):
    """The frozen encoder, its transform and the device. Shared by every stage.

    The name is a parameter because Stage D compares backbones, and every stage
    before it called this with no argument, so the default keeps them identical.
    Each model carries its own input size, mean and std, so a stage that compares
    backbones must decode the photos once per backbone with that model's own
    transform rather than sharing one pass.
    """
    import torch
    import timm

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")
    try:
        model = timm.create_model(name, pretrained=True, num_classes=0)
    except Exception as e:
        raise SystemExit(
            "Could not fetch pretrained weights. Turn Internet on for this notebook "
            "(Settings panel, right side) or attach a timm weights dataset.\n"
            f"Underlying error: {e}"
        )
    model.eval().to(dev)
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    # num_features says 576, but num_classes=0 keeps conv_head and the tensor that
    # comes out is 1024-d. Reporting only num_features is what produced the wrong
    # encoder size in PAYLOAD_BUDGET.md, so print what actually comes out.
    with torch.no_grad():
        probe = model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(dev)).shape[1]
    print(f"{name}: feature dim {probe} (model.num_features reports "
          f"{model.num_features}), transform: {cfg}")
    return model, tf, cfg, dev


def photo_loader(df, tf, workers=2, pin=False):
    """One decode pass over the profile photos. Yields (image, colour hist, ok).

    Decoding is the bottleneck at roughly 74 img/s, so any stage that needs several
    encoders should run them all inside a single pass over this loader rather than
    paying for the JPEGs more than once.
    """
    import torch
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image

    class DS(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            # A handful of the starter photos are truncated. Returning a flag beats
            # crashing the run 12,000 images in.
            try:
                im = Image.open(self.paths[i]).convert("RGB")
            except Exception:
                return torch.zeros(3, IMG_SIZE, IMG_SIZE), torch.zeros(64), 0
            small = np.asarray(im.resize((64, 64)))
            h, _ = np.histogramdd(
                small.reshape(-1, 3), bins=(4, 4, 4),
                range=((0, 256), (0, 256), (0, 256)))
            h = (h / max(h.sum(), 1)).ravel()
            return tf(im), torch.from_numpy(h.astype(np.float32)), 1

    return DataLoader(DS(df["photo"].tolist()), batch_size=BATCH, shuffle=False,
                      num_workers=workers, pin_memory=pin)


def embed_photos(df):
    import torch

    model, tf, cfg, dev = make_encoder()
    dl = photo_loader(df, tf, pin=(dev == "cuda"))
    feats, hists, oks, t0 = [], [], [], time.time()
    with torch.no_grad():
        for bi, (x, h, ok) in enumerate(dl):
            feats.append(model(x.to(dev)).float().cpu().numpy())
            hists.append(h.numpy())
            oks.append(ok.numpy())
            if bi % 25 == 0:
                done = (bi + 1) * BATCH
                print(f"  {done}/{len(df)}  {done / max(time.time() - t0, 1e-9):.0f} img/s",
                      flush=True)
    return (np.concatenate(feats), np.concatenate(hists),
            np.concatenate(oks).astype(bool))
