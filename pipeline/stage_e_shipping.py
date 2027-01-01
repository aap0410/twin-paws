# %% [markdown]
# # Twin Paws Stage E: the artifact set we actually ship
#
# Stages C, C2 and D measured *backbones*. They exported the encoder at its native
# feature width and applied the PCA projection afterwards, in float, on the host.
# That is not the thing that ships.
#
# The shipping design folds the projection into the encoder's final layer, because
# both are linear and a folded rotation costs zero extra bytes. Folding has a
# consequence nobody has tested: the projection is then quantized along with
# everything else. PCA directions are a rotation of a low-variance space, and int8
# has 256 levels to spend on them. They may not survive.
#
# Stage E builds the real artifact set and measures every shipped byte, then scores
# the true shipping path against the float-PCA path as its control.

# %% [markdown]
# ## What is built, and what each arm proves
#
# * `int8_1280_floatpca` - the Stage D winner exactly as measured: int8 backbone at
#   1280-d, PCA applied afterwards in float. This is the control. It is what the
#   93% figure referred to.
# * `int8_folded64` - the shipping encoder: backbone plus a 64-d projection head
#   carrying the PCA basis, exported and quantized as one model. If this matches the
#   control, folding is free as designed. If it does not, the budget line that said
#   "the rotation can cost nothing" is wrong and the rotation has to ship separately.
# * `int8_folded64_pq` - the shipping encoder with PQ-32 on top. This is the end of
#   the real pipeline and the number that belongs in the writeup.
#
# Every arm is scored on the same held-out queries with the same species filter.

# %%
from twinpaws_core import *   # INLINE

import json

BACKBONE = "mobilenetv2_100"
CALIB_N = 128
CALIB_BATCH = 16
ONNX_DIR = f"{OUT}/onnx_e"
SHIP_DIR = f"{OUT}/twinpaws_shard"
BUDGET_MB = 5.0
WASM_MB = 1.86
JSGLUE_MB = 0.02


def ensure_onnx():
    """Install every ONNX dependency up front.

    Stage C died seven minutes into a run because only onnxruntime was checked and
    torch.onnx.export then wanted onnxscript. Check all of them before any work.
    """
    import importlib.util
    import subprocess
    missing = [m for m in ("onnx", "onnxruntime", "onnxscript")
               if importlib.util.find_spec(m) is None]
    if not missing:
        try:
            from onnxruntime.quantization import quantize_static  # noqa: F401
        except Exception:
            missing.append("onnxruntime")
    if missing:
        print(f"installing {', '.join(missing)}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing],
                       check=True)
    else:
        print("onnx dependencies already present")


# %% [markdown]
# ## The two modules: bare backbone, and backbone with the basis folded in

# %%
def bare_backbone(model):
    """The encoder at its native feature width, as Stages C and D exported it."""
    import torch.nn as nn

    class Bare(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)

    return Bare(model)


def folded_backbone(model, mu, W):
    """Backbone with the PCA basis folded into a final linear layer.

    `W` is (feat, EMB_DIM) and `mu` is the training mean. The layer computes
    (f - mu) @ W, which is exactly what the host did in float, so the only
    difference between this and the control is that these weights now pass
    through quantization.
    """
    import torch
    import torch.nn as nn

    class Folded(nn.Module):
        def __init__(self, m, mu, W):
            super().__init__()
            self.m = m
            self.proj = nn.Linear(W.shape[0], W.shape[1], bias=True)
            with torch.no_grad():
                # nn.Linear computes x @ weight.T + bias, so weight is (out, in).
                self.proj.weight.copy_(torch.from_numpy(W.T.copy()))
                # Folding the mean subtraction into the bias: (f - mu) @ W = f @ W - mu @ W
                self.proj.bias.copy_(torch.from_numpy((-mu @ W).copy()))

        def forward(self, x):
            return self.proj(self.m(x))

    return Folded(model, mu, W)


def export_onnx(module, path, size, opset=17):
    """Export at batch 1 with a dynamic batch axis, TorchScript path.

    torch 2.9 defaults to the dynamo exporter, which needs onnxscript; prefer
    dynamo=False and fall back only if this torch does not accept the argument.
    """
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    module.eval()
    kw = dict(input_names=["x"], output_names=["y"],
              dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
              opset_version=opset)
    dummy = torch.zeros(1, 3, size, size)
    try:
        torch.onnx.export(module, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(module, dummy, path, **kw)
    return os.path.getsize(path)


def quantize_int8(src, dst, calib):
    """Static int8, QDQ, per-channel weights, MinMax: the Stage D recipe exactly."""
    from onnxruntime.quantization import (
        quantize_static, CalibrationDataReader, CalibrationMethod,
        QuantType, QuantFormat)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, batches):
            self.it = iter([{"x": b} for b in batches])

        def get_next(self):
            return next(self.it, None)

    prepped = src.replace(".onnx", ".prep.onnx")
    if not os.path.exists(prepped):
        quant_pre_process(src, prepped, skip_symbolic_shape=True)
    quantize_static(
        prepped, dst, Reader(calib),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax)
    return os.path.getsize(dst)


def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def retrieve(qv, dbv, kmax, species_q, species_db, dedup=True):
    """Stage B's shipping configuration, copied verbatim from Stage D.

    Same species only, and near-duplicates excluded: a query whose own photo sits
    in the index would otherwise take its own top-1 slot. Vectors must already be
    L2-normalised by the caller, as in Stage D, so every arm is scored by exactly
    the same function the backbone comparison used.
    """
    s = qv @ dbv.T
    s = np.where(species_db[None, :] == species_q[:, None], s, -np.inf)
    if dedup:
        s = np.where(s > 0.999, -np.inf, s)
    return rank_by_scores(s, kmax)


# %% [markdown]
# ## One decode pass, two sessions
#
# The basis has to exist before the folded model can be built, and the folded model
# has to exist before the full pass can run it. Fitting the basis on the whole index
# would mean decoding everything twice, about 45 minutes on a Kaggle CPU.
#
# A 64-d basis does not need 13,652 samples to be estimated. It is fitted on a 3,000
# photo sample drawn from the index set only, never from the held-out queries, and
# the same basis is then used by both arms, so no comparison ever crosses two
# independently fitted bases. That was the Stage C bug and it is not repeated here.

# %%
def fit_basis(df, idx_pos, sess, tf, n=3000):
    """Fit the PCA basis on an index-only sample of bare int8 features."""
    import torch

    take = RNG.choice(idx_pos, size=min(n, len(idx_pos)), replace=False)
    sub = df.iloc[np.sort(take)]
    feats, ok = [], []
    t0 = time.time()
    for xb, _h, keep in photo_loader(sub, tf):
        feats.append(sess.run(None, {"x": xb.numpy().astype(np.float32)})[0])
        ok.append(keep)
    F = np.concatenate(feats).astype(np.float64)
    print(f"basis sample: {len(F)} photos in {time.time() - t0:.0f}s")

    mu = F.mean(0)
    ev, V = np.linalg.eigh(np.cov((F - mu).T))
    order = np.argsort(-ev)
    W = V[:, order][:, :EMB_DIM]
    kept = ev[order][:EMB_DIM].sum() / ev.sum()
    print(f"basis: {F.shape[1]} -> {EMB_DIM}, {kept:.1%} of variance retained")
    return mu.astype(np.float32), W.astype(np.float32)


def embed_shipping(df, sess_bare, sess_folded, tf):
    """One pass, both sessions per batch, so photos are decoded once."""
    import torch

    bare, folded, ok = [], [], []
    t0, seen = time.time(), 0
    for xb, _h, keep in photo_loader(df, tf):
        arr = xb.numpy().astype(np.float32)
        bare.append(sess_bare.run(None, {"x": arr})[0])
        folded.append(sess_folded.run(None, {"x": arr})[0])
        ok.append(keep)
        seen += len(arr)
        if seen % (BATCH * 40) < BATCH:
            print(f"  {seen}/{len(df)}  {seen / max(time.time() - t0, 1e-9):.0f} img/s",
                  flush=True)
    return (np.concatenate(bare), np.concatenate(folded), np.concatenate(ok))


# %% [markdown]
# ## Write the shard, and count every byte that leaves the server

# %%
def write_shard(df_idx, emb64, codes, books, manifest_extra):
    """Write the artifact set and measure it. No estimates survive this function."""
    os.makedirs(SHIP_DIR, exist_ok=True)
    sizes = {}

    p = f"{SHIP_DIR}/codes.u8.bin"
    codes.astype(np.uint8).tofile(p)
    sizes["codes"] = os.path.getsize(p)

    p = f"{SHIP_DIR}/codebook.f16.bin"
    np.asarray(books, dtype=np.float16).tofile(p)
    sizes["codebook"] = os.path.getsize(p)

    meta = {
        "pets": [
            {
                "i": int(i),
                "id": str(r.get("PetID", i)),
                "sp": int(r["Type"]),
                "b1": int(r["Breed1"]),
                "age": int(r["Age"]),
                "c1": int(r["Color1"]),
            }
            for i, (_, r) in enumerate(df_idx.iterrows())
        ],
        **manifest_extra,
    }
    p = f"{SHIP_DIR}/meta.json"
    with open(p, "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    sizes["meta_json"] = os.path.getsize(p)

    # meta.json is text and does compress, unlike the codes. Report both, because
    # the wire cost is the compressed one and the budget should use it.
    import gzip
    raw = open(p, "rb").read()
    sizes["meta_json_gz"] = len(gzip.compress(raw, 9))
    return sizes


# %% [markdown]
# ## Run

# %%
def _materialize(df, idx_pos, lab=None):
    """Everything that needs torch and onnxruntime: export, quantize, embed.

    Separated so the self-test can replace it wholesale. The scoring, the byte
    count and the reporting below are then the same code in both paths, which is
    the only reason the self-test proves anything about the real run.
    """
    if SELFTEST:
        return _materialize_fake(df, idx_pos)

    ensure_onnx()
    import torch

    model, tf, cfg, dev = make_encoder(BACKBONE)
    size = cfg["input_size"][1]

    os.makedirs(ONNX_DIR, exist_ok=True)
    f_bare = f"{ONNX_DIR}/bare_fp32.onnx"
    q_bare = f"{ONNX_DIR}/bare_int8.onnx"
    b_fp32 = export_onnx(bare_backbone(model), f_bare, size)

    calib = []
    for xb, _h, _ok in photo_loader(df.head(CALIB_N), tf):
        for i in range(0, len(xb), CALIB_BATCH):
            calib.append(xb[i:i + CALIB_BATCH].numpy().astype(np.float32))
    print(f"calibration: {CALIB_N} real photos in {len(calib)} batches")
    b_int8 = quantize_int8(f_bare, q_bare, calib)
    print(f"bare: fp32 {b_fp32 / 1e6:.2f} MB, int8 {b_int8 / 1e6:.2f} MB "
          f"({b_int8 / b_fp32:.0%} of fp32)")

    sess_bare = ort_session(q_bare)
    sess_bare_fp32 = ort_session(f_bare)

    probe = next(iter(photo_loader(df.head(8), tf, workers=0)))[0]
    with torch.no_grad():
        ref = model(probe.to(dev)).float().cpu().numpy()
    arr8 = probe.numpy().astype(np.float32)
    got = sess_bare_fp32.run(None, {"x": arr8})[0]
    smoke = float(np.mean(np.sum(l2n(ref) * l2n(got), axis=1)))
    print(f"CONTROL onnx_fp32 vs torch on 8 images: cosine {smoke:.6f}")
    assert smoke > 0.99, f"export is broken before anything else runs: {smoke}"

    mu, W = fit_basis(df, idx_pos, sess_bare, tf)

    f_fold = f"{ONNX_DIR}/folded_fp32.onnx"
    q_fold = f"{ONNX_DIR}/folded_int8.onnx"
    g_fp32 = export_onnx(folded_backbone(model, mu, W), f_fold, size)
    g_int8 = quantize_int8(f_fold, q_fold, calib)
    print(f"folded: fp32 {g_fp32 / 1e6:.2f} MB, int8 {g_int8 / 1e6:.2f} MB "
          f"({g_int8 / g_fp32:.0%} of fp32)")
    print(f"folding the {W.shape[0]}x{W.shape[1]} basis costs "
          f"{(g_int8 - b_int8) / 1e6:.3f} MB over the bare int8 encoder")

    # The fold is checked in float, before quantization can be blamed for anything.
    bare_probe = sess_bare_fp32.run(None, {"x": arr8})[0]
    fold_probe = ort_session(f_fold).run(None, {"x": arr8})[0]
    expect = (bare_probe - mu) @ W
    fold_err = float(np.max(np.abs(fold_probe - expect)))
    print(f"FOLD CHECK fp32, max abs error vs (f - mu) @ W: {fold_err:.2e}")
    assert fold_err < 1e-3, f"the fold is not the projection it claims to be: {fold_err}"

    print("\nembedding every photo once, two int8 sessions per batch", flush=True)
    bare_all, fold_all, ok = embed_shipping(df, sess_bare, ort_session(q_fold), tf)
    return dict(bare=bare_all, fold=fold_all, ok=ok, mu=mu, W=W,
                bare_int8=b_int8, enc_int8=g_int8, fold_err=fold_err, smoke=smoke)


def _materialize_fake(df, idx_pos):
    """Fabricated stand-in for the model path, for the offline self-test.

    The fake features carry a species direction and a per-breed direction, so the
    criteria the test checks have real signal to lose. The folded arm is the true
    projection plus a small perturbation, standing in for quantization of the head.
    """
    n, feat = len(df), 1280
    bare = RNG.normal(size=(n, feat)).astype(np.float32)
    bare[:, :8] += 3.0 * (df["Type"].to_numpy()[:, None] == 1)
    key = df["Breed1"].to_numpy()
    codes = {b: RNG.normal(size=16) * 4.0 for b in np.unique(key)}
    bare[:, 8:24] += np.stack([codes[b] for b in key]).astype(np.float32)

    F = bare[idx_pos].astype(np.float64)
    mu = F.mean(0)
    ev, V = np.linalg.eigh(np.cov((F - mu).T))
    W = V[:, np.argsort(-ev)][:, :EMB_DIM]
    mu, W = mu.astype(np.float32), W.astype(np.float32)

    proj = (bare - mu) @ W
    fold = (proj + RNG.normal(size=proj.shape).astype(np.float32)
            * 0.05 * proj.std()).astype(np.float32)
    return dict(bare=bare, fold=fold, ok=np.ones(n, bool), mu=mu, W=W,
                bare_int8=2_470_000, enc_int8=2_552_000, fold_err=1e-7, smoke=1.0)


def run_stage_e():
    root = find_data_root()
    df = load_profiles(root)
    lab = build_labels(df)

    # The split is decided before the basis is fitted, so the basis never sees a
    # held-out query.
    n = len(df)
    perm = RNG.permutation(n)
    q_pos = np.sort(perm[:N_QUERIES])
    idx_pos = np.sort(perm[N_QUERIES:])

    M = _materialize(df, idx_pos, lab)
    bare_all, fold_all, ok = M["bare"], M["fold"], M["ok"]
    mu, W = M["mu"], M["W"]

    keep = np.where(ok)[0]
    pos = {int(v): i for i, v in enumerate(keep)}
    q_keep = np.array([pos[v] for v in q_pos if v in pos])
    i_keep = np.array([pos[v] for v in idx_pos if v in pos])
    print(f"index {len(i_keep)} pets, {len(q_keep)} held-out queries")

    sp = df["Type"].to_numpy()[keep]

    # precision_at_k indexes labels by global dataframe position, while retrieve
    # returns positions inside the index array. Stage D mapped one to the other
    # before scoring; the same mapping is needed here or every label lookup lands
    # on an unrelated pet and all five criteria read as the random baseline.
    g_idx = keep[i_keep]     # global row of each index entry
    g_q = keep[q_keep]       # global row of each query

    ctrl = ((bare_all - mu) @ W).astype(np.float32)   # Stage D's winner, float PCA
    ship = fold_all.astype(np.float32)                # the shipping encoder
    books = pq_train(ship[i_keep], PQ_M, PQ_NCENT, RNG)
    codes = pq_encode(ship[i_keep], books)
    ship_pq = pq_decode(codes, books).astype(np.float32)

    # Normalised once, here, exactly as Stage D did before scoring.
    arms = {
        "int8_1280_floatpca": (l2n(ctrl[q_keep]), l2n(ctrl[i_keep])),
        "int8_folded64": (l2n(ship[q_keep]), l2n(ship[i_keep])),
        "int8_folded64_pq": (l2n(ship[q_keep]), l2n(ship_pq)),
    }

    results = {}
    print("\n=== precision@1, held-out queries ===")
    hdr = f"{'arm':<24}" + "".join(f"{c:>16}" for c in CRITERIA)
    print(hdr)
    print("-" * len(hdr))
    for name, (q, d) in arms.items():
        rank = retrieve(q, d, 10, sp[q_keep], sp[i_keep])
        m = precision_at_k(g_idx[rank], g_q, lab)
        results[name] = m
        print(f"{name:<24}" + "".join(f"{m[c + '@1']:>16.3f}" for c in CRITERIA))

    rb = baseline_random(len(i_keep), g_q, 10, RNG,
                         species=sp[i_keep], q_species=sp[q_keep])
    mb = precision_at_k(g_idx[np.asarray(rb)], g_q, lab)
    results["random_same_species"] = mb
    print(f"{'random_same_species':<24}"
          + "".join(f"{mb[c + '@1']:>16.3f}" for c in CRITERIA))

    cos = float(np.mean(np.sum(l2n(ctrl[q_keep]) * l2n(ship[q_keep]), axis=1)))
    r1 = retrieve(*arms["int8_1280_floatpca"], 10, sp[q_keep], sp[i_keep])
    r2 = retrieve(*arms["int8_folded64"], 10, sp[q_keep], sp[i_keep])
    same = float(np.mean(r1[:, 0] == r2[:, 0]))
    print(f"\nfolded vs float-PCA control: cosine {cos:.4f}, "
          f"top-1 identical {same:.1%}")

    def kept(metric):
        base, hi = mb[metric], results["int8_1280_floatpca"][metric]
        lo = results["int8_folded64_pq"][metric]
        return (lo - base) / (hi - base) if hi > base else float("nan")

    keptfrac = kept("same_breed@1")
    print(f"share of the control's lift kept by the full shipping path "
          f"(same_breed@1): {keptfrac:.0%}")

    sizes = write_shard(df.iloc[keep[i_keep]], ship[i_keep], codes, books,
                        {"dim": EMB_DIM, "m": PQ_M, "ncent": PQ_NCENT,
                         "backbone": BACKBONE})
    sizes["encoder_int8"] = M["enc_int8"]
    sizes["bare_int8"] = M["bare_int8"]

    wire = (sizes["encoder_int8"] + sizes["codebook"] + sizes["codes"]
            + sizes["meta_json_gz"]) / 1e6 + WASM_MB + JSGLUE_MB
    fixed = (sizes["encoder_int8"] + sizes["codebook"]) / 1e6 + WASM_MB + JSGLUE_MB
    per_pet = (sizes["codes"] + sizes["meta_json_gz"]) / len(i_keep)
    ceiling = int((BUDGET_MB - fixed) * 1e6 / per_pet)

    print("\n=== measured payload ===")
    for k in ("encoder_int8", "codebook", "codes", "meta_json", "meta_json_gz"):
        print(f"  {k:<16} {sizes[k]:>12,} B")
    print(f"  {'ORT Web wasm':<16} {int(WASM_MB * 1e6):>12,} B  (brotli, Stage B)")
    print(f"  {'ORT Web js':<16} {int(JSGLUE_MB * 1e6):>12,} B")
    print(f"\n  total at {len(i_keep)} pets: {wire:.2f} MB of a {BUDGET_MB:.1f} MB "
          f"budget (headroom {BUDGET_MB - wire:.2f} MB)")
    print(f"  per pet: {per_pet:.1f} B  ->  ceiling ~{ceiling:,} pets per shard")

    out = {"precision": results, "sizes": sizes, "kept_same_breed": keptfrac,
           "fold": {"fp32_max_err": M["fold_err"], "cosine_vs_control": cos,
                    "top1_identical": same, "control_smoke": M["smoke"]},
           "payload": {"total_mb": wire, "fixed_mb": fixed,
                       "per_pet_bytes": per_pet, "ceiling": ceiling},
           "n_index": len(i_keep), "n_queries": len(q_keep)}
    with open(f"{OUT}/stage_e_results.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"\nwrote results to {OUT}/stage_e_results.json")
    print(f"wrote shard to {SHIP_DIR}")

    # Bundle everything the browser demo needs into one file. An uncommitted
    # interactive session loses /kaggle/working when it stops, and the first
    # Stage E run was lost exactly that way, so the bundle is written here
    # rather than added by hand after the run.
    import glob
    import shutil

    bdir = f"{OUT}/bundle"
    shutil.rmtree(bdir, ignore_errors=True)
    os.makedirs(bdir)
    picked = (
        sorted(glob.glob(f"{SHIP_DIR}/*"))
        + sorted(glob.glob(f"{ONNX_DIR}/*int8*.onnx"))
        + [f"{OUT}/stage_e_results.json"]
    )
    for src in picked:
        shutil.copy(src, bdir)
    zpath = shutil.make_archive(f"{OUT}/stage_e_bundle", "zip", bdir)
    print(f"\nbundled {len(picked)} files -> {zpath} ({os.path.getsize(zpath):,} B)")
    for name in sorted(os.listdir(bdir)):
        print(f"  {name:28s} {os.path.getsize(f'{bdir}/{name}'):>12,} B")
    return out


# %% [markdown]
# ## Run
#
# Guarded, unlike Stage D's bare call. In a Kaggle notebook `__name__` is
# `"__main__"` so this runs; when `selftest.py` imports the module to patch OUT and
# SHIP_DIR first, it does not, which stops the self-test from doing a full run at
# import time and then a second one against the right paths.

# %%
if __name__ == "__main__":
    run_stage_e()
