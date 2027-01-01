// Twin Paws: client side lookalike retrieval.
//
// Everything here must match what Stage E measured on Kaggle, or the numbers in
// RESULTS.md describe a different system than the one a judge will click.
// Two details are easy to get wrong and both are load bearing:
//
//   1. Product quantisation was trained and applied to the RAW folded vectors.
//      The L2 normalisation happens AFTER decoding, so a reconstructed vector's
//      norm depends on its own codes. That is why scoring needs two lookup
//      tables, not one.
//   2. The index is filtered to the species the user picked, and anything
//      scoring above 0.999 is dropped, which is how Stage B excluded a photo
//      retrieving itself. Both rules are copied from the measured configuration.

const SHARD = "shard/";
const IMG = 224;
const CROP_PCT = 0.875;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const TOPK = 12;
const DEDUP = 0.999;

const $ = (id) => document.getElementById(id);
const state = {
  meta: null, codes: null, book: null, sqTable: null,
  sp: null, dim: 0, m: 0, sub: 0, n: 0,
  session: null, inputName: "x", bytes: 0, ready: false,
};

function say(msg, bad) {
  const el = $("status");
  el.textContent = msg;
  el.classList.toggle("bad", !!bad);
}

const fmtBytes = (b) => (b / 1048576).toFixed(2) + " MB";
const ms = (t) => (t < 1 ? t.toFixed(2) : Math.round(t)) + " ms";

// --- float16 ---------------------------------------------------------------
// The codebook ships as float16 to halve its size. Safari only shipped
// Float16Array recently, so decode the bits rather than depend on it.
function f16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i];
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) out[i] = s * Math.pow(2, -14) * (f / 1024);
    else if (e === 31) out[i] = f ? NaN : s * Infinity;
    else out[i] = s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return out;
}

// --- load ------------------------------------------------------------------
async function grab(name) {
  const r = await fetch(SHARD + name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  const buf = await r.arrayBuffer();
  state.bytes += buf.byteLength;
  return buf;
}

async function loadShard() {
  const t0 = performance.now();
  const [metaBuf, codesBuf, bookBuf] = await Promise.all([
    grab("meta.json"), grab("codes.u8.bin"), grab("codebook.f16.bin"),
  ]);

  state.meta = JSON.parse(new TextDecoder().decode(metaBuf));
  const pets = state.meta.pets;
  state.n = pets.length;
  state.dim = state.meta.dim;
  state.m = state.meta.m;
  state.sub = state.dim / state.m;

  state.codes = new Uint8Array(codesBuf);
  state.book = f16(new Uint16Array(bookBuf));

  // The manifest is the authority on shape. If a shard is ever rebuilt with a
  // different M or dim, fail loudly here instead of returning quiet nonsense.
  const wantCodes = state.n * state.m;
  const wantBook = state.m * state.meta.ncent * state.sub;
  if (state.codes.length !== wantCodes)
    throw new Error(`codes: have ${state.codes.length}, manifest implies ${wantCodes}`);
  if (state.book.length !== wantBook)
    throw new Error(`codebook: have ${state.book.length}, manifest implies ${wantBook}`);

  // Squared norm of every centroid. Query independent, so pay for it once.
  state.sqTable = new Float32Array(state.m * state.meta.ncent);
  for (let i = 0; i < state.m; i++) {
    for (let c = 0; c < state.meta.ncent; c++) {
      let s = 0;
      const off = (i * state.meta.ncent + c) * state.sub;
      for (let t = 0; t < state.sub; t++) s += state.book[off + t] ** 2;
      state.sqTable[i * state.meta.ncent + c] = s;
    }
  }

  state.sp = new Uint8Array(state.n);
  for (let j = 0; j < state.n; j++) state.sp[j] = pets[j].sp;

  const sl = $("sourceline");
  if (sl && state.meta.license_name) {
    sl.innerHTML = `Index photos from ${state.meta.source}, each one carrying a `
      + `<a href="${state.meta.license}" target="_blank" rel="noopener noreferrer">`
      + `${state.meta.license_name}</a> licence. Photographers are credited on every card.`;
  }
  $("dIndex").textContent =
    `${state.n.toLocaleString()} pets, ${state.m} B each, ${state.meta.backbone}`;
  return performance.now() - t0;
}

async function loadEncoder() {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;
  const buf = await grab("folded_int8.onnx");
  state.session = await ort.InferenceSession.create(buf, {
    executionProviders: ["wasm"], graphOptimizationLevel: "all",
  });
  state.inputName = state.session.inputNames[0];
  return performance.now() - t0;
}

// --- preprocessing ---------------------------------------------------------
// timm resolved this model to: resize the short side to 224/0.875 = 256 with
// bicubic, centre crop 224, then normalise. Cropping the centre square of side
// min(w,h)*0.875 straight to 224 is the same geometry in one draw. The browser
// resamples bilinearly rather than bicubically, which is the one place this
// path knowingly differs from the Kaggle pipeline.
function preprocess(img) {
  const side = Math.min(img.naturalWidth, img.naturalHeight) * CROP_PCT;
  const sx = (img.naturalWidth - side) / 2;
  const sy = (img.naturalHeight - side) / 2;

  const cv = document.createElement("canvas");
  cv.width = cv.height = IMG;
  const cx = cv.getContext("2d", { willReadFrequently: true });
  cx.imageSmoothingEnabled = true;
  cx.imageSmoothingQuality = "high";
  cx.drawImage(img, sx, sy, side, side, 0, 0, IMG, IMG);

  const px = cx.getImageData(0, 0, IMG, IMG).data;
  const out = new Float32Array(3 * IMG * IMG);
  const plane = IMG * IMG;
  for (let p = 0; p < plane; p++) {
    for (let ch = 0; ch < 3; ch++) {
      out[ch * plane + p] = (px[p * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
    }
  }
  return out;
}

async function encode(img) {
  const data = preprocess(img);
  const feeds = {};
  feeds[state.inputName] = new ort.Tensor("float32", data, [1, 3, IMG, IMG]);
  const out = await state.session.run(feeds);
  const v = Float32Array.from(out[state.session.outputNames[0]].data);
  let norm = 0;
  for (let i = 0; i < v.length; i++) norm += v[i] * v[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
  return v;
}

// --- search ----------------------------------------------------------------
// score(j) = (q . decode(codes_j)) / ||decode(codes_j)||
// Both the numerator and the squared norm decompose into one lookup per
// subspace, so a query costs M*256 multiply adds to build the tables and M
// lookups per pet after that.
function search(q, species, k, dedup = true) {
  const { m, sub, n, codes, book, sqTable, sp, meta } = state;
  const nc = meta.ncent;

  const dot = new Float32Array(m * nc);
  for (let i = 0; i < m; i++) {
    for (let c = 0; c < nc; c++) {
      let s = 0;
      const off = (i * nc + c) * sub;
      for (let t = 0; t < sub; t++) s += q[i * sub + t] * book[off + t];
      dot[i * nc + c] = s;
    }
  }

  const best = [];
  let worst = -Infinity;
  for (let j = 0; j < n; j++) {
    if (sp[j] !== species) continue;
    const base = j * m;
    let num = 0, sq = 0;
    for (let i = 0; i < m; i++) {
      const c = codes[base + i];
      num += dot[i * nc + c];
      sq += sqTable[i * nc + c];
    }
    const score = num / Math.max(Math.sqrt(sq), 1e-12);
    if (dedup && score > DEDUP) continue;
    if (best.length < k) {
      best.push([j, score]);
      if (best.length === k) { best.sort((a, b) => b[1] - a[1]); worst = best[k - 1][1]; }
    } else if (score > worst) {
      best[k - 1] = [j, score];
      best.sort((a, b) => b[1] - a[1]);
      worst = best[k - 1][1];
    }
  }
  best.sort((a, b) => b[1] - a[1]);
  return best;
}

// --- rendering -------------------------------------------------------------
const L = { breed: {}, colour: {} };

function ageText(months) {
  if (months === 0) return "under a month";
  if (months < 12) return `${months} month${months === 1 ? "" : "s"}`;
  const y = Math.floor(months / 12);
  return `${y} year${y === 1 ? "" : "s"}`;
}

// --- thumbnails ------------------------------------------------------------
// Two index shapes. The PetFinder index keeps one JPEG per pet on disk. The
// public index packs every thumbnail into one file and records a byte offset
// per pet, so the host serves one object instead of thousands and a search
// moves only the dozen ranges it needs. If the host ignores Range and sends the
// whole file, notice it, keep that copy and slice it here instead.
const thumbCache = new Map();
let thumbsWhole = null;
let rangeWorks = null;

function packed() {
  return !!(state.meta && state.meta.pets.length
            && state.meta.pets[0].o !== undefined);
}

async function thumbURL(p) {
  if (!packed()) return `thumbs/${p.id}.jpg`;
  const key = `${p.o}:${p.n}`;
  if (thumbCache.has(key)) return thumbCache.get(key);

  let bytes = null;
  if (rangeWorks !== false) {
    try {
      const r = await fetch(SHARD + "thumbs.bin", {
        headers: { Range: `bytes=${p.o}-${p.o + p.n - 1}` },
      });
      const buf = new Uint8Array(await r.arrayBuffer());
      if (r.status === 206 && buf.length === p.n) {
        rangeWorks = true;
        bytes = buf;
      } else {
        rangeWorks = false;
        thumbsWhole = buf;
      }
    } catch {
      rangeWorks = false;
    }
  }
  if (bytes === null) {
    if (!thumbsWhole) {
      const r = await fetch(SHARD + "thumbs.bin");
      thumbsWhole = new Uint8Array(await r.arrayBuffer());
    }
    bytes = thumbsWhole.subarray(p.o, p.o + p.n);
  }
  const url = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
  thumbCache.set(key, url);
  return url;
}

function escapeHTML(t) {
  return String(t).replace(/[&<>"']/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function describe(p) {
  // The public index carries no breed labels, and CC BY 2.0 requires the
  // photographer's name wherever the photo appears, so that is the caption.
  if (p.au !== undefined) {
    return { title: p.sp === 1 ? "Dog" : "Cat",
             meta: `Photo by ${p.au}`,
             href: p.ln || null };
  }
  return { title: L.breed[p.b1] || `Breed #${p.b1}`,
           meta: `${L.colour[p.c1] || `Colour #${p.c1}`} · ${ageText(p.age)}`,
           href: null };
}

function render(hits) {
  const wrap = $("results");
  wrap.innerHTML = "";
  for (const [j, score] of hits) {
    const p = state.meta.pets[j];
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.i = p.i;
    const d = describe(p);
    const credit = d.href
      ? `<a class="meta credit" href="${d.href}" target="_blank" rel="noopener noreferrer">${escapeHTML(d.meta)}</a>`
      : `<p class="meta">${escapeHTML(d.meta)}</p>`;
    card.innerHTML = `
      <div class="thumb"><span>${p.sp === 1 ? "Dog" : "Cat"}</span></div>
      <h3>${escapeHTML(d.title)}</h3>
      ${credit}
      <p class="score"><span style="width:${Math.max(0, score * 100).toFixed(0)}%"></span></p>
      <p class="num">${score.toFixed(3)} similarity</p>`;
    const t = card.querySelector(".thumb");
    thumbURL(p).then(src => {
      if (!src) return;
      const im = new Image();
      im.onload = () => { t.innerHTML = ""; t.appendChild(im); };
      im.onerror = () => {};
      im.alt = d.title;
      im.src = src;
    }).catch(() => {});
    wrap.appendChild(card);
  }
  $("resultsWrap").hidden = false;
}

// --- self test -------------------------------------------------------------
// Proves the scoring above matches the NumPy that produced the measured
// numbers. Without it, a subtle indexing slip here would simply return
// plausible looking pets and nobody would notice.
async function selfTest() {
  let fx;
  try {
    const r = await fetch("selftest.json");
    if (!r.ok) return;
    fx = await r.json();
  } catch { return; }

  const q = Float32Array.from(fx.query);
  const got = search(q, fx.species, fx.top.length);
  let maxErr = 0, same = true;
  for (let i = 0; i < fx.top.length; i++) {
    if (got[i][0] !== fx.top[i][0]) same = false;
    maxErr = Math.max(maxErr, Math.abs(got[i][1] - fx.top[i][1]));
  }
  const ok = same && maxErr < 1e-4;
  $("selftest").textContent = ok
    ? `Self test passed: this browser reproduces the reference ranking for ${fx.top.length} results, worst score error ${maxErr.toExponential(1)}.`
    : `Self test FAILED: ranking ${same ? "matches" : "differs"}, worst score error ${maxErr.toExponential(1)}.`;
  $("selftest").classList.toggle("bad", !ok);
}

async function loadLabels() {
  try {
    const r = await fetch("labels.json");
    if (!r.ok) return;
    const j = await r.json();
    Object.assign(L.breed, j.breed || {});
    Object.assign(L.colour, j.colour || {});
  } catch { /* labels are optional */ }
}

// --- wiring ----------------------------------------------------------------
let current = null;

function showPhoto(file) {
  const img = new Image();
  img.onload = () => {
    current = img;
    const pv = $("preview");
    pv.src = img.src;
    pv.hidden = false;
    $("dropText").hidden = true;
    $("go").disabled = !state.ready;
    say(state.ready ? "Ready." : "Still loading the index…");
  };
  img.onerror = () => say("That file could not be read as an image.", true);
  img.src = URL.createObjectURL(file);
}

function wire() {
  const drop = $("drop"), file = $("file");
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); }
  });
  file.addEventListener("change", () => file.files[0] && showPhoto(file.files[0]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    const f = e.dataTransfer.files[0];
    if (f) showPhoto(f);
  });

  $("go").addEventListener("click", async () => {
    if (!current || !state.ready) return;
    $("go").disabled = true;
    say("Looking…");
    try {
      const t0 = performance.now();
      const q = await encode(current);
      const t1 = performance.now();
      const species = Number(document.querySelector('input[name="sp"]:checked').value);
      const hits = search(q, species, TOPK);
      const t2 = performance.now();
      $("dEncode").textContent = ms(t1 - t0);
      $("dSearch").textContent = ms(t2 - t1);
      render(hits);
      say(`Found ${hits.length} matches among ${state.sp.reduce((a, s) => a + (s === species ? 1 : 0), 0).toLocaleString()} pets.`);
    } catch (err) {
      say("Search failed: " + err.message, true);
      console.error(err);
    } finally {
      $("go").disabled = false;
    }
  });
}

// Encode a photo that is already in the index and report where its own row
// lands. This is the only check that covers preprocessing, the int8 encoder and
// the quantised search together, so it is worth keeping reachable.
async function probe(url, species, expectI) {
  const img = await new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = () => rej(new Error("could not load " + url));
    im.src = url;
  });
  const q = await encode(img);
  const hits = search(q, species, 50, false);
  const rank = hits.findIndex(([j]) => j === expectI);
  return {
    url, expectI,
    rank: rank < 0 ? null : rank + 1,
    selfScore: rank < 0 ? null : hits[rank][1],
    topScore: hits[0][1],
    topIndex: hits[0][0],
  };
}

window.twinpaws = { state, search, encode, preprocess, probe };

(async function main() {
  wire();
  try {
    if (typeof ort === "undefined") throw new Error("the runtime did not load");
    const tShard = await loadShard();
    say("Index loaded. Starting the encoder…");
    const tBoot = await loadEncoder();
    state.ready = true;
    $("dBytes").textContent = fmtBytes(state.bytes);
    $("dBoot").textContent = ms(tShard + tBoot);
    say(current ? "Ready." : "Ready. Choose a photo.");
    $("go").disabled = !current;
    await loadLabels();
    await selfTest();
  } catch (err) {
    say("Could not start: " + err.message, true);
    console.error(err);
  }
})();
