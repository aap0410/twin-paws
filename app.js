// Twin Paws: lookalike search, need ranking and the pet check, all in the page.
//
// Three rules keep this identical to what the notebook measured:
//   1. Codes were trained on raw vectors and normalised after decoding, so the
//      score needs two lookup tables, one for the dot product and one for the norm.
//   2. Only the chosen species is searched, and near identical photos (over 0.999)
//      are dropped, so a reposted picture cannot win.
//   3. Need only reorders the 12 closest lookalikes. It never adds a pet that does
//      not look like yours.

const SHARD = "shard/";
const IMG = 224;
const CROP_PCT = 0.875;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const TOPK = 12;
const DEDUP = 0.999;
const FEATURED = 3;
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const ORT_FILES = {
  mjs: ["ort-wasm-simd-threaded.mjs", "sha384-SyfqCcawqO3udRV2twBwYuuR4Wh7Nj/yfAxyfN6UltDOh5VTrJH4aT9HfEvthS02"],
  wasm: ["ort-wasm-simd-threaded.wasm", "sha384-t24pimTffN4djMKJaYLDupLzilNBHTgwqbjacQNJObCC4RrMH4UjfZgDkwHEU04k"],
};

const $ = (id) => document.getElementById(id);
const state = {
  meta: null, codes: null, book: null, sqTable: null,
  sp: null, dim: 0, m: 0, sub: 0, n: 0,
  session: null, inputName: "x", bytes: 0, ready: false, model: null,
};

function say(msg, bad) {
  const el = $("status");
  el.textContent = msg;
  el.classList.toggle("bad", !!bad);
}

const fmtBytes = (b) => (b / 1e6).toFixed(2) + " MB";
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
    fetch("model.json").then(r => r.json()).then(m => { state.model = m; }),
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
    const a = Object.assign(el("a", "", state.meta.license_name), { href: web(state.meta.license), target: "_blank", rel: "noopener noreferrer" });
    sl.replaceChildren(`Photos from ${state.meta.source}, cropped, under `, a, ". Each photographer is credited beside the photo.");
  }
  $("dIndex").textContent =
    `${state.sp.filter(Boolean).length.toLocaleString()} pets, ${state.m} B each, ${state.meta.backbone}`;
  return performance.now() - t0;
}

async function loadEncoder() {
  const t0 = performance.now();
  // The runtime comes from a public CDN, so check every byte against a known hash.
  const pinned = async ([name, integrity]) => {
    const r = await fetch(ORT + name, { integrity });
    if (!r.ok) throw new Error("the runtime did not load");
    return r.arrayBuffer();
  };
  const [gz, mjs, wasm] = await Promise.all([
    grab("folded_int8.onnx.gz"), pinned(ORT_FILES.mjs), pinned(ORT_FILES.wasm)]);
  const local = (b, type) => URL.createObjectURL(new Blob([b], { type }));
  ort.env.wasm.wasmPaths = { mjs: local(mjs, "text/javascript"), wasm: local(wasm, "application/wasm") };
  ort.env.wasm.numThreads = 1;
  let buf = new Uint8Array(gz);
  // Some hosts unpack .gz files on the way. Only unpack if it is still packed.
  if (buf[0] === 0x1f && buf[1] === 0x8b) {
    const plain = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
    buf = new Uint8Array(await new Response(plain).arrayBuffer());
  }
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
function search(q, species, k, dedup = true, skip = -1) {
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
    if (sp[j] !== species || j === skip) continue;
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

// --- is there a pet here? ---------------------------------------------------
// A small linear classifier on the same 64 numbers: dog, cat or neither.
function whatIsIt(q) {
  const { weights, bias } = state.model.pet;      // rows: neither, dog, cat
  const z = bias.map((b, r) => b + weights[r].reduce((a, w, t) => a + w * q[t], 0));
  const top = Math.max(...z);
  const e = z.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return { none: e[0] / sum, 1: e[1] / sum, 2: e[2] / sum };
}

// --- who is likely to wait longest? -----------------------------------------
// The points model from the notebook. `f` on each pet is a bit per listing fact.
function need(p) {
  const { base, points } = state.model.need;
  let z = base;
  const why = [];
  points.forEach(([name, w], i) => {
    if (!((p.f >> i) & 1)) return;
    z += w;
    if (w > 0.1 && state.model.need.say[name]) why.push([w, state.model.need.say[name]]);
  });
  why.sort((a, b) => b[0] - a[0]);
  return { chance: 1 / (1 + Math.exp(-z)), why: why.slice(0, 2).map((x) => x[1]) };
}

const has = (p, name) => (p.f >> state.model.need.points.findIndex((x) => x[0] === name)) & 1;
function ageWords(p) {
  for (const a of ["3 to 6 months old", "7 to 12 months old", "1 to 3 years old", "over 3 years old"])
    if (has(p, a)) return a[0].toUpperCase() + a.slice(1);
  return "Under 3 months old";
}

// --- photos ------------------------------------------------------------------
// One small file per pet, so a search loads twelve of them and nothing more.
const photoURL = (p) => `${SHARD}photos/${String(p.i).padStart(6, "0")}.jpg`;
const calm = () => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");

// --- results ------------------------------------------------------------------
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const web = (u) => (/^https:\/\//.test(u) ? u : "#");      // links from the data file must be plain web links
const kindOf = (p) => (p.sp === 1 ? "dog" : "cat");

function credit(p) {
  const a = el("a", "credit", `Photo: ${p.au}`);
  a.href = web(p.ln); a.target = "_blank"; a.rel = "noopener noreferrer";
  a.title = `${p.au}, ${state.meta.license_name}`;
  return a;
}

function card(hit, big, n, mine) {
  const [j, score] = hit, p = state.meta.pets[j], nd = need(p);
  const c = el("article", big ? "card big" : "card");
  const shot = el("div", "shot");
  const im = new Image();
  im.alt = `Lookalike ${kindOf(p)} ${n}`;
  shot.append(im);
  let tries = 0;
  im.onerror = () => {
    if (!tries++) return setTimeout(() => { im.src = photoURL(p) + "?again"; }, 800);
    shot.classList.add("gone"); im.remove(); shot.textContent = "Photo unavailable";
    b.disabled = true;                 // nobody should be asked to help a pet they cannot see
    say("Some photos did not load. Check your connection and search again.", true);
  };
  im.src = photoURL(p);
  c.append(shot);
  const body = el("div", "body");
  if (big) {
    const tenths = Math.round(nd.chance * 10);
    body.append(el("p", "need", `Estimate: ${tenths < 1 ? "less than 1" : tenths} in 10 chance of still waiting after 100 days`));
    body.append(el("p", "facts", nd.why.length ? `Longer waits go with: ${nd.why.join(", ")}` : ageWords(p)));
  } else {
    body.append(el("p", "facts", ageWords(p)));
  }
  body.append(el("p", "match", `${Math.round(score * 100)}% visual match`));
  const b = el("button", big ? "help" : "help quiet", `Help this ${kindOf(p)}`);
  b.setAttribute("aria-label", `Help lookalike ${kindOf(p)} ${n}`);
  b.addEventListener("click", () => openGive(p, mine, nd));
  body.append(b, credit(p));
  c.append(body);
  return c;
}

let last = null;      // the latest answer, so the order switch can redraw it
function render() {
  const { hits, mine, species } = last, word = species === 1 ? "dogs" : "cats";
  const byNeed = $("needFirst").checked;
  const ranked = byNeed
    ? [...hits].sort((a, b) => need(state.meta.pets[b[0]]).chance - need(state.meta.pets[a[0]]).chance) : hits;
  const top = ranked.slice(0, FEATURED), rest = hits.filter((h) => !top.includes(h));
  $("mineBig").src = mine.src;
  $("resTitle").textContent = byNeed ? `Three lookalike ${word} who may wait longest` : `The three closest lookalike ${word}`;
  $("featured").replaceChildren(...top.map((h, i) => card(h, true, i + 1, mine)));
  $("results").replaceChildren(...rest.map((h, i) => card(h, false, FEATURED + i + 1, mine)));
  $("restWrap").hidden = !rest.length;
  $("resultsWrap").hidden = false;
  $("give").hidden = true;
}

function clearResults() {
  last = null;
  $("resultsWrap").hidden = true;
  $("give").hidden = true;
  $("force").hidden = true;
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

// --- wiring ----------------------------------------------------------------
let current = null, job = 0, held = null;
const species = () => Number(document.querySelector('input[name="sp"]:checked').value);

// `own` is the index row of a sample photo, left out of its own results.
function showPhoto(src, own = -1) {
  clearResults();
  current = null;
  const img = new Image();
  const mineJob = ++job;
  img.onload = () => {
    if (mineJob !== job) return;
    if (held) URL.revokeObjectURL(held);
    held = src.startsWith("blob:") ? src : null;
    img.sample = own >= 0 ? state.meta.pets[own].au : "";
    current = { img, own, q: null };
    $("drop").setAttribute("aria-label", "Your pet's photo. Change photo");
    $("preview").src = img.src;
    $("preview").hidden = false;
    $("dropText").hidden = true;
    if (state.ready) run(true); else say("Photo ready. Still loading the search…");
  };
  img.onerror = () => {
    if (mineJob !== job) return;
    $("preview").hidden = true;
    $("dropText").hidden = false;
    say("That file could not be read as a photo. Try a JPG or PNG.", true);
  };
  img.src = src;
}

// auto: choose dog or cat from the photo, and stop if it shows neither.
async function run(auto, force = false) {
  const c = current, mineJob = job;
  if (!c || !state.ready) return;
  say("Looking…");
  clearResults();
  try {
    await new Promise((r) => setTimeout(r, 20));       // let the page paint first
    const t0 = performance.now();
    if (!c.q) c.q = await encode(c.img);
    const t1 = performance.now();
    if (mineJob !== job) return;
    const g = whatIsIt(c.q);
    if (auto && !force && g.none > state.model.pet.stop) {
      say("I can't see a dog or cat clearly in this photo. Try one where your pet fills most of the frame.", true);
      $("force").hidden = false;
      return;
    }
    if (auto) document.querySelector(`input[name="sp"][value="${g[1] >= g[2] ? 1 : 2}"]`).checked = true;
    const sp = species();
    const t2 = performance.now();
    const hits = search(c.q, sp, TOPK, true, c.own);
    const t3 = performance.now();
    $("dEncode").textContent = ms(t1 - t0);
    $("dSearch").textContent = ms(t3 - t2);
    last = { hits, mine: c.img, species: sp };
    render();
    const n = state.sp.reduce((a, x) => a + (x === sp ? 1 : 0), 0).toLocaleString();
    say(`Searched ${n} ${sp === 1 ? "dogs" : "cats"} on this device.`);
    $("resultsWrap").scrollIntoView({ behavior: calm(), block: "start" });
    $("resTitle").focus({ preventScroll: true });
  } catch (err) {
    say("Search failed: " + err.message, true);
    console.error(err);
  }
}

function wire() {
  const drop = $("drop"), file = $("file");
  const take = (f) => f && showPhoto(URL.createObjectURL(f));
  drop.addEventListener("click", () => file.click());
  file.addEventListener("click", (e) => e.stopPropagation());
  file.addEventListener("change", () => { take(file.files[0]); file.value = ""; });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); take(e.dataTransfer.files[0]); });
  document.querySelectorAll('input[name="sp"]').forEach((r) => r.addEventListener("change", () => run(false)));
  $("needFirst").addEventListener("change", () => last && render());
  $("force").addEventListener("click", () => run(true, true));
}

async function samples() {
  const { probes } = await (await fetch("probes.json")).json();
  probes.forEach((p, n) => {
    const pet = state.meta.pets[p.i];
    const b = el("button", "sample");
    b.type = "button";
    b.setAttribute("aria-label", `Try sample ${kindOf(pet)} photo ${n + 1}`);
    b.title = `Photo: ${pet.au}, ${state.meta.license_name}`;
    const im = new Image();
    im.src = p.photo; im.alt = "";
    b.append(im);
    b.addEventListener("click", () => showPhoto(p.photo, p.i));
    $("samples").append(b);
  });
  $("sampleCredit").textContent = "Sample photos: " + probes.map((p) => state.meta.pets[p.i].au).join(", ") + ` (${state.meta.license_name}). A sample is left out of its own results.`;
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

window.twinpaws = { state, search, encode, preprocess, probe, need, whatIsIt };

(async function main() {
  wire();
  try {
    if (typeof DecompressionStream === "undefined") throw new Error("this browser is too old for the search. Please update it, or try another one.");
    if (typeof ort === "undefined") throw new Error("the runtime did not load");
    const t0 = performance.now();
    await loadShard();
    await samples();
    say("Loading the search, about 5 MB, once…");
    await loadEncoder();
    state.ready = true;
    $("dBytes").textContent = `${fmtBytes(state.bytes)}, plus the AI runtime (about 2.5 MB)`;
    $("dBoot").textContent = ms(performance.now() - t0);
    if (current) run(true); else say("Ready. Choose a photo.");
    await selfTest();
  } catch (err) {
    say("Could not start: " + err.message, true);
    console.error(err);
  }
})();
