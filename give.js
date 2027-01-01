// The ask: turn one match into one small, specific way to help, then a card
// worth sharing. Nothing here talks to a server.
//
// A shelter edits GIVE and nothing else. With `url` set, the button opens the
// shelter's own giving page, where payment and receipts already live. With it
// empty, as on this demo, the pledge is simulated and says so.
const GIVE = {
  url: "",              // e.g. "https://shelter.example/give?pet={id}&amount={amount}&every={every}"
  currency: "RM",
  asks: [
    { amount: 5, label: "a few days of food" },
    { amount: 15, label: "a deworming dose" },
    { amount: 40, label: "a share of a vaccination" },
  ],
};

const pledged = new Set();      // one pledge per pet per visit, so repeat clicks cannot inflate a count
const give = { pet: null, thumb: null, mine: null, ask: GIVE.asks[1], every: "once" };

const kind = () => kindOf(give.pet);
const money = () => `${GIVE.currency} ${give.ask.amount}${give.every === "month" ? " a month" : ""}`;

function openGive(pet, mine, nd) {
  Object.assign(give, { pet, mine, thumb: null });
  $("giveMine").src = mine.src;
  $("giveMineNote").textContent = mine.sample ? `Sample photo: ${mine.sample}, ${state.meta.license_name}` : "Yours";
  $("giveTwin").removeAttribute("src");
  const im = new Image();
  im.onload = () => {
    if (give.pet !== pet) return;
    give.thumb = im;
    $("giveTwin").src = im.src;
    if (!$("giveDone").hidden) drawCard($("shareCanvas"));
  };
  im.src = photoURL(pet);
  $("giveTitle").textContent = `Help the ${kind()} that looks like yours`;
  $("giveWhy").textContent = nd.why.length
    ? `Listings like this one tend to wait longer: ${nd.why.join(", ")}. (Sample details.)` : "";
  $("giveCredit").textContent = `Photo: ${pet.au}, ${state.meta.license_name}`;
  $("giveCredit").href = web(pet.ln);
  $("give").hidden = false;
  refreshAsk();
  $("give").scrollIntoView({ behavior: calm(), block: "start" });
  $("giveTitle").focus({ preventScroll: true });
}

function refreshAsk() {
  $("giveDone").hidden = true;      // a card for the old amount would be wrong
  $("giveGo").textContent = GIVE.url ? `Give ${money()}` : `Pledge ${money()} (demo)`;
}

// Everything the shelter's page is told. No photo, no name, no email.
const pledgeData = () => ({ id: give.pet.id ?? give.pet.i, amount: give.ask.amount, currency: GIVE.currency, every: give.every });

function pledge() {
  const fill = pledgeData();
  $("givePayload").textContent = JSON.stringify(fill, null, 2);
  const first = !pledged.has(fill.id);
  if (first) document.dispatchEvent(new CustomEvent("twinpaws:pledge", { detail: fill }));   // for a shelter's own counter
  pledged.add(fill.id);
  if (GIVE.url) {
    window.open(GIVE.url.replace(/\{(\w+)\}/g, (_, k) => encodeURIComponent(fill[k])), "_blank", "noopener");
  }
  $("giveDone").hidden = false;
  $("giveHead").textContent = GIVE.url ? "Thank you" : `Pledged ${money()} for this ${kind()} (demo)`;
  $("giveThanks").textContent = GIVE.url
    ? "Thank you. The shelter's giving page is open in a new tab."
    : `Demo only: no money moved and nothing was sent. On a shelter's site, this step opens its own giving page with ${money()} filled in.`
      + (first ? "" : " Repeat pledges for the same pet are counted once.");
  drawCard($("shareCanvas"));
  $("giveHead").focus({ preventScroll: true });
  $("giveDone").scrollIntoView({ behavior: calm(), block: "start" });
}

// --- share card ------------------------------------------------------------
function cover(cx, img, x, y, size) {
  const side = Math.min(img.naturalWidth, img.naturalHeight);
  cx.save();
  cx.beginPath();
  if (cx.roundRect) cx.roundRect(x, y, size, size, 28); else cx.rect(x, y, size, size);
  cx.clip();
  cx.imageSmoothingQuality = "high";
  cx.drawImage(img, (img.naturalWidth - side) / 2, (img.naturalHeight - side) * 0.15, side, side, x, y, size, size);   // heads are near the top
  cx.restore();
}

function fitText(cx, text, x, y, width) {
  let t = text;
  while (t.length > 1 && cx.measureText(t).width > width) t = t.slice(0, -2) + "…";
  cx.fillText(t, x, y);
}

// The credit is a licence term, so wrap it onto two lines and shrink it, never cut it.
function credits(cx, text, x, y, width) {
  for (let px = 18; px >= 9; px--) {
    cx.font = `400 ${px}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
    const lines = [""];
    for (const w of text.split(" ")) {
      const t = (lines[lines.length - 1] + " " + w).trim();
      if (cx.measureText(t).width <= width) lines[lines.length - 1] = t; else lines.push(w);
    }
    if (px === 9 || (lines.length <= 2 && lines.every((l) => cx.measureText(l).width <= width)))
      return lines.forEach((l, i) => cx.fillText(l, x, y + i * (px + 4)));
  }
}

function drawCard(cv) {
  const cx = cv.getContext("2d");
  const font = (px, w = 400) => `${w} ${px}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  cx.fillStyle = "#fbf7f1";
  cx.fillRect(0, 0, 1200, 630);
  cx.fillStyle = "#23201d";
  cx.font = font(50, 700);
  cx.fillText(give.mine.sample ? `This pet has a lookalike ${kind()}` : `My pet has a lookalike ${kind()}`, 60, 88);
  cover(cx, give.mine, 60, 125, 360);
  if (give.thumb) cover(cx, give.thumb, 450, 125, 360);
  cx.font = font(24, 600);
  cx.fillText(give.mine.sample ? "Sample photo" : "Mine", 60, 522);
  cx.fillText("The lookalike", 450, 522);
  cx.fillStyle = "#5f574f";
  cx.font = font(18);
  if (give.pet.au !== undefined)
    credits(cx, `Photo: ${give.pet.au}, ${state.meta.license_name}, cropped`, 450, 550, 360);
  if (give.mine.sample) credits(cx, `Photo: ${give.mine.sample}, ${state.meta.license_name}, cropped`, 60, 550, 360);
  cx.fillStyle = "#a84c1c";
  cx.font = font(64, 700);
  cx.fillText(`${GIVE.currency} ${give.ask.amount}`, 850, 215);
  cx.fillStyle = "#23201d";
  cx.font = font(26);
  const monthly = give.every === "month";
  fitText(cx, monthly ? "a month" : give.ask.label, 850, 258, 300);
  if (monthly) cx.fillText("toward its care", 850, 294);
  cx.font = font(26, 600);
  cx.fillText("Who does your", 850, 400);
  cx.fillText("pet look like?", 850, 434);
  cx.fillStyle = "#5f574f";
  cx.font = font(20);
  cx.fillText(location.host + location.pathname.replace(/index\.html$/, ""), 60, 595);
  if (!GIVE.url) {
    cx.textAlign = "right";
    cx.fillText("Demo card. Not a real shelter listing or donation.", 1140, 595);
    cx.textAlign = "left";
  }
}

const cardFile = () => new Promise((res, rej) => $("shareCanvas").toBlob(
  (b) => (b ? res(new File([b], "twin-paws.png", { type: "image/png" })) : rej(new Error("no image"))), "image/png"));

async function saveCard() {
  const url = URL.createObjectURL(await cardFile());
  const a = Object.assign(document.createElement("a"), { href: url, download: "twin-paws.png" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

async function shareCard() {
  try {
    await navigator.share({ files: [await cardFile()], title: "Twin Paws" });
  } catch (err) {
    if (err.name !== "AbortError") saveCard();
  }
}

(function wireGive() {
  const box = $("giveAsks");
  GIVE.asks.forEach((a, i) => {
    const l = document.createElement("label");
    const r = Object.assign(document.createElement("input"), { type: "radio", name: "amt", value: i, checked: a === give.ask });
    r.addEventListener("change", () => { give.ask = a; refreshAsk(); });
    const b = document.createElement("strong");
    b.textContent = `${GIVE.currency} ${a.amount}`;
    l.append(r, b, ` ${a.label}`);
    box.appendChild(l);
  });
  document.querySelectorAll('input[name="every"]').forEach((r) =>
    r.addEventListener("change", () => { give.every = r.value; refreshAsk(); }));
  $("giveGo").addEventListener("click", pledge);
  $("cardSave").addEventListener("click", saveCard);
  $("giveBack").addEventListener("click", () => { $("resultsWrap").scrollIntoView({ behavior: calm(), block: "start" }); $("resTitle").focus({ preventScroll: true }); });
  const probe = new File([""], "x.png", { type: "image/png" });
  if (navigator.canShare && navigator.canShare({ files: [probe] })) {
    $("cardShare").hidden = false;
    $("cardShare").addEventListener("click", shareCard);
  }
  if (!GIVE.url) $("giveNote").textContent =
    "Demo: the photos here are openly licensed stand-ins, not animals in a shelter, and the amounts are examples. Each shelter sets its own.";
})();
