// Finds and reads lines of text in one frame. Everything runs on this device.
import * as ort from './ort.mjs';
let det, rec, dict;
const get = async u => new Uint8Array(await (await fetch(u)).arrayBuffer());

const packed = async u => Uint8Array.from(atob((await (await fetch(u)).json()).b64), c => c.charCodeAt(0));
async function init() {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = await get('./ort.wasm');
  const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  det = await ort.InferenceSession.create(await packed('./det.json'), o);
  rec = await ort.InferenceSession.create(await packed('./rec.json'), o);
  const d = await (await fetch('./dict.json')).json();
  dict = Array.isArray(d) ? d : d.characters;
}

async function findBoxes(px, W, H) {
  const n = W * H, x = new Float32Array(3 * n), m = [.485, .456, .406], s = [.229, .224, .225];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = (px[i * 4 + 2 - c] / 255 - m[c]) / s[c]; // BGR
  const r = await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, H, W]) });
  const p = r[det.outputNames[0]].data, seen = new Uint8Array(n), st = new Int32Array(n), out = [];
  for (let i = 0; i < n; i++) {
    if (seen[i] || p[i] < .3) continue;
    let k = 0, a = 0, sum = 0, x0 = W, x1 = 0, y0 = H, y1 = 0; st[k++] = i; seen[i] = 1;
    while (k) {
      const j = st[--k], X = j % W, Y = (j / W) | 0; a++; sum += p[j];
      if (X < x0) x0 = X; if (X > x1) x1 = X; if (Y < y0) y0 = Y; if (Y > y1) y1 = Y;
      for (const q of [X > 0 ? j - 1 : -1, X < W - 1 ? j + 1 : -1, j - W, j + W])
        if (q >= 0 && q < n && !seen[q] && p[q] >= .3) { seen[q] = 1; st[k++] = q; }
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (a < 12 || sum / a < .5 || h < 4) continue;
    const e = w * h * 1.6 / (2 * (w + h));
    out.push({ x0: Math.max(0, x0 - e), x1: Math.min(W, x1 + e), y0: y0 - e, y1: y1 + e });
  }
  return out;
}

async function readCrop(cv, b, a0, a1) {
  const h = b.y1 - b.y0, w = Math.max(16, Math.round((a1 - a0) * 48 / h));
  const c = new OffscreenCanvas(w, 48), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(cv, a0, b.y0, a1 - a0, h, 0, 0, w, 48);
  const d = g.getImageData(0, 0, w, 48).data, n = w * 48, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) x[k * n + i] = d[i * 4 + 2 - k] / 127.5 - 1;
  const r = (await rec.run({ [rec.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, 48, w]) }))[rec.outputNames[0]];
  const [, T, C] = r.dims, v = r.data; let t = '', s = 0, m = 0, last = 0;
  for (let i = 0; i < T; i++) {
    let bi = 0, bv = -1; for (let k = i * C, j = 0; j < C; j++, k++) if (v[k] > bv) { bv = v[k]; bi = j; }
    if (bi && bi !== last) { t += bi - 1 < dict.length ? dict[bi - 1] : ' '; s += bv; m++; }
    last = bi;
  }
  return { t: t.trim(), s: m ? s / m : 0, m };
}

// The reader can't name emoji and turns them into stray letters, so find them by colour and cut them out.
function emojiRuns(px, W, H, b) {
  const y0 = Math.max(0, b.y0 | 0), y1 = Math.min(H, Math.ceil(b.y1)), need = (y1 - y0) * .15, runs = [];
  for (let x = Math.max(0, b.x0 - 110 | 0); x < Math.min(W, b.x1 + 110); x++) {
    let n = 0;
    for (let y = y0; y < y1; y++) {
      const i = 4 * (y * W + x), r = px[i], g = px[i + 1], l = px[i + 2];
      if (b.who === 'me' ? r > l + 30 && r > 110 : Math.max(r, g, l) - Math.min(r, g, l) > 70 && l < Math.max(r, g)) n++;
    }
    if (n < need) continue;
    const e = runs[runs.length - 1]; if (e && x - e[1] < 7) e[1] = x; else runs.push([x, x]);
  }
  // keep those in the text or right beside it
  const all = runs.filter(e => e[1] - e[0] >= 11 && e[1] - e[0] < 170).map(e => [e[0] - 4, e[1] + 4]); let lo = b.x0, hi = b.x1; const keep = all.filter(e => e[0] < hi && e[1] > lo);
  for (const e of all.slice().reverse()) if (e[1] <= lo && lo - e[1] < 14) { keep.unshift(e); lo = e[0]; }
  for (const e of all) if (e[0] >= hi && e[0] - hi < 14) { keep.push(e); hi = e[1]; }
  b.x0 = Math.min(b.x0, lo); b.x1 = Math.max(b.x1, hi); return keep;
}
async function readLine(px, W, H, cv, b) {
  const runs = b.runs || [];
  if (!runs.length) return readCrop(cv, b, b.x0, b.x1);
  let t = '', s = 0, n = 0, x = b.x0;
  for (const [a, z] of [...runs, [Math.max(b.x1, runs[runs.length - 1][1]), 0]]) {
    if (a - x > 9) { const r = await readCrop(cv, b, x, a); if (r.s > .6) { t += ' ' + r.t; s += r.s * r.m; n += r.m; } }
    if (z) t += ' [emoji]'; x = z;
  }
  return { t: t.trim(), s: n ? s / n : .9 };
}

let before = null; // the previous frame, whose lines need no second reading if they sit in the same place
async function frame({ px, W, H, off, lost }) {
  const at = (x, y) => { const i = 4 * ((Math.max(0, Math.min(H - 1, y | 0))) * W + Math.max(0, Math.min(W - 1, x | 0))); return [px[i], px[i + 1], px[i + 2]]; };
  const far = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
  const hist = new Map(); // page colour = most common colour along the side margins
  for (let y = 0; y < H; y += 3) for (const x of [3, W - 14]) { const c = at(x, y), k = c.map(v => v >> 3).join(); const e = hist.get(k) || { n: 0, c }; e.n++; hist.set(k, e); }
  const bg = [...hist.values()].sort((a, b) => b.n - a.n)[0].c, dark = bg[0] + bg[1] + bg[2] < 240, grey = dark ? 34 : 233;
  const isMe = c => (c[2] > 190 && c[2] - c[0] > 100 && c[1] > 80) || (c[1] > 150 && c[1] - c[0] > 80 && c[1] - c[2] > 50);
  const isThem = c => Math.max(...c) - Math.min(...c) < 16 && c.every(v => Math.abs(v - grey) < 15);
  const t0 = performance.now(), boxes = await findBoxes(px, W, H), t1 = performance.now();
  const cv = new OffscreenCanvas(W, H); cv.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
  const L = [];
  for (const b of boxes) {
    if (b.y0 < 3 || b.y1 > H - 3) continue; // cut off at the edge, another frame has it whole
    const cy = (b.y0 + b.y1) / 2, e = [], step = (b.y1 - b.y0) / 4;
    for (const y of [cy - step, cy, cy + step]) e.push(at(b.x0 - 1, y), at(b.x1 + 1, y));
    for (const x of [.2, .5, .8]) e.push(at(b.x0 + (b.x1 - b.x0) * x, b.y0), at(b.x0 + (b.x1 - b.x0) * x, b.y1));
    const n = f => e.filter(f).length;
    // 'x' is text straight on the page (times, "Delivered"), 'o' is text inside photos and link pictures
    const who = n(isMe) >= 6 ? 'me' : n(isThem) >= 6 ? 'them' : n(c => far(c, bg) < 24) >= 8 ? 'x' : 'o';
    L.push({ x0: b.x0, x1: b.x1, y0: b.y0, y1: b.y1, cy, who });
  }
  // Our bubbles all end at the same place on the right. One that ends elsewhere is inside a picture, such as a screenshot of another chat.
  for (const b of L) if (b.who === 'me') { let x = W - 1; while (x > b.x1 && !isMe(at(x, b.cy))) x--; b.edge = x; }
  // message text is white on blue, and white or black on grey; quoted replies and link buttons aren't
  for (const b of L) if (b.who === 'me' || b.who === 'them') {
    let n = 0; for (let y = b.y0 | 0; y < b.y1; y += 1) for (let x = b.x0 | 0; x < b.x1; x += 1) { const c = at(x, y); if (b.who === 'me' || dark ? Math.min(...c) > 130 : Math.max(...c) < 90) n++; }
    if (n < 10) b.who = 'x';
  }
  for (const b of L) if (b.who === 'me' || b.who === 'them') b.runs = emojiRuns(px, W, H, b);
  for (let i = L.length - 1; i >= 0; i--) { // an emoji can be found twice, alone and as part of its line
    const b = L[i]; if (L.some(o => o !== b && o.who === b.who && Math.abs(o.cy - b.cy) < 12 && o.x1 - o.x0 > b.x1 - b.x0 && Math.min(o.x1, b.x1) - Math.max(o.x0, b.x0) > .6 * (b.x1 - b.x0))) L.splice(i, 1);
  }
  L.sort((a, b) => a.cy - b.cy);
  let skipped = 0;
  for (let i = 0; i < L.length; i++) {
    const b = L[i];
    // same bubble as the line above? look for page colour between them
    const a = L.slice(0, i).reverse().find(o => o.who === b.who && o.cy < b.cy - 12);
    b.join = null; // null = the line above isn't in view
    if (a && (b.who === 'me' || b.who === 'them')) {
      b.join = b.cy - a.cy < 60; const xa = Math.max(a.x0, b.x0) + 2, xb = Math.min(a.x1, b.x1) - 2;
      for (let y = a.cy; y < b.cy && b.join; y++) { let clear = true; for (let q = 0; q < 9 && clear; q++) clear = far(at(xa + (xb - xa) * q / 8, y), bg) < 30; if (clear) b.join = false; }
    }
    const hit = !lost && before && before.L.find(o => o.who === b.who && o.s > .9 && Math.abs(o.cy + before.off - b.cy - off) < 6 && Math.abs(o.x0 - b.x0) < 5 && Math.abs(o.x1 - b.x1) < 5);
    if (hit) { skipped++; b.t = hit.t; b.s = hit.s; } else Object.assign(b, await readLine(px, W, H, cv, b));
  }
  before = { L, off };
  return { lines: L.filter(b => b.t && b.s > .5).map(b => ({ y: b.cy + off, x0: b.x0, x1: b.x1, who: b.who, edge: b.edge, join: b.join, t: b.t, s: b.s })), lost, skipped, find: t1 - t0, read: performance.now() - t1 };
}

/** One time label, cut out and enlarged. */
async function label({ px, W, H }) {
  const boxes = (await findBoxes(px, W, H)).filter(b => b.x1 - b.x0 > 90 && Math.abs(b.x0 + b.x1 - W) < 120).sort((a, b) => Math.abs(a.y0 + a.y1 - H) - Math.abs(b.y0 + b.y1 - H));
  if (!boxes[0]) return null;
  const cv = new OffscreenCanvas(W, H); cv.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
  return readCrop(cv, boxes[0], boxes[0].x0, boxes[0].x1);
}
onmessage = async e => {
  try {
    if (e.data.init) { await init(); postMessage({ ready: 1 }); }
    else if (e.data.reset) before = null;
    else postMessage({ done: await (e.data.label ? label : frame)(e.data) });
  } catch (x) { postMessage({ error: String(x && x.message || x) }); }
};
