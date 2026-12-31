// tag-worker.js - build 115: the new tag reader (PP-OCRv6 tiny on ONNX Runtime Web), beside the page. The page puts ort.wasm.min.js in front of it (tag-read.js).
// Tag reader core: finds text lines, straightens them, reads them. Plain script (page or worker). Needs the global "ort".
// The steps follow the Python run that scored 31/31 (rapidocr_onnxruntime 1.4.4), written again in plain JS: no OpenCV.
(function (G) {
  'use strict';
  const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  const DEF = { order: 'bgr', minSide: 736, thresh: 0.2, boxThresh: 0.4, unclip: 1.4, recMin: 320, flipBelow: 0.75, turn: true, sureScore: 0.9, sureLetters: 4, sureLines: 3 };
  let det = null, rec = null, keys = null;
  const now = () => performance.now();

  /** f = the kept files as bytes: {mjs, wasm, det, rec, keys}. Nothing is fetched: the runtime gets its two files as bytes too. */
  async function load(f) {
    ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false;
    ort.env.wasm.wasmBinary = f.wasm; ort.env.wasm.wasmPaths = { mjs: URL.createObjectURL(new Blob([f.mjs], { type: 'text/javascript' })) };
    const t0 = now(), so = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: true, enableMemPattern: true };
    det = await ort.InferenceSession.create(new Uint8Array(f.det), so); rec = await ort.InferenceSession.create(new Uint8Array(f.rec), so);
    keys = [''].concat(new TextDecoder().decode(f.keys).replace(/\n$/, '').split('\n'), ' ');
    return { ms: Math.round(now() - t0) };
  }

  // big buffers are kept and used again: a phone browser clears thrown-away ones late, and memory climbs over many pictures
  const kept = {};
  function buf(name, T, n) { if (!kept[name] || kept[name].length < n) kept[name] = new T(n); return kept[name].subarray(0, n); }
  // plain two-way blend, half-pixel centres (same as cv2.resize INTER_LINEAR), written straight into the model's three colour planes.
  // src = RGBA or RGB bytes w x h, out planes are P wide and H high, only the first W columns are filled; pick[c] = source colour of plane c
  function resize(src, ch, w, h, W, H, out, P, pick, mul, add) {
    const sx = w / W, sy = h / H, X0 = new Int32Array(W), X1 = new Int32Array(W), FX = new Float32Array(W);
    for (let x = 0; x < W; x++) { let f = (x + 0.5) * sx - 0.5; if (f < 0) f = 0; if (f > w - 1) f = w - 1; const a = Math.floor(f); X0[x] = a * ch; X1[x] = Math.min(a + 1, w - 1) * ch; FX[x] = f - a; }
    for (let c = 0; c < 3; c++) {
      const m = mul[c], d = add[c], k = pick[c];
      for (let y = 0; y < H; y++) {
        let f = (y + 0.5) * sy - 0.5; if (f < 0) f = 0; if (f > h - 1) f = h - 1; const a = Math.floor(f), fy = f - a, r0 = a * w * ch + k, r1 = Math.min(a + 1, h - 1) * w * ch + k; let p = (c * H + y) * P;
        for (let x = 0; x < W; x++) { const i = X0[x], j = X1[x], fx = FX[x], t = src[r0 + i] + (src[r0 + j] - src[r0 + i]) * fx, b = src[r1 + i] + (src[r1 + j] - src[r1 + i]) * fx; out[p++] = (t + (b - t) * fy) * m + d; }
      }
    }
  }

  async function find(im, o) {
    let k = Math.min(im.width, im.height) < o.minSide ? o.minSide / Math.min(im.width, im.height) : 1;
    const W = Math.max(32, Math.round(Math.floor(im.width * k) / 32) * 32), H = Math.max(32, Math.round(Math.floor(im.height * k) / 32) * 32), n = W * H;
    const t = buf('det', Float32Array, n * 3);
    resize(im.data, 4, im.width, im.height, W, H, t, W, o.order === 'bgr' ? [2, 1, 0] : [0, 1, 2], STD.map(s => 1 / 255 / s), MEAN.map((m, c) => -m / STD[c]));
    const x = new ort.Tensor('float32', t, [1, 3, H, W]), r = await det.run({ [det.inputNames[0]]: x }), y = r[det.outputNames[0]], map = y.data;
    const boxes = boxesOf(map, W, H, im.width, im.height, o); x.dispose(); y.dispose(); return boxes;
  }
  function boxesOf(map, W, H, dw, dh, o) {
    const n = W * H, seen = buf('seen', Uint8Array, n).fill(0), stack = buf('stack', Int32Array, n), out = [];
    for (let s = 0; s < n; s++) {
      if (seen[s] || !(map[s] > o.thresh)) continue;
      let sp = 0; stack[sp++] = s; seen[s] = 1; const lo = new Map(), hi = new Map();
      while (sp) {
        const i = stack[--sp], xx = i % W, yy = (i - xx) / W, a = lo.get(yy), b = hi.get(yy);
        if (a === undefined || xx < a) lo.set(yy, xx); if (b === undefined || xx > b) hi.set(yy, xx);
        for (let dy = -1; dy <= 1; dy++) { const ny = yy + dy; if (ny < 0 || ny >= H) continue; for (let dx = -1; dx <= 1; dx++) { const nx = xx + dx; if (nx < 0 || nx >= W) continue; const j = ny * W + nx; if (!seen[j] && map[j] > o.thresh) { seen[j] = 1; stack[sp++] = j; } } }
      }
      const pts = []; for (const [yy, a] of lo) { pts.push([a, yy]); const b = hi.get(yy); if (b !== a) pts.push([b, yy]); }
      const R = smallestBox(hull(pts)); if (!R || Math.min(R.w, R.h) < 3) continue;
      if (meanIn(map, W, H, R) < o.boxThresh) continue;
      const d = R.w * R.h * o.unclip / (2 * (R.w + R.h)); R.w += 2 * d; R.h += 2 * d; if (Math.min(R.w, R.h) < 5) continue;
      const c = corners(R).map(q => [Math.min(dw, Math.max(0, Math.round(q[0] / W * dw))), Math.min(dh, Math.max(0, Math.round(q[1] / H * dh)))]);
      out.push(order(c));
    }
    out.sort((a, b) => a[0][1] - b[0][1] || a[0][0] - b[0][0]);
    for (let i = 0; i < out.length - 1; i++) for (let j = i; j >= 0; j--) { if (Math.abs(out[j + 1][0][1] - out[j][0][1]) < 10 && out[j + 1][0][0] < out[j][0][0]) { const q = out[j]; out[j] = out[j + 1]; out[j + 1] = q; } else break; }
    return out;
  }
  function hull(p) {
    p.sort((a, b) => a[0] - b[0] || a[1] - b[1]); if (p.length < 3) return p;
    const X = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]), L = [], U = [];
    for (const q of p) { while (L.length > 1 && X(L[L.length - 2], L[L.length - 1], q) <= 0) L.pop(); L.push(q); }
    for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (U.length > 1 && X(U[U.length - 2], U[U.length - 1], q) <= 0) U.pop(); U.push(q); }
    L.pop(); U.pop(); return L.concat(U);
  }
  function smallestBox(h) {   // the tightest turned box round the points; ux,uy = direction of its width
    let best = null; if (h.length < 2) return null;
    for (let i = 0; i < h.length; i++) {
      const a = h[i], b = h[(i + 1) % h.length], l = Math.hypot(b[0] - a[0], b[1] - a[1]); if (!l) continue;
      const ux = (b[0] - a[0]) / l, uy = (b[1] - a[1]) / l; let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
      for (const q of h) { const u = q[0] * ux + q[1] * uy, v = -q[0] * uy + q[1] * ux; if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v; }
      const A = (u1 - u0) * (v1 - v0); if (!best || A < best.A) { const u = (u0 + u1) / 2, v = (v0 + v1) / 2; best = { A, ux, uy, w: u1 - u0, h: v1 - v0, cx: u * ux - v * uy, cy: u * uy + v * ux }; }
    }
    return best;
  }
  function corners(R) { const a = R.w / 2, b = R.h / 2; return [[-a, -b], [a, -b], [a, b], [-a, b]].map(q => [R.cx + q[0] * R.ux - q[1] * R.uy, R.cy + q[0] * R.uy + q[1] * R.ux]); }
  function order(c) { const p = c.slice().sort((a, b) => a[0] - b[0]), L = p[1][1] > p[0][1] ? [p[0], p[1]] : [p[1], p[0]], r = p[3][1] > p[2][1] ? [p[2], p[3]] : [p[3], p[2]]; return [L[0], r[0], r[1], L[1]]; }
  function meanIn(map, W, H, R) {
    const c = corners(R), xs = c.map(q => q[0]), ys = c.map(q => q[1]), x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(W - 1, Math.ceil(Math.max(...xs))), y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
    let s = 0, n = 0; const a = R.w / 2 + 0.5, b = R.h / 2 + 0.5;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) { const dx = x - R.cx, dy = y - R.cy; if (Math.abs(dx * R.ux + dy * R.uy) <= a && Math.abs(-dx * R.uy + dy * R.ux) <= b) { s += map[y * W + x]; n++; } }
    return n ? s / n : 0;
  }

  function crop(im, q) {   // straighten one line out of the picture; a tall one is laid on its side
    const D = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), w = Math.max(1, Math.floor(Math.max(D(q[0], q[1]), D(q[2], q[3])))), h = Math.max(1, Math.floor(Math.max(D(q[0], q[3]), D(q[1], q[2]))));
    const tall = h / w >= 1.5, W = tall ? h : w, H = tall ? w : h, out = new Uint8ClampedArray(W * H * 3), S = im.data, iw = im.width, ih = im.height; let p = 0;
    for (let Y = 0; Y < H; Y++) for (let X = 0; X < W; X++) {
      const x = tall ? w - 1 - Y : X, y = tall ? X : Y, u = x / w, v = y / h, a = (1 - u) * (1 - v), b = u * (1 - v), c = u * v, d = (1 - u) * v;
      let sx = a * q[0][0] + b * q[1][0] + c * q[2][0] + d * q[3][0], sy = a * q[0][1] + b * q[1][1] + c * q[2][1] + d * q[3][1];
      if (sx < 0) sx = 0; if (sy < 0) sy = 0; if (sx > iw - 1) sx = iw - 1; if (sy > ih - 1) sy = ih - 1;
      const x0 = sx | 0, y0 = sy | 0, x1 = x0 < iw - 1 ? x0 + 1 : x0, y1 = y0 < ih - 1 ? y0 + 1 : y0, fx = sx - x0, fy = sy - y0, i = (y0 * iw + x0) * 4, j = (y0 * iw + x1) * 4, k = (y1 * iw + x0) * 4, l = (y1 * iw + x1) * 4;
      for (let e = 0; e < 3; e++) { const t = S[i + e] + (S[j + e] - S[i + e]) * fx, m = S[k + e] + (S[l + e] - S[k + e]) * fx; out[p++] = t + (m - t) * fy; }
    }
    return { data: out, w: W, h: H, tall };
  }
  function upside(c) { const n = c.w * c.h, o = new Uint8ClampedArray(n * 3); for (let i = 0; i < n; i++) { const a = i * 3, b = (n - 1 - i) * 3; o[a] = c.data[b]; o[a + 1] = c.data[b + 1]; o[a + 2] = c.data[b + 2]; } return { data: o, w: c.w, h: c.h, tall: c.tall }; }

  async function readLine(c, o) {
    const w = Math.max(1, Math.ceil(48 * c.w / c.h)), W = Math.max(o.recMin || 0, w, 8), n = W * 48, t = buf('line', Float32Array, n * 3).fill(0);
    resize(c.data, 3, c.w, c.h, w, 48, t, W, o.redOnly ? [0, 0, 0] : o.order === 'bgr' ? [2, 1, 0] : [0, 1, 2], [1 / 127.5, 1 / 127.5, 1 / 127.5], [-1, -1, -1]);
    const x = new ort.Tensor('float32', t, [1, 3, 48, W]), r = await rec.run({ [rec.inputNames[0]]: x }), y = r[rec.outputNames[0]], d = y.data, T = y.dims[1], C = y.dims[2];
    if (C !== keys.length) throw new Error('letter list has ' + keys.length + ' entries, the model wants ' + C);
    let last = -1, text = '', sum = 0, cnt = 0;
    for (let i = 0; i < T; i++) { const b = i * C; let m = 0, v = d[b]; for (let j = 1; j < C; j++) if (d[b + j] > v) { v = d[b + j]; m = j; } if (m !== last && m !== 0) { text += keys[m]; sum += v; cnt++; } last = m; }
    x.dispose(); y.dispose(); return { text, score: cnt ? sum / cnt : 0 };
  }

  async function pass(im, o) {
    const t0 = now(), B = await find(im, o), t1 = now(), lines = []; let extra = 0, tall = 0;
    for (const q of B) {
      const c = crop(im, q); if (c.tall) tall++; let r = await readLine(c, o);
      // no direction model here (Python had one): a tall line, or one read badly, is also tried upside down and the surer reading wins
      if (o.flipBelow && (c.tall ? r.score < 0.97 : r.score < o.flipBelow && c.w > c.h * 1.5)) { extra++; const f = await readLine(upside(c), o); if (f.score * Math.min(f.text.length, 4) > r.score * Math.min(r.text.length, 4)) { r = f; r.up = 1; } }
      lines.push([r.text, Math.round(r.score * 1000) / 1000, q, c.tall ? 1 : 0, r.up ? 1 : 0]);
    }
    return { lines, parts: [Math.round(t1 - t0) / 1000, Math.round(now() - t1) / 1000], extra, tall };
  }
  const letters = s => (s.match(/[A-Za-z0-9]/g) || []).length;
  const sure = (L, o) => L.filter(x => x[1] >= o.sureScore && letters(x[0]) >= o.sureLetters);
  function turned(im) { // a quarter turn clockwise
    const w = im.width, h = im.height, s = new Uint32Array(im.data.buffer, im.data.byteOffset, w * h), d = new Uint32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) d[x * h + (h - 1 - y)] = s[y * w + x];
    return { width: h, height: w, data: new Uint8ClampedArray(d.buffer) };
  }
  async function read(im, opt) {
    const o = Object.assign({}, DEF, opt), t0 = now(); let a = await pass(im, o); const firstMs = now() - t0, s1 = sure(a.lines, o); let second = null; const first = a; let other = null;
    // second try a quarter turn round: when most lines stand tall (sideways picture) or hardly any line is sure
    if (o.turn === 'always' || o.turn && (a.tall * 2 > a.lines.length || s1.length < o.sureLines)) {
      const b = await pass(turned(im), o), s2 = sure(b.lines, o), L = s => s.reduce((n, x) => n + letters(x[0]), 0); second = L(s2) > L(s1) ? 'used' : 'not better';
      other = b; if (second === 'used') a = b;
    }
    return { lines: a.lines, parts: a.parts, extra: a.extra, tall: first.tall, found: first.lines.length, both: o.turn === 'always' ? [first.lines, other.lines] : undefined, sure: sure(a.lines, o).length, firstSure: s1.length, firstMs: Math.round(firstMs), second, W: second === 'used' ? im.height : im.width, H: second === 'used' ? im.width : im.height, ms: Math.round(now() - t0) };
  }
  G.TagRead = { load, read, DEF };
})(typeof self !== 'undefined' ? self : window);
onmessage = async e => {
  const m = e.data;
  try { const out = m.do === 'load' ? await TagRead.load(m.files) : await TagRead.read({ width: m.width, height: m.height, data: new Uint8ClampedArray(m.buf) }, {}); postMessage({ id: m.id, out }); }
  catch (x) { postMessage({ id: m.id, err: String(x && x.message || x) }); }
};
