#!/usr/bin/env node
// The app's TIFF reader (web/app/js/tiffread.js) against files built here, with no packages and no
// browser (Node 22+: Blob and DecompressionStream are built in).
//
//   node tests/test_tiff.mjs
//
// The writer below shares no code with the reader: samples go through their bit patterns as
// BigInts, slow and literal. Every file is opened as a Uint8Array and as a Blob, and the decoded
// pixels must match what the original numbers map to exactly.
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// the app's modules are .js files outside a "type": "module" package: import them by content
const load = (f) => import(`data:text/javascript;base64,${readFileSync(join(ROOT, "web", "app", "js", f)).toString("base64")}`);
const { isTiff, openTiff } = await load("tiffread.js");
const { TiffStream } = await load("stackio.js");

const failures = [];
const check = (name, ok, info = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${info ? "  " + info : ""}`);
  if (!ok) failures.push(name);
};
/** Runs fn (which throws or rejects when something is wrong; may return a remark) as one check. */
const test = async (name, fn) => {
  try { check(name, true, (await fn()) || ""); } catch (e) { check(name, false, e.message); }
};
const equal = (a, b, what) => { if (a !== b) throw new Error(`${what}: ${a} instead of ${b}`); };

let seed = 12345;
const random = () => {  // mulberry32: the same files every run
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
};

// ── the writer ──

const scratch = new DataView(new ArrayBuffer(8));
/** A number's bit pattern in the given sample format, as an unsigned BigInt. */
function pattern(v, bits, format) {
  if (format !== 3) return BigInt.asUintN(bits, BigInt(v));
  if (bits === 64) { scratch.setFloat64(0, v); return scratch.getBigUint64(0); }
  if (bits === 32) { scratch.setFloat32(0, v); return BigInt(scratch.getUint32(0)); }
  // 16-bit float; the tests only use values it can hold
  const s = v < 0 || Object.is(v, -0) ? 0x8000 : 0, a = Math.abs(v);
  if (Number.isNaN(v)) return 0x7e00n;
  if (a === Infinity) return BigInt(s | 0x7c00);
  if (a < 2 ** -14) return BigInt(s | (a * 2 ** 24));
  const e = Math.floor(Math.log2(a));
  return BigInt(s | ((e + 15) << 10) | ((a / 2 ** e - 1) * 1024));
}

/** One row of bit patterns → bytes: whole-byte samples in the file's order, others packed from the top bit. */
function packRow(row, bits, le) {
  const out = new Uint8Array(Math.ceil((row.length * bits) / 8));
  if (bits % 8 === 0) {
    const n = bits / 8;
    row.forEach((v, i) => { for (let k = 0; k < n; k++) out[i * n + (le ? k : n - 1 - k)] = Number((v >> BigInt(8 * k)) & 255n); });
  } else {
    row.forEach((v, i) => { for (let k = 0; k < bits; k++) if ((v >> BigInt(bits - 1 - k)) & 1n) out[(i * bits + k) >> 3] |= 128 >> ((i * bits + k) & 7); });
  }
  return out;
}

function encodeRow(row, spp, pg, le) {
  const { bits, predictor = 1 } = pg;
  if (predictor === 2) row = row.map((v, i) => (i < spp ? v : BigInt.asUintN(bits, v - row[i - spp])));
  if (predictor !== 3) return packRow(row, bits, le);
  const n = bits / 8, bytes = new Uint8Array(row.length * n);
  row.forEach((v, i) => { for (let k = 0; k < n; k++) bytes[k * row.length + i] = Number((v >> BigInt(8 * (n - 1 - k))) & 255n); });
  return bytes.map((v, i) => (i < spp ? v : v - bytes[i - spp]));
}

function lzw(src) {
  const out = [];
  let acc = 0, have = 0, width = 9, next = 258, table = new Map(), clears = 0;
  const emit = (code) => {
    acc = (acc << width) | code;
    have += width;
    while (have >= 8) { have -= 8; out.push((acc >>> have) & 255); }
    acc &= (1 << have) - 1;
  };
  const clear = () => { emit(256); clears++; width = 9; next = 258; table = new Map(); };
  const added = () => {  // the TIFF 6.0 rule: widen once entries 511, 1023, 2047 exist, clear at 4094
    if (next === 4095) clear();
    else if (next === 1 << width) width++;
  };
  clear();
  let cur = src[0];
  for (let i = 1; i < src.length; i++) {
    const key = cur * 256 + src[i];
    if (table.has(key)) { cur = table.get(key); continue; }
    emit(cur);
    table.set(key, next++);
    added();
    cur = src[i];
  }
  emit(cur);
  next++;
  added();
  emit(257);
  if (have) out.push((acc << (8 - have)) & 255);
  lzw.clears = clears;
  return Uint8Array.from(out);
}

function packbits(src) {
  const out = [128];  // a no-op, which readers must skip
  for (let i = 0; i < src.length;) {
    let run = 1;
    while (run < 128 && src[i + run] === src[i]) run++;
    if (run > 1) { out.push(257 - run, src[i]); i += run; continue; }
    const from = i;
    while (i < src.length && i - from < 128 && src[i] !== src[i + 1]) i++;
    out.push(i - from - 1, ...src.slice(from, i));
  }
  return Uint8Array.from(out);
}

const reverseBits = (b) => b.map((v) => parseInt(v.toString(2).padStart(8, "0").split("").reverse().join(""), 2));
const COMPRESS = { 1: (b) => b, 5: lzw, 8: (b) => deflateSync(b), 32946: (b) => deflateSync(b), 32773: packbits };

/** A page's strips or tiles, encoded; missing tile pixels are filled with a value that must not show. */
function encodeBlocks(pg, le) {
  const { w, h, samples = 1, data, bits, format = 1, tile, rows = h, planar = 1, compression = 1 } = pg;
  const bw = tile ? tile[0] : w, bh = tile ? tile[1] : rows, blocks = [];
  const pad = pattern(format === 3 ? 12 : 1, bits, format);
  const pats = Array.from(data, (v) => pattern(v, bits, format));
  const spp = planar === 2 ? 1 : samples;
  for (let p = 0; p < (planar === 2 ? samples : 1); p++) {
    for (let y0 = 0; y0 < h; y0 += bh) {
      for (let x0 = 0; x0 < w; x0 += bw) {
        const parts = [];
        for (let y = y0; y < (tile ? y0 + bh : Math.min(h, y0 + bh)); y++) {
          const row = [];
          for (let x = x0; x < x0 + bw; x++) for (let s = 0; s < spp; s++) row.push(x < w && y < h ? pats[(y * w + x) * samples + p + s] : pad);
          parts.push(...encodeRow(row, spp, pg, le));
        }
        const b = COMPRESS[compression](Uint8Array.from(parts));
        blocks.push(pg.fillOrder === 2 ? reverseBits(b) : b);
      }
    }
  }
  return blocks;
}

/**
 * A TIFF file. Pages: { w, h, bits, data (numbers, channels together), samples, format, ph,
 * compression, predictor, planar, rows (per strip) or tile, colorMap, extra, subfile, text, tags }.
 * tags[number] = [type, values] adds or replaces a tag, null drops it. dirFirst puts the
 * directories before the pixels; next = (k) => index of the page after page k (-1: none).
 */
function writeTiff(pages, { le = true, big = false, dirFirst = false, next = (k) => (k + 1 < pages.length ? k + 1 : -1), tail = 0 } = {}) {
  const word = big ? 8 : 4, head = big ? 8 : 2, entry = big ? 20 : 12, longType = big ? 16 : 4;
  const SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 16: 8 };
  const files = pages.map((pg) => {
    const blocks = encodeBlocks(pg, le), samples = pg.samples || 1;
    const tags = {
      256: [4, [pg.w]], 257: [4, [pg.h]], 258: [3, Array(samples).fill(pg.bits)], 259: [3, [pg.compression || 1]],
      262: [3, [pg.ph ?? 1]], 277: [3, [samples]],
    };
    if (pg.subfile) tags[254] = [4, [pg.subfile]];
    if (pg.fillOrder) tags[266] = [3, [pg.fillOrder]];
    if (pg.text) tags[270] = [2, [...pg.text, "\0"].map((c) => c.charCodeAt(0))];
    if (pg.planar) tags[284] = [3, [pg.planar]];
    if (pg.predictor) tags[317] = [3, [pg.predictor]];
    if (pg.colorMap) tags[320] = [3, pg.colorMap];
    if (pg.extra) tags[338] = [3, pg.extra];
    if (pg.format) tags[339] = [3, Array(samples).fill(pg.format)];
    const at = pg.tile ? 324 : 273, len = pg.tile ? 325 : 279;
    if (pg.tile) { tags[322] = [3, [pg.tile[0]]]; tags[323] = [3, [pg.tile[1]]]; }
    else if (pg.rows) tags[278] = [3, [pg.rows]];
    tags[at] = [longType, blocks.map(() => 0)];
    tags[len] = [longType, blocks.map((b) => b.length)];
    return { pg, blocks, tags, at };
  });
  const list = (f) => {
    const all = { ...f.tags, ...f.pg.tags };
    return Object.keys(all).map(Number).sort((a, b) => a - b).filter((t) => all[t]).map((t) => [t, ...all[t]]);
  };
  let off = big ? 16 : 8;
  const putBlocks = (f) => f.blocks.forEach((b, i) => { f.tags[f.at][1][i] = off; off += b.length; });
  const putDir = (f) => {
    f.dir = off;
    f.extra = off + head + entry * list(f).length + word;
    off = list(f).reduce((o, [, type, v]) => o + (SIZE[type] * v.length > word ? SIZE[type] * v.length : 0), f.extra);
  };
  if (dirFirst) { files.forEach(putDir); files.forEach(putBlocks); } else files.forEach((f) => { putBlocks(f); putDir(f); });
  const out = new Uint8Array(off + tail), v = new DataView(out.buffer);
  const put = { 1: (p, x) => v.setUint8(p, x), 2: (p, x) => v.setUint8(p, x), 3: (p, x) => v.setUint16(p, x, le), 4: (p, x) => v.setUint32(p, x, le), 5: () => {}, 16: (p, x) => v.setBigUint64(p, BigInt(x), le) };
  out.set(le ? [0x49, 0x49] : [0x4d, 0x4d]);
  put[3](2, big ? 43 : 42);
  if (big) put[3](4, 8);
  put[longType](big ? 8 : 4, files[0].dir);
  files.forEach((f, k) => {
    f.blocks.forEach((b, i) => out.set(b, f.tags[f.at][1][i]));
    const tags = list(f);
    put[big ? 16 : 3](f.dir, tags.length);
    let extra = f.extra;
    tags.forEach(([tag, type, values], i) => {
      const p = f.dir + head + entry * i, size = SIZE[type];
      put[3](p, tag);
      put[3](p + 2, type);
      put[longType](p + 4, values.length);
      let at = p + 4 + word;
      if (size * values.length > word) { put[longType](at, extra); at = extra; extra += size * values.length; }
      values.forEach((x, j) => put[type](at + size * j, x));
    });
    const n = next(k);
    put[longType](f.dir + head + entry * tags.length, n < 0 ? 0 : files[n].dir);
  });
  return out;
}

// ── what the pixels should be, from the original numbers ──

/** The RGBA a page should decode to: 8-bit unsigned as it is, all else stretched between its extremes. */
function expected(pg) {
  const { w, h, samples = 1, data, bits, format = 1, ph = 1 } = pg, c = ph === 2 ? 3 : 1;
  const used = [];
  for (let i = 0; i < w * h; i++) for (let s = 0; s < c; s++) used.push(data[i * samples + s]);
  const finite = used.filter(Number.isFinite);
  const lo = finite.reduce((a, b) => Math.min(a, b), Infinity), hi = finite.reduce((a, b) => Math.max(a, b), -Infinity);
  const map = (v) => {
    if (bits === 8 && format === 1) return ph === 0 ? 255 - v : v;
    if (!Number.isFinite(v) || hi === lo) return 0;
    const g = Math.round((255 * (v - lo)) / (hi - lo));
    return ph === 0 ? 255 - g : g;
  };
  const out = new Uint8ClampedArray(4 * w * h);
  for (let i = 0; i < w * h; i++) {
    for (let k = 0; k < 3; k++) out[4 * i + k] = map(used[i * c + (c === 3 ? k : 0)]);
    out[4 * i + 3] = 255;
  }
  return out;
}

function samePixels(got, want, w, h, what) {
  equal(`${got.w} × ${got.h}`, `${w} × ${h}`, `${what}: size`);
  if (!(got.rgba instanceof Uint8ClampedArray)) throw new Error(`${what}: rgba is not a Uint8ClampedArray`);
  equal(got.rgba.length, want.length, `${what}: length`);
  for (let i = 0; i < want.length; i++) {
    if (got.rgba[i] !== want[i]) throw new Error(`${what}: pixel (${(i >> 2) % w}, ${Math.floor((i >> 2) / w)}) channel ${i & 3} is ${got.rgba[i]} instead of ${want[i]}`);
  }
}

/** Writes the pages, opens the file both ways, decodes every page and compares. Returns the notes. */
async function roundTrip(pages, opts = {}, wants = pages.map(expected)) {
  const bytes = writeTiff(pages, opts), before = bytes.slice();
  if (!isTiff(bytes)) throw new Error("isTiff is false");
  const notes = [];
  for (const [how, blob] of [["bytes", bytes], ["blob", new Blob([bytes])]]) {
    const t = await openTiff(blob);
    equal(t.pages.length, wants.length, `${how}: pages`);
    for (let k = 0; k < wants.length; k++) {
      const got = await t.decode(k);
      samePixels(got, wants[k], got.w, got.h, `${how}, page ${k + 1}`);
      equal(`${t.pages[k].w} × ${t.pages[k].h}`, `${got.w} × ${got.h}`, "page info");
      notes[k] = got.note;
    }
  }
  if (bytes.some((v, i) => v !== before[i])) throw new Error("the reader changed the caller's bytes");
  return notes;
}

const values = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const uint = (bits) => () => Math.floor(random() * 2 ** bits);
const sint = (bits) => () => Math.floor(random() * 2 ** bits) - 2 ** (bits - 1);
const float32 = (i) => [NaN, Infinity, -Infinity][i - 5] ?? Math.fround((random() - 0.3) * 1000);
const float64 = (i) => (i === 4 ? NaN : (random() - 0.6) * 1e-3);
const float16 = (i) => [NaN, -Infinity, 2 ** -24, -65504][i - 7] ?? (Math.floor(random() * 2048) - 1024) / 8;

// ── the value types, each through every layout, byte order and compression ──

const TYPES = [
  ["1-bit", 1, 1, uint(1)], ["2-bit", 2, 1, uint(2)], ["4-bit", 4, 1, uint(4)], ["8-bit", 8, 1, uint(8)],
  ["12-bit", 12, 1, uint(12)], ["16-bit", 16, 1, uint(16)], ["32-bit", 32, 1, uint(32)],
  ["signed 8-bit", 8, 2, sint(8)], ["signed 16-bit", 16, 2, sint(16)], ["signed 32-bit", 32, 2, sint(32)],
  ["16-bit float", 16, 3, float16], ["32-bit float", 32, 3, float32], ["64-bit float", 64, 3, float64],
];
const LAYOUTS = [{}, { rows: 4 }, { tile: [16, 16] }];
const CHANNELS = [
  { ph: 1 }, { ph: 0 }, { ph: 1, samples: 2, extra: [2] }, { ph: 2, samples: 3 },
  { ph: 2, samples: 3, planar: 2 }, { ph: 2, samples: 4, extra: [1] }, { ph: 2, samples: 4, extra: [2], planar: 2 },
];
const W = 21, H = 18;  // not a multiple of the tile, the strip or 8

for (const [name, bits, format, value] of TYPES) {
  await test(`${name}: strips, tiles, gray and RGB, both byte orders, every compression and predictor`, async () => {
    let n = 0;
    for (const ch of CHANNELS) {
      const data = values(W * H * (ch.samples || 1), value);
      for (const layout of LAYOUTS) {
        for (const compression of [1, 5, 8, 32773]) {
          const predictors = compression === 1 || bits % 8 ? [undefined] : format === 3 ? [1, 2, 3] : [1, 2];
          for (const predictor of predictors) {
            const le = n % 2 === 0, big = n % 3 === 0, dirFirst = n % 5 === 0;
            // both byte orders for each, unless it makes no difference to the samples
            for (const order of bits > 8 && bits !== 12 ? [le, !le] : [le]) {
              const pg = { w: W, h: H, bits, format, data, compression, predictor, ...ch, ...layout };
              try { await roundTrip([pg], { le: order, big, dirFirst }); } catch (e) {
                throw new Error(`${JSON.stringify({ ...ch, ...layout, compression, predictor, le: order, big })}: ${e.message}`);
              }
            }
            n++;
          }
        }
      }
    }
    return `${n} files`;
  });
}

// ── compression ──

const gray8 = (w, h, f, more) => ({ w, h, bits: 8, data: values(w * h, f), ...more });

await test("LZW with many ClearCodes (noise) and long repeats (flat and periodic data)", async () => {
  await roundTrip([gray8(200, 150, uint(8), { compression: 5 })]);
  const clears = lzw.clears;
  if (clears < 5) throw new Error(`the noise made only ${clears} ClearCodes`);
  await roundTrip([gray8(300, 200, () => 7, { compression: 5 }), gray8(300, 200, (i) => i % 3, { compression: 5 }), gray8(1, 1, () => 9, { compression: 5 })]);
  // every output length around the 9 → 10-bit switch
  for (let n = 250; n < 262; n++) await roundTrip([gray8(n, 1, uint(8), { compression: 5 })]);
  for (let n = 500; n < 520; n += 3) await roundTrip([gray8(n, 2, uint(8), { compression: 5 })]);
  return `${clears} ClearCodes`;
});
await test("PackBits runs over 128 and no-op bytes", () =>
  roundTrip([gray8(700, 3, (i) => (i % 700 < 400 ? 5 : uint(8)()), { compression: 32773 })]).then(() => ""));
await test("Deflate under its old number, 32946", () => roundTrip([gray8(50, 40, uint(8), { compression: 32946 })]).then(() => ""));
await test("Deflate with bytes after the end of the stream", async () => {
  const pg = gray8(40, 30, uint(8), { compression: 8 });
  const bytes = writeTiff([pg], { dirFirst: true, tail: 3 });
  const t = await openTiff(patchTag(bytes, 279, (v) => v + 3));
  samePixels(await t.decode(0), expected(pg), 40, 30, "pixels");
});
await test("thousands of one-row strips", () => roundTrip([gray8(5, 3000, uint(8), { compression: 8, rows: 1 })]).then(() => ""));
await test("reversed bit order (FillOrder 2)", () =>
  roundTrip([{ w: 21, h: 9, bits: 1, data: values(189, uint(1)), fillOrder: 2 }, gray8(21, 9, uint(8), { fillOrder: 2, compression: 5 })]).then(() => ""));

// ── color and value mapping ──

await test("palette: 8, 4 and 2 bits, and a map written in 8-bit values", async () => {
  for (const [bits, scale] of [[8, 257], [4, 257], [2, 257], [8, 1]]) {
    const n = 2 ** bits, map8 = values(3 * n, uint(8));
    const pg = { w: 19, h: 7, bits, ph: 3, data: values(19 * 7, uint(bits)), colorMap: map8.map((v) => v * scale) };
    const want = new Uint8ClampedArray(pg.data.flatMap((v) => [map8[v], map8[n + v], map8[2 * n + v], 255]));
    equal((await roundTrip([pg], {}, [want]))[0], "color palette", "note");
  }
});
await test("the mapping and its note", async () => {
  const note = async (pg, pixels) => {
    const t = await openTiff(writeTiff([{ w: pg.data.length, h: 1, ...pg }]));
    const got = await t.decode(0);
    equal([...got.rgba].filter((_, i) => i % 4 === 0).join(), pixels.join(), `pixels (${got.note})`);
    return got.note;
  };
  equal(await note({ bits: 8, data: [10, 20, 200] }, [10, 20, 200]), "", "8-bit");
  equal(await note({ bits: 8, ph: 0, data: [0, 20, 255] }, [255, 235, 0]), "inverted (white is zero)", "8-bit inverted");
  equal(await note({ bits: 16, data: [312, 4095, 1000] }, [0, 255, 46]), "16-bit, shown from 312 to 4095", "16-bit");
  equal(await note({ bits: 16, ph: 0, data: [0, 1000] }, [255, 0]), "16-bit, shown from 0 to 1000, inverted (white is zero)", "16-bit inverted");
  equal(await note({ bits: 16, format: 2, data: [-100, 0, 100] }, [0, 128, 255]), "16-bit signed, shown from -100 to 100", "signed");
  equal(await note({ bits: 32, format: 3, data: [NaN, 0.123456, 1, Infinity] }, [0, 0, 255, 0]), "32-bit float, shown from 0.1235 to 1", "float");
  equal(await note({ bits: 32, format: 3, ph: 0, data: [NaN, 0, 1, -Infinity] }, [0, 255, 0, 0]), "32-bit float, shown from 0 to 1, inverted (white is zero)", "float inverted");
  equal(await note({ bits: 16, data: [7, 7, 7] }, [0, 0, 0]), "16-bit, every value is 7, shown as black", "constant");
  equal(await note({ bits: 32, format: 3, data: [NaN, Infinity] }, [0, 0]), "32-bit float, no finite values, shown as black", "nothing finite");
  equal(await note({ bits: 64, format: 3, data: [-1.7e308, 0, 1.7e308] }, [0, 128, 255]), "64-bit float, shown from -1.7e+308 to 1.7e+308", "the widest range");
  equal(await note({ bits: 8, samples: 3, w: 2, data: [1, 2, 3, 4, 5, 6] }, [1, 4]), "first of 3 channels", "gray with three channels");
});

// ── pages ──

await test("several pages of different sizes and kinds", () =>
  roundTrip([
    gray8(10, 11, uint(8)), { w: 7, h: 5, bits: 16, data: values(35, uint(12)), compression: 8 },
    { w: 6, h: 6, bits: 8, ph: 2, samples: 3, data: values(108, uint(8)), compression: 5 },
  ], { le: false }).then(() => ""));
await test("thumbnails, pyramid levels and masks are left out; a file with nothing else keeps them", async () => {
  const thumb = gray8(4, 4, uint(8), { subfile: 1 }), main = gray8(16, 16, uint(8)), mask = { w: 16, h: 16, bits: 1, ph: 4, data: values(256, uint(1)), subfile: 4 };
  await roundTrip([thumb, main, { ...thumb, subfile: 3 }, mask, main], {}, [expected(main), expected(main)]);
  await roundTrip([thumb]);
});
await test("page info", async () => {
  const t = await openTiff(writeTiff([{ w: 9, h: 4, bits: 16, format: 2, ph: 2, samples: 3, data: values(108, sint(16)), compression: 5 }]));
  equal(JSON.stringify(t.pages), '[{"w":9,"h":4,"bits":16,"samples":3,"format":2,"photometric":2,"compression":5}]', "pages");
});
await test("the app's own writer (TiffStream), gray and RGB", async () => {
  for (const c of [1, 3]) {
    const out = new TiffStream(), pages = values(4, () => Uint8Array.from(values(13 * 7 * c, uint(8))));
    pages.forEach((p) => out.addPage(13, 7, c, p));
    const t = await openTiff(new Blob(out.finish().parts));
    equal(t.pages.length, 4, "pages");
    for (let k = 0; k < 4; k++) {
      const got = await t.decode(k);
      samePixels(got, expected({ w: 13, h: 7, bits: 8, samples: c, ph: c === 3 ? 2 : 1, data: pages[k] }), 13, 7, `page ${k + 1}`);
      equal(got.note, "", "note");
    }
  }
});

/** A stand-in for a huge Blob: real bytes at the start, byteAt(offset) after them. Counts what is read. */
const fakeBlob = (start, size, byteAt) => ({
  size, read: 0, calls: 0,
  slice(a, b) {
    this.read += b - a;
    this.calls++;
    return { arrayBuffer: async () => Uint8Array.from({ length: b - a }, (_, i) => (a + i < start.length ? start[a + i] : byteAt(a + i))).buffer };
  },
});

await test("ImageJ hyperstack: one directory, images=N", async () => {
  const w = 12, h = 5, n = 4, all = values(w * h * n, uint(16));
  const first = { w, h, bits: 16, data: all.slice(0, w * h), rows: h, text: `ImageJ=1.54f\nimages=${n}\nslices=${n}\n` };
  const more = values(n - 1, (k) => all.slice((k + 1) * w * h, (k + 2) * w * h));
  const whole = writeTiff([first], { le: false, dirFirst: true, tail: 2 * w * h * (n - 1) });
  more.flat().forEach((v, i) => new DataView(whole.buffer).setUint16(whole.length - 2 * w * h * (n - 1) + 2 * i, v));
  const t = await openTiff(new Blob([whole]));
  equal(t.pages.length, n, "pages");
  for (let k = 0; k < n; k++) samePixels(await t.decode(k), expected({ ...first, data: all.slice(k * w * h, (k + 1) * w * h) }), w, h, `page ${k + 1}`);
  // a single page that kept its stack's description
  equal((await openTiff(writeTiff([first]))).pages.length, 1, "pages of a lone page");
});
await test("a 5 GB ImageJ stack is not read whole, and its last page is right", async () => {
  const w = 512, h = 512, n = 10000, f = (o) => (o % 251) ^ (o % 13);
  const start = writeTiff([{ w: 1, h: 1, bits: 16, data: [0], rows: h, text: `ImageJ=1.54f\nimages=${n}\n`, tags: { 256: [4, [w]], 257: [4, [h]], 279: [4, [2 * w * h]] } }], { dirFirst: true });
  const at = start.length - 2, blob = fakeBlob(start.subarray(0, at), at + 2 * w * h * n, f);
  const t = await openTiff(blob);
  equal(t.pages.length, n, "pages");
  if (blob.read > 1e5) throw new Error(`opening read ${blob.read} bytes`);
  blob.read = 0;
  const from = at + 2 * w * h * (n - 1);
  samePixels(await t.decode(n - 1), expected({ w, h, bits: 16, data: values(w * h, (i) => f(from + 2 * i) + 256 * f(from + 2 * i + 1)) }), w, h, "last page");
  equal(blob.read, 2 * w * h, "bytes read for a page");
  return `${(blob.size / 1e9).toFixed(1)} GB, page at byte ${from}`;
});
await test("only the asked-for page's strips are read, neighbours together", async () => {
  const pages = values(20, () => gray8(64, 64, uint(8), { rows: 1 })), bytes = writeTiff(pages);
  const blob = fakeBlob(bytes, bytes.length);
  const t = await openTiff(blob);
  blob.read = blob.calls = 0;
  samePixels(await t.decode(11), expected(pages[11]), 64, 64, "page 12");
  equal(`${blob.read} bytes in ${blob.calls} read`, "4096 bytes in 1 read", "decoding");
});

// ── missing and damaged parts ──

/** The file with the first directory's value of `tag` changed (classic, little-endian, inline values). */
function patchTag(bytes, tag, f) {
  const out = bytes.slice(), v = new DataView(out.buffer), dir = v.getUint32(4, true);
  for (let i = 0, n = v.getUint16(dir, true); i < n; i++) {
    const p = dir + 2 + 12 * i;
    if (v.getUint16(p, true) === tag) v.setUint32(p + 8, f(v.getUint32(p + 8, true)), true);
  }
  return out;
}
/** Opens and decodes everything; must fail with an error whose message matches. */
async function rejects(bytes, pattern_) {
  let pixels = 0;
  try {
    const t = await openTiff(bytes);
    for (let k = 0; k < t.pages.length; k++) pixels += (await t.decode(k)).rgba.length / 4;
  } catch (e) {
    if (!(e instanceof Error) || !pattern_.test(e.message)) throw new Error(`failed with "${e.message}", not ${pattern_}`);
    return e.message;
  }
  throw new Error(`gave ${pixels} pixels instead of an error`);
}
const plain = { w: 8, h: 6, bits: 8, data: values(48, uint(8)) };
const long = (v) => [4, [v]];

await test("no StripByteCounts: derived when uncompressed, an error when not", async () => {
  await roundTrip([{ ...plain, rows: 4, tags: { 279: null } }]);
  await roundTrip([{ ...plain, rows: 4, tags: { 279: [4, [0, 0]] } }]);
  return rejects(writeTiff([{ ...plain, compression: 5, tags: { 279: null } }]), /how long strip 1 of page 1 is/);
});
await test("a leftover predictor tag on uncompressed data is ignored", () =>
  roundTrip([{ ...plain, tags: { 317: [3, [2]] } }]).then(() => ""));
await test("blank tiles left out of a sparse file are 0", async () => {
  const pg = gray8(32, 16, uint(8), { tile: [16, 16] }), bytes = writeTiff([pg]);
  const at = new DataView(bytes.buffer).getUint32(4, true);
  const t = await openTiff(writeTiff([{ ...pg, tags: { 324: [4, [8, 0]], 325: [4, [256, 0]] } }]));
  samePixels(await t.decode(0), expected({ ...pg, data: pg.data.map((v, i) => (i % 32 < 16 ? v : 0)) }), 32, 16, "pixels");
  if (at < 8 + 512) throw new Error("the test file is not laid out as assumed");
  return rejects(writeTiff([{ ...pg, tags: { 324: [4, [0, 0]], 325: [4, [0, 0]] } }]), /holds no pixels/);
});
await test("not a TIFF", async () => {
  equal(isTiff(new Uint8Array(0)), false, "empty");
  equal(isTiff(Uint8Array.of(0x89, 0x50, 0x4e, 0x47)), false, "PNG");
  equal(isTiff(Uint8Array.of(0x49, 0x49, 0, 42)), false, "mixed byte order");
  await rejects(new Uint8Array(0), /not a TIFF/);
  return rejects(Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4, 5), /not a TIFF/);
});
await test("a file cut short at any byte is an error", async () => {
  let n = 0;
  for (const compression of [1, 5, 8]) {
    for (const opts of [{}, { dirFirst: true }, { big: true, le: false }]) {
      const bytes = writeTiff([plain, { ...plain, bits: 16, compression, rows: 2 }], opts);
      for (let end = 0; end < bytes.length; end++, n++) {
        await rejects(end % 2 ? new Blob([bytes.subarray(0, end)]) : bytes.subarray(0, end), /cut short|not a TIFF/).catch((e) => { throw new Error(`cut at ${end} of ${bytes.length}: ${e.message}`); });
      }
    }
  }
  return `${n} cuts`;
});
await test("compressed data that ends early is an error", async () => {
  for (const compression of [5, 8, 32773]) await rejects(patchTag(writeTiff([{ ...plain, compression }]), 279, (v) => v >> 1), /unpacks to \d+ bytes instead of 48/);
});
await test("a wrong LZW code and the old LZW variant are errors", async () => {
  const at = 8, bad = writeTiff([{ ...plain, compression: 5 }]);
  bad.set([0x80, 0x7f, 0xff], at);  // ClearCode, then a code past the table
  await rejects(bad, /LZW data is damaged/);
  bad.set([0, 1], at);
  return rejects(bad, /old .*LZW/);
});
await test("a page list that runs in a circle", async () => {
  await rejects(writeTiff([plain], { next: () => 0 }), /circle/);
  return rejects(writeTiff([plain, plain, plain], { next: (k) => [1, 2, 1][k] }), /circle/);
});
await test("no pages at all", () => rejects(Uint8Array.of(0x49, 0x49, 42, 0, 0, 0, 0, 0), /no pages/));
await test("zero and absurd sizes", async () => {
  await rejects(writeTiff([{ ...plain, tags: { 256: long(0) } }]), /0 × 6 pixels/);
  await rejects(writeTiff([{ ...plain, tags: { 257: long(0) } }]), /8 × 0 pixels/);
  await rejects(writeTiff([{ ...plain, tags: { 277: [3, [0]] } }]), /0 samples/);
  await rejects(writeTiff([{ ...plain, tile: [16, 16], tags: { 322: long(0) } }]), /tiles of 0 × 16/);
  await rejects(writeTiff([{ ...plain, tags: { 278: long(0) } }]), /strips of 8 × 0/);
  return rejects(writeTiff([{ ...plain, tags: { 256: long(4e9), 257: long(4e9) } }]), /too large/);
});
await test("missing tags", async () => {
  await rejects(writeTiff([{ ...plain, tags: { 256: null } }]), /width and height/);
  await rejects(writeTiff([{ ...plain, tags: { 257: null } }]), /width and height/);
  return rejects(writeTiff([{ ...plain, tags: { 273: null } }]), /where its pixels are/);
});
await test("too few strips, and strips too short for the page", async () => {
  await rejects(writeTiff([{ ...plain, tags: { 278: long(2) } }]), /lists 1 strips but needs 3/);
  return rejects(writeTiff([{ ...plain, tags: { 279: long(40) } }]), /40 bytes instead of 48/);
});
await test("damaged directories", async () => {
  await rejects(writeTiff([{ ...plain, tags: { 256: [5, [0]] } }]), /field type 5/);
  const many = writeTiff([{ ...plain, rows: 1 }]), dir = new DataView(many.buffer).getUint32(4, true);
  for (let p = dir + 2; p < many.length - 12; p += 12) if (many[p] === 273 % 256 && many[p + 1] === 1) many.fill(255, p + 4, p + 7);
  return rejects(many, /cut short/);
});
await test("BigTIFF offsets above 2^53", () => {
  const bytes = writeTiff([plain], { big: true });
  new DataView(bytes.buffer).setBigUint64(8, 2n ** 60n, true);
  return rejects(bytes, /2\^53/);
});
await test("unsupported kinds say what they are", async () => {
  const kinds = [
    [{ 259: [3, [7]] }, /JPEG compression.*re-save/], [{ 259: [3, [6]] }, /old-style JPEG/], [{ 259: long(50000) }, /Zstandard/],
    [{ 259: long(50001) }, /WebP/], [{ 259: long(34712) }, /JPEG 2000/], [{ 259: [3, [4]] }, /CCITT/], [{ 259: [3, [999]] }, /unknown compression \(999\)/],
    [{ 262: [3, [6]] }, /YCbCr/], [{ 262: [3, [5]] }, /CMYK/], [{ 262: [3, [2]] }, /RGB but has 1 sample/], [{ 262: [3, [3]] }, /palette/],
    [{ 258: [3, [24]] }, /24-bit integer/], [{ 339: [3, [6]] }, /complex/], [{ 259: [3, [5]], 317: [3, [9]] }, /predictor 9/],
  ];
  for (const [tags, re] of kinds) await rejects(writeTiff([{ ...plain, tags }]), re);
  return rejects(writeTiff([{ ...plain, tags: { 259: [3, [7]] } }]), /./);
});
await test("a page number that does not exist", async () => {
  const t = await openTiff(writeTiff([plain]));
  for (const k of [-1, 1, 0.5]) await t.decode(k).then(() => { throw new Error(`page ${k} decoded`); }, (e) => { if (!/no page/.test(e.message)) throw e; });
});
await test("random damage never hangs and never fails without a plain message", async () => {
  const kinds = [
    { ...plain, compression: 5 }, { ...plain, compression: 8, rows: 2 }, { ...plain, compression: 32773 }, { ...plain, tile: [16, 16] },
    { w: 8, h: 6, bits: 32, format: 3, data: values(48, float32), compression: 8, predictor: 3 },
  ];
  const t0 = performance.now();
  let failed = 0, n = 0;
  for (; n < 3000 && performance.now() - t0 < 3000; n++) {
    const bytes = writeTiff([kinds[n % kinds.length]], { dirFirst: n % 2 === 0, big: n % 3 === 0, le: n % 7 !== 0 });
    for (let k = 1 + (n % 4); k; k--) bytes[Math.floor(random() * bytes.length)] = Math.floor(random() * 256);
    try {
      const t = await openTiff(bytes);
      for (let k = 0; k < t.pages.length; k++) await t.decode(k);
    } catch (e) {
      failed++;
      if (!/TIFF/.test(e.message)) throw new Error(`file ${n} failed with ${e.name}: ${e.message}`);
    }
  }
  return `${n} files, ${failed} refused`;
});

console.log(failures.length ? `\n${failures.length} failed` : "\nall passed");
process.exit(failures.length ? 1 : 0);
