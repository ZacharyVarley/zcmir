// A TIFF reader: browsers cannot decode TIFF, and microscopes write little else. It covers what
// scientific files use: classic and BigTIFF in either byte order, strips and tiles, 1 to 64-bit
// samples, and none / LZW / Deflate / PackBits compression with both predictors. Anything else
// stops with an error that says what the file holds, never with a wrong image.
//
// Only the directories are read up front. A page's pixels are read from the Blob when the page is
// asked for, so opening a stack of many gigabytes costs a few kilobytes.

const MAX_PIXELS = 2 ** 28;     // per page; a larger size is a damaged header or beyond the app
const MAX_BLOCK = 2 ** 31;      // decoded bytes of one strip or tile
const WINDOW = 1 << 14;         // directories are read through a window of this many bytes
const GROUP = 1 << 26;          // neighbouring strips are read together, up to this many bytes
const GAP = 1 << 16;            // ... with at most this many unused bytes between two of them
const GROUP_BLOCKS = 256;       // ... and at most this many at once (Deflate opens a stream for each)

const TAG = {
  subfile: 254, oldSubfile: 255, width: 256, height: 257, bits: 258, compression: 259,
  photometric: 262, fillOrder: 266, description: 270, stripOffsets: 273, samples: 277,
  rowsPerStrip: 278, stripBytes: 279, planar: 284, predictor: 317, colorMap: 320, tileWidth: 322,
  tileHeight: 323, tileOffsets: 324, tileBytes: 325, extraSamples: 338, format: 339,
};
const WANTED = new Set(Object.values(TAG));

// bytes per value of each field type (the whole-number ones are BYTE 1, SHORT 3, LONG 4,
// UNDEFINED 7, IFD 13, LONG8 16, IFD8 18)
const TYPE_BYTES = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8, 8, 8];

const COMPRESSION = {
  2: "CCITT", 3: "CCITT fax", 4: "CCITT fax", 6: "old-style JPEG", 7: "JPEG", 9: "JBIG", 10: "JBIG",
  32771: "CCITT", 33003: "JPEG 2000", 33005: "JPEG 2000", 34661: "JBIG", 34712: "JPEG 2000",
  34887: "LERC", 34925: "LZMA", 34933: "PNG", 34934: "JPEG XR", 50000: "Zstandard", 50001: "WebP",
  50002: "JPEG XL", 52546: "JPEG XL",
};
const PHOTOMETRIC = {
  4: "a transparency mask", 5: "CMYK color", 6: "YCbCr color", 8: "CIELab color", 9: "CIELab color",
  10: "CIELab color", 32803: "a raw camera mosaic", 32844: "LogLuv color", 32845: "LogLuv color",
};
const RESAVE = "re-save it as uncompressed, LZW or Deflate TIFF";

/** True when the bytes start like a TIFF or BigTIFF file, in either byte order. */
export function isTiff(bytes) {
  const [a, b, c, d] = bytes;
  return (a === 0x49 && b === 0x49 && (c === 42 || c === 43) && d === 0)
    || (a === 0x4d && b === 0x4d && c === 0 && (d === 42 || d === 43));
}

// ── the file and its directories ──

/**
 * Reads from a Blob or Uint8Array: read(off, n, what) for pixel data, peek for the many small
 * neighbouring reads of the directories. Past the end of the file both throw, naming `what`.
 */
function source(blob) {
  const bytes = blob instanceof Uint8Array ? blob : null;
  const size = bytes ? bytes.length : blob.size;
  const read = async (off, n, what) => {
    if (off + n > size) {
      throw new Error(`the TIFF file is cut short or damaged: ${what} should end at byte ${off + n}, the file has ${size}`);
    }
    return bytes ? bytes.subarray(off, off + n) : new Uint8Array(await blob.slice(off, off + n).arrayBuffer());
  };
  let win = new Uint8Array(0), at = 0;
  const peek = async (off, n, what) => {
    if (off < at || off + n > at + win.length) {
      win = await read(off, Math.max(n, Math.min(WINDOW, size - off)), what);
      at = off;
    }
    return new DataView(win.buffer, win.byteOffset + off - at, n);
  };
  return { size, read, peek };
}

/** A 64-bit file offset or count as a Number. */
function u64(view, p, le) {
  const v = Number(view.getBigUint64(p, le));
  if (v > Number.MAX_SAFE_INTEGER) throw new Error(`the BigTIFF file is damaged: it holds an offset or count above 2^53 (${v})`);
  return v;
}

/** The byte order, the kind (classic or Big) and the first directory's offset. */
async function readHeader(src) {
  const magic = await src.peek(0, Math.min(4, src.size), "the header");
  if (!isTiff(new Uint8Array(magic.buffer, magic.byteOffset, magic.byteLength))) throw new Error("this is not a TIFF file");
  const le = magic.getUint8(0) === 0x49, big = magic.getUint16(2, le) === 43;
  const v = await src.peek(0, big ? 16 : 8, "the header");
  if (big && v.getUint16(4, le) !== 8) throw new Error("the BigTIFF header is damaged (its offsets are not 8 bytes)");
  return { le, big, first: big ? u64(v, 8, le) : v.getUint32(4, le) };
}

/** One directory: its wanted tags ({ number: values }, text as a string) and the next one's offset. */
async function readDirectory(src, { le, big }, off, name) {
  const head = big ? 8 : 2, entry = big ? 20 : 12, word = big ? 8 : 4;
  const cv = await src.peek(off, head, name);
  const count = big ? u64(cv, 0, le) : cv.getUint16(0, le);
  if (!count || count > 65535) throw new Error(`the TIFF file is damaged: ${name} claims ${count} entries`);
  const v = await src.peek(off + head, count * entry + word, name);
  const tags = {};
  for (let i = 0; i < count; i++) {
    const p = i * entry, tag = v.getUint16(p, le);
    if (!WANTED.has(tag)) continue;
    const type = v.getUint16(p + 2, le), size = TYPE_BYTES[type] || 0;
    let n = big ? u64(v, p + 4, le) : v.getUint32(p + 4, le);
    if (tag === TAG.description) n = Math.min(n, 4096);  // ImageJ's keys come first; OME-XML can be megabytes
    if (!n) continue;
    const at = p + entry - word, what = `tag ${tag} of ${name}`;
    const d = size * n <= word
      ? new DataView(v.buffer, v.byteOffset + at, size * n)
      : await src.peek(big ? u64(v, at, le) : v.getUint32(at, le), size * n, what);
    tags[tag] = tag === TAG.description ? textOf(d) : wholeNumbers(d, type, n, le, what);
  }
  const p = count * entry;
  return { tags, next: big ? u64(v, p, le) : v.getUint32(p, le) };
}

function textOf(d) {
  let s = "";
  for (let i = 0; i < d.byteLength && d.getUint8(i); i++) s += String.fromCharCode(d.getUint8(i));
  return s;
}

function wholeNumbers(d, type, n, le, what) {
  const out = new Array(n);
  if (type === 3) for (let i = 0; i < n; i++) out[i] = d.getUint16(2 * i, le);
  else if (type === 4 || type === 13) for (let i = 0; i < n; i++) out[i] = d.getUint32(4 * i, le);
  else if (type === 16 || type === 18) for (let i = 0; i < n; i++) out[i] = u64(d, 8 * i, le);
  else if (type === 1 || type === 7) for (let i = 0; i < n; i++) out[i] = d.getUint8(i);
  else throw new Error(`the TIFF file is damaged: ${what} has field type ${type}, not a whole number`);
  return out;
}

/**
 * A page's layout from its tags, checked. Strips are handled as tiles as wide as the page, whose
 * last row of blocks is short instead of padded.
 */
function pageLayout(tags, name) {
  const one = (tag, missing) => (tags[tag] ? tags[tag][0] : missing);
  const fail = (why) => { throw new Error(`the TIFF file is damaged: ${name} ${why}`); };
  const w = one(TAG.width), h = one(TAG.height), samples = one(TAG.samples, 1);
  if (w === undefined || h === undefined) fail("does not say its width and height");
  if (!w || !h) fail(`is ${w} × ${h} pixels`);
  if (!samples) fail("has 0 samples per pixel");
  if (w * h > MAX_PIXELS) throw new Error(`${name} of the TIFF file is ${w} × ${h} pixels, too large to open (or the file is damaged)`);
  const tiled = !!(tags[TAG.tileWidth] || tags[TAG.tileHeight]);
  const bw = tiled ? one(TAG.tileWidth, 0) : w;
  const bh = tiled ? one(TAG.tileHeight, 0) : Math.min(h, one(TAG.rowsPerStrip, h));
  if (!bw || !bh || bw * bh > MAX_PIXELS) fail(`has ${tiled ? "tiles" : "strips"} of ${bw} × ${bh} pixels`);
  const offsets = tags[TAG.tileOffsets] || tags[TAG.stripOffsets];
  const byteCounts = tags[TAG.tileBytes] || tags[TAG.stripBytes] || [];
  if (!offsets) fail("does not say where its pixels are (no StripOffsets or TileOffsets)");
  const separate = samples > 1 && one(TAG.planar, 1) === 2;
  const across = Math.ceil(w / bw), down = Math.ceil(h / bh);
  const need = across * down * (separate ? samples : 1);
  if (offsets.length < need) fail(`lists ${offsets.length} ${tiled ? "tiles" : "strips"} but needs ${need}`);
  const bitsOf = tags[TAG.bits] || [1], compression = one(TAG.compression, 1);
  return {
    w, h, samples, tiled, bw, bh, across, down, separate, offsets, byteCounts,
    bits: bitsOf[0],
    mixedBits: bitsOf.some((b) => b !== bitsOf[0]),
    format: one(TAG.format, 1) === 4 ? 1 : one(TAG.format, 1),  // 4 = "undefined", in practice unsigned
    // writers that leave the photometric tag out mean the obvious one
    photometric: one(TAG.photometric, samples >= 3 ? 2 : 1),
    compression,
    // uncompressed data is never differenced, whatever a tag left over from a conversion says
    predictor: compression === 1 ? 1 : one(TAG.predictor, 1),
    reversed: one(TAG.fillOrder, 1) === 2,
    alphas: (tags[TAG.extraSamples] || []).filter((v) => v === 1 || v === 2).length,
    colorMap: tags[TAG.colorMap],
    shift: 0,             // bytes to add to the offsets (the later pages of an ImageJ hyperstack)
  };
}

/** Bytes of one row of a strip or tile (rows start on a byte). */
const rowBytes = (pg) => Math.ceil((pg.bw * (pg.separate ? 1 : pg.samples) * pg.bits) / 8);

/**
 * ImageJ writes a stack over 4 GB as one directory, "images=N" in the description, and the N
 * pages' pixels back to back. The pages of such a file, or [pg] when it is not one. (A single page
 * that merely kept its stack's description is too short for N pages.)
 */
function imagejPages(pg, description, size) {
  const m = /^ImageJ=/.test(description) && /^images=(\d+)/m.exec(description);
  const n = m ? Number(m[1]) : 1;
  if (n < 2 || pg.compression !== 1 || pg.tiled) return [pg];
  const planes = pg.separate ? pg.samples : 1, last = pg.down * planes - 1;
  const bytes = rowBytes(pg) * pg.h * planes;
  const end = pg.offsets[last] + rowBytes(pg) * (pg.h - (pg.down - 1) * pg.bh);
  if (end !== pg.offsets[0] + bytes || pg.offsets[0] + n * bytes > size) return [pg];
  return Array.from({ length: n }, (_, k) => ({ ...pg, shift: k * bytes }));
}

// ── decompression: each fills `out` and returns how many bytes it could ──

/**
 * LZW as TIFF has it: codes most significant bit first, one code early in growing. Every table
 * entry is the previous string plus the byte after it, and those bytes already lie in a row in the
 * output, so the table only keeps where each string starts and how long it is.
 */
function unlzw(src, out) {
  if (src[0] === 0 && src[1] & 1) throw new Error("it uses the old (pre-1992) LZW variant; re-save the file");
  const start = new Uint32Array(4096), length = new Uint16Array(4096);
  let buf = 0, have = 0, ip = 0, op = 0, width = 9, next = 258, prev = 0, prevLen = 0;
  while (op < out.length) {
    while (have < width && ip < src.length) { buf = (buf << 8) | src[ip++]; have += 8; }
    if (have < width) break;
    have -= width;
    const code = (buf >>> have) & ((1 << width) - 1);
    if (code === 256) { width = 9; next = 258; prevLen = 0; continue; }
    if (code === 257) break;
    if (prevLen && next < 4096) {
      start[next] = prev;
      length[next++] = prevLen + 1;
      if (next === (1 << width) - 1 && width < 12) width++;
    }
    prev = op;
    if (code < 256) { out[op++] = code; prevLen = 1; continue; }
    if (code >= next) throw new Error("its LZW data is damaged");
    prevLen = length[code];
    // forward, a byte at a time: the newest string overlaps its own copy by one byte
    for (let from = start[code], end = Math.min(op + prevLen, out.length); op < end;) out[op++] = out[from++];
  }
  return op;
}

function unpackbits(src, out) {
  let ip = 0, op = 0;
  while (op < out.length && ip < src.length) {
    const c = src[ip++];
    if (c < 128) for (let n = c + 1; n && ip < src.length && op < out.length; n--) out[op++] = src[ip++];
    else if (c > 128 && ip < src.length) { const end = Math.min(op + 257 - c, out.length); out.fill(src[ip++], op, end); op = end; }
  }
  return op;
}

async function inflate(src, out) {
  const ds = new DecompressionStream("deflate"), writer = ds.writable.getWriter(), reader = ds.readable.getReader();
  // a damaged stream rejects these too; the reader below reports it
  writer.write(src).catch(() => {});
  writer.close().catch(() => {});
  let op = 0;
  try {
    while (op < out.length) {
      const { done, value } = await reader.read();
      if (done) break;
      out.set(op + value.length > out.length ? value.subarray(0, out.length - op) : value, op);
      op = Math.min(out.length, op + value.length);
    }
  } catch { /* damaged or cut short: the caller sees too few bytes */ }
  reader.cancel().catch(() => {});
  return op;
}

// ── from a decoded block to samples ──

/** Reverses the bytes of every n-byte value in place. */
function swapBytes(b, n) {
  for (let i = 0; i < b.length; i += n) {
    for (let p = i, q = i + n - 1; p < q; p++, q--) { const t = b[p]; b[p] = b[q]; b[q] = t; }
  }
}

/** The bytes as the array type that holds n-byte unsigned integers (b starts its own buffer). */
function unsigned(b, n) {
  const T = { 1: Uint8Array, 2: Uint16Array, 4: Uint32Array, 8: BigUint64Array }[n];
  return new T(b.buffer, 0, b.length / n);
}

/** Predictor 2: each sample was stored as its difference from the one a pixel to the left. */
function undoDifferences(v, spp, perRow) {
  for (let r = 0; r < v.length; r += perRow) {
    for (let i = r + spp, end = r + perRow; i < end; i++) v[i] += v[i - spp];  // wraps, as it should
  }
}

/**
 * Predictor 3 (floating point): each row holds the most significant bytes of all its samples, then
 * the next bytes and so on, all differenced as bytes. Leaves little-endian samples.
 */
function undoFloatPredictor(b, spp, perRow, n) {
  const len = perRow * n, row = new Uint8Array(len);
  for (let r = 0; r < b.length; r += len) {
    for (let i = r + spp, end = r + len; i < end; i++) b[i] += b[i - spp];
    row.set(b.subarray(r, r + len));
    for (let k = 0; k < n; k++) {
      for (let i = 0, from = k * perRow, to = r + n - 1 - k; i < perRow; i++, to += n) b[to] = row[from++];
    }
  }
}

/** Samples of a depth that is not whole bytes (1 to 15 bits) as 8- or 16-bit ones, as bytes. */
function unpackDepth(b, stride, perRow, rows, bits) {
  const out = new (bits < 8 ? Uint8Array : Uint16Array)(perRow * rows), mask = (1 << bits) - 1;
  for (let y = 0, op = 0; y < rows; y++) {
    let ip = y * stride, buf = 0, have = 0;
    for (let x = 0; x < perRow; x++) {
      while (have < bits) { buf = (buf << 8) | b[ip++]; have += 8; }
      have -= bits;
      out[op++] = (buf >>> have) & mask;
    }
  }
  return new Uint8Array(out.buffer);
}

const INVERTED = Uint8Array.from({ length: 256 }, (_, v) => 255 - v);
/** Every byte with its bits in the opposite order. */
const REVERSED = Uint8Array.from({ length: 256 }, (_, v) => {
  let r = 0;
  for (let k = 0; k < 8; k++) if (v & (1 << k)) r |= 128 >> k;
  return r;
});

function lookUp(b, table) {
  const out = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) out[i] = table[b[i]];
  return out;
}

/** The value of a 16-bit float. */
function halfValue(h) {
  const e = (h >> 10) & 31, f = h & 1023, s = h & 0x8000 ? -1 : 1;
  return s * (e === 31 ? (f ? NaN : Infinity) : e ? 2 ** (e - 15) * (1 + f / 1024) : f * 2 ** -24);
}

let halfTable = null;  // every 16-bit float's value, made when a page first needs it

/** The page's bytes (native, little-endian) as numbers. */
function asNumbers(b, format, n) {
  if (format === 3 && n === 2) {
    const table = (halfTable ??= Float32Array.from({ length: 65536 }, (_, h) => halfValue(h)));
    const half = new Uint16Array(b.buffer), out = new Float32Array(half.length);
    for (let i = 0; i < out.length; i++) out[i] = table[half[i]];
    return out;
  }
  const T = {
    1: { 1: Uint8Array, 2: Uint16Array, 4: Uint32Array },
    2: { 1: Int8Array, 2: Int16Array, 4: Int32Array },
    3: { 4: Float32Array, 8: Float64Array },
  }[format][n];
  return new T(b.buffer);
}

/** Throws unless the page is of a kind this reader decodes; says what it is instead. */
function checkSupported(pg, name) {
  const { bits, format, photometric: ph, samples } = pg;
  const fail = (what) => { throw new Error(`${name} of the TIFF file ${what}`); };
  if (![1, 5, 8, 32946, 32773].includes(pg.compression)) {
    fail(`uses ${COMPRESSION[pg.compression] || "an unknown"} compression (${pg.compression}), which cannot be read here; ${RESAVE}`);
  }
  if (ph > 3) fail(`is stored as ${PHOTOMETRIC[ph] || `photometric type ${ph}`}, which cannot be read here; re-save it as grayscale or RGB`);
  const depths = { 1: bits >= 1 && bits <= 16 || bits === 32, 2: [8, 16, 32].includes(bits), 3: [16, 32, 64].includes(bits) };
  const kind = { 1: "integer", 2: "signed integer", 3: "floating-point" }[format] || "complex or unknown";
  if (!depths[format]) fail(`has ${bits}-bit ${kind} samples, which cannot be read here; re-save it as 8- or 16-bit, or as 32-bit float`);
  if (pg.mixedBits) fail("has channels of different bit depths, which cannot be read here; re-save it as 8- or 16-bit");
  if (ph === 2 && samples < 3) fail(`is marked as RGB but has ${samples} sample${samples > 1 ? "s" : ""} per pixel`);
  if (ph === 3 && (format !== 1 || bits > 16 || !pg.colorMap || pg.colorMap.length < 3 * 2 ** bits)) fail("is a palette image without a usable palette");
  const wholeBytes = bits % 8 === 0;
  if (![1, 2, 3].includes(pg.predictor) || (pg.predictor === 2 && !wholeBytes) || (pg.predictor === 3 && format !== 3)) {
    fail(`uses predictor ${pg.predictor} with ${bits}-bit ${kind} samples, which cannot be read here; ${RESAVE}`);
  }
}

/**
 * The strips or tiles that hold the page's first `channels` channels, each with its place in the
 * page, its bytes in the file and its decoded size. Checked against the file's size, so a cut-off
 * file fails before anything large is allocated.
 */
function blocksOf(pg, channels, size, name) {
  const perPlane = pg.across * pg.down, blocks = [];
  const word = pg.tiled ? "tile" : "strip";
  for (let p = 0; p < (pg.separate ? channels : 1); p++) {
    for (let i = 0; i < perPlane; i++) {
      const k = p * perPlane + i, y = Math.floor(i / pg.across) * pg.bh;
      const rows = pg.tiled ? pg.bh : Math.min(pg.bh, pg.h - y), full = rowBytes(pg) * rows;
      const what = `${word} ${k + 1} of ${name}`;
      let len = pg.byteCounts[k] || 0;
      if (!pg.offsets[k] && !len) continue;  // a sparse file leaves blank tiles out; they stay 0
      if (full > MAX_BLOCK) throw new Error(`${what} is too large to open (${full} bytes)`);
      if (pg.compression === 1) {
        // the size follows from the page's; some writers leave the byte count out or round it up
        if (len && len < full) throw new Error(`the TIFF file is damaged: ${what} has ${len} bytes instead of ${full}`);
        len = full;
      } else if (!len) throw new Error(`the TIFF file is damaged: it does not say how long ${what} is`);
      const off = pg.offsets[k] + pg.shift;
      if (off + len > size) {
        throw new Error(`the TIFF file is cut short or damaged: ${what} should end at byte ${off + len}, the file has ${size}`);
      }
      blocks.push({ off, len, full, rows, x: (i % pg.across) * pg.bw, y, plane: p, what });
    }
  }
  if (!blocks.length) throw new Error(`${name} of the TIFF file holds no pixels (all its ${word}s are empty)`);
  return blocks;
}

/** One block's stored bytes → its samples, little-endian unless the page still has to be swapped. */
async function decodeBlock(pg, raw, b, le) {
  let d = pg.reversed ? lookUp(raw, REVERSED) : raw;
  if (pg.compression !== 1) {
    const out = new Uint8Array(b.full);
    let n;
    try {
      n = pg.compression === 5 ? unlzw(d, out) : pg.compression === 32773 ? unpackbits(d, out) : await inflate(d, out);
    } catch (e) {
      throw new Error(`${b.what} of the TIFF file cannot be read: ${e.message}`);
    }
    if (n < b.full) throw new Error(`the TIFF file is damaged: ${b.what} unpacks to ${n} bytes instead of ${b.full}`);
    d = out;
    const spp = pg.separate ? 1 : pg.samples, size = pg.bits / 8;
    if (pg.predictor === 2) {
      if (!le) swapBytes(d, size);
      undoDifferences(unsigned(d, size), spp, pg.bw * spp);
    } else if (pg.predictor === 3) undoFloatPredictor(d, spp, pg.bw * spp, size);
  }
  return d;
}

/** Copies a decoded block's first `channels` channels (or its one plane) into the page. */
function placeBlock(pg, d, b, channels, n, page) {
  const spp = pg.separate ? 1 : pg.samples, take = pg.separate ? 1 : channels;
  const cols = Math.min(pg.bw, pg.w - b.x), rows = Math.min(b.rows, pg.h - b.y);
  const from = spp * n, to = channels * n, bytes = take * n;
  for (let y = 0; y < rows; y++) {
    let s = y * pg.bw * from, t = ((b.y + y) * pg.w + b.x) * to + b.plane * n;
    if (from === bytes && to === bytes) { page.set(d.subarray(s, s + cols * from), t); continue; }
    for (let x = 0; x < cols; x++, s += from, t += to) for (let k = 0; k < bytes; k++) page[t + k] = d[s + k];
  }
}

/** The page's samples, `channels` per pixel, as a typed array of numbers. */
async function readSamples(src, le, pg, channels, name) {
  const blocks = blocksOf(pg, channels, src.size, name);
  const wholeBytes = pg.bits % 8 === 0, n = Math.ceil(pg.bits / 8);
  const page = new Uint8Array(pg.w * pg.h * channels * n);
  const one = async (raw, b) => {
    let d = await decodeBlock(pg, raw, b, le);
    if (!wholeBytes) d = unpackDepth(d, rowBytes(pg), pg.bw * (pg.separate ? 1 : pg.samples), b.rows, pg.bits);
    placeBlock(pg, d, b, channels, n, page);
  };
  for (let i = 0; i < blocks.length;) {
    // a Blob read has a fixed cost and a page can have thousands of strips: read neighbours at once
    const start = blocks[i].off;
    let end = start + blocks[i].len, full = blocks[i].full, j = i + 1;
    for (; j < blocks.length && j - i < GROUP_BLOCKS; j++) {
      const b = blocks[j];
      if (b.off < end || b.off - end > GAP || b.off + b.len - start > GROUP || full + b.full > GROUP) break;
      end = b.off + b.len;
      full += b.full;
    }
    const bytes = await src.read(start, end - start, name);
    await Promise.all(blocks.slice(i, j).map((b) => one(bytes.subarray(b.off - start, b.off - start + b.len), b)));
    i = j;
  }
  // the predictors already left native values; sub-byte depths are packed the same in both orders
  if (!le && wholeBytes && n > 1 && pg.predictor === 1) swapBytes(page, n);
  return asNumbers(page, pg.format, n);
}

// ── from samples to the 8-bit image ──

const short = (v) => (Number.isInteger(v) && Math.abs(v) < 1e15 ? String(v) : String(Number(v.toPrecision(4))));

/**
 * Samples → bytes, the smallest finite value to 0 and the largest to 255 (the other way round when
 * invert); NaN, infinities and a constant page → 0. One range for all channels keeps the colors.
 */
function stretch(v, invert) {
  const out = new Uint8Array(v.length);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    if (x < lo && x !== -Infinity) lo = x;
    if (x > hi && x !== Infinity) hi = x;
  }
  if (lo > hi) return { out, range: "no finite values, shown as black" };
  if (lo === hi) return { out, range: `every value is ${short(lo)}, shown as black` };
  const s = hi - lo > 1e300 ? 2 ** -12 : 1;  // 64-bit floats whose range would overflow
  const base = lo * s, span = hi * s - base;
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    if (x - x !== 0) continue;  // NaN or infinite
    const g = ((255 * (x * s - base)) / span + 0.5) | 0;
    out[i] = invert ? 255 - g : g;
  }
  return { out, range: `shown from ${short(lo)} to ${short(hi)}${invert ? ", inverted (white is zero)" : ""}` };
}

function grayToRgba(v) {
  const px = new Uint8ClampedArray(v.length * 4);
  for (let i = 0, p = 0; i < v.length; i++, p += 4) { px[p] = px[p + 1] = px[p + 2] = v[i]; px[p + 3] = 255; }
  return px;
}

function rgbToRgba(v) {
  const px = new Uint8ClampedArray((v.length / 3) * 4);
  for (let i = 0, p = 0; i < v.length; i += 3, p += 4) { px[p] = v[i]; px[p + 1] = v[i + 1]; px[p + 2] = v[i + 2]; px[p + 3] = 255; }
  return px;
}

/** The color map holds all reds, then greens, then blues, 16-bit (some writers store 8-bit ones). */
function paletteToRgba(v, map, bits) {
  const n = 2 ** bits, shift = map.some((c) => c > 255) ? 8 : 0;
  const lut = Uint8Array.from(map, (c) => c >> shift);
  const px = new Uint8ClampedArray(v.length * 4);
  for (let i = 0, p = 0; i < v.length; i++, p += 4) {
    const c = v[i];
    px[p] = lut[c]; px[p + 1] = lut[n + c]; px[p + 2] = lut[2 * n + c]; px[p + 3] = 255;
  }
  return px;
}

async function decodePage(src, le, pg, name) {
  checkSupported(pg, name);
  const { w, h, bits, format, samples } = pg, rgb = pg.photometric === 2;
  const v = await readSamples(src, le, pg, rgb ? 3 : 1, name);
  const notes = [];
  let rgba;
  if (pg.photometric === 3) {
    rgba = paletteToRgba(v, pg.colorMap, bits);
    notes.push("color palette");
  } else {
    let bytes = v;
    const invert = pg.photometric === 0;
    if (bits === 8 && format === 1) {
      if (invert) { bytes = lookUp(v, INVERTED); notes.push("inverted (white is zero)"); }
    } else {
      const s = stretch(v, invert);
      bytes = s.out;
      notes.push(`${bits}-bit${{ 1: "", 2: " signed", 3: " float" }[format]}`, s.range);
    }
    rgba = rgb ? rgbToRgba(bytes) : grayToRgba(bytes);
  }
  if (!rgb && samples - pg.alphas > 1) notes.push(`first of ${samples - pg.alphas} channels`);
  return { rgba, w, h, note: notes.join(", ") };
}

/**
 * Opens a TIFF (a Blob, File or Uint8Array): { pages, decode }. pages[k] = { w, h, bits, samples,
 * format, photometric, compression }, with the TIFF tags' own numbers (format 1 unsigned, 2 signed,
 * 3 float). Reduced copies and transparency masks of other pages are left out.
 *
 * decode(k) reads page k: { rgba, w, h, note }, opaque RGBA and a few words on how the values were
 * mapped to 8 bits ("" when they were 8-bit to begin with). 8-bit values stay as they are; all
 * others are stretched from the page's smallest to its largest value.
 */
export async function openTiff(blob) {
  const src = source(blob), header = await readHeader(src);
  const dirs = [], seen = new Set();
  for (let off = header.first; off;) {
    if (seen.has(off)) throw new Error("the TIFF file is damaged: its page list runs in a circle");
    seen.add(off);
    const d = await readDirectory(src, header, off, `directory ${dirs.length + 1}`);
    dirs.push(d.tags);
    off = d.next;
  }
  if (!dirs.length) throw new Error("the TIFF file holds no pages");
  const extra = (t) => (t[TAG.subfile] ? t[TAG.subfile][0] & 5 : 0) || (t[TAG.oldSubfile] ? t[TAG.oldSubfile][0] === 2 : false);
  const full = dirs.filter((t) => !extra(t));
  const kept = full.length ? full : dirs;
  let layouts = kept.map((t, k) => pageLayout(t, `page ${k + 1}`));
  if (dirs.length === 1) layouts = imagejPages(layouts[0], dirs[0][TAG.description] || "", src.size);
  return {
    pages: layouts.map(({ w, h, bits, samples, format, photometric, compression }) => ({ w, h, bits, samples, format, photometric, compression })),
    decode: async (k) => {
      if (!layouts[k]) throw new Error(`the TIFF file has no page ${k + 1} (it has ${layouts.length})`);
      return decodePage(src, header.le, layouts[k], `page ${k + 1}`);
    },
  };
}
