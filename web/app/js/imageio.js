// Opening image files: whatever the browser decodes, and TIFF (tiffread.js), which it does not.

import { isTiff, openTiff } from "./tiffread.js";

/** Whether a dropped, pasted or picked file looks like an image (TIFFs often come without a type). */
export const isImageFile = (f) => f.type.startsWith("image/") || /\.(tiff?|btf)$/i.test(f.name || "");

/** The file as an open TIFF, or null. Kept with the file: a stack's pages share one. */
const opened = new WeakMap();
function tiffOf(blob) {
  let t = opened.get(blob);
  if (!t) {
    t = blob.slice(0, 4).arrayBuffer().then((b) => (isTiff(new Uint8Array(b)) ? openTiff(blob) : null));
    opened.set(blob, t);
  }
  return t;
}

/** RGBA pixels of a bitmap or canvas, drawn at w × h. */
function pixels(src, w, h) {
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

/**
 * The file's image (a TIFF's page `page`) as { rgba, w, h, name, pages, notes }. An image above maxPx
 * pixels is scaled down to fit the GPU, and a note says so; notes are for the user.
 */
export async function readImage(blob, { page = 0, maxPx = Infinity, name = blob.name || "image" } = {}) {
  const notes = [];
  let rgba, w, h, pages = 1;
  const tiff = await tiffOf(blob);
  if (tiff) {
    pages = tiff.pages.length;
    const p = await tiff.decode(page);
    ({ rgba, w, h } = p);
    if (p.note) notes.push(p.note);
  } else {
    let bmp;
    try { bmp = await createImageBitmap(blob); } catch {
      throw new Error(`${name} is not an image this browser can read (TIFF, PNG, JPEG, WebP, AVIF, GIF and BMP work)`);
    }
    ({ width: w, height: h } = bmp);
    const s = Math.min(1, Math.sqrt(maxPx / (w * h)));
    if (s === 1) rgba = pixels(bmp, w, h);
    else ({ rgba, w, h } = shrink(bmp, w, h, s, notes, maxPx));
    bmp.close();
  }
  if (w * h > maxPx) {
    const cv = new OffscreenCanvas(w, h);
    cv.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
    ({ rgba, w, h } = shrink(cv, w, h, Math.sqrt(maxPx / (w * h)), notes, maxPx));
  }
  return { rgba, w, h, name, pages, notes };
}

function shrink(src, w, h, s, notes, maxPx) {
  const sw = Math.max(1, Math.floor(w * s)), sh = Math.max(1, Math.floor(h * s));
  notes.push(`scaled from ${w}×${h} to ${sw}×${sh}, as this GPU takes up to ${(maxPx / 1e6).toFixed(1)} megapixels; the pose and exports are in the scaled pixels`);
  return { rgba: pixels(src, sw, sh), w: sw, h: sh };
}

/** A stack's slices from files: one per image, or one per page of a multi-page TIFF, as
 *  { name, file, page }, in the files' natural order. */
export async function slicesOf(files) {
  const out = [];
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
  for (const file of sorted) {
    const n = (await tiffOf(file))?.pages.length || 1;
    const digits = String(n).length;
    for (let page = 0; page < n; page++) {
      out.push({ name: n === 1 ? file.name : `${file.name} p${String(page + 1).padStart(digits, "0")}`, file, page });
    }
  }
  return out;
}
