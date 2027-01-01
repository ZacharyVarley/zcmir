// The overlay's two images as canvases: how they are kept and drawn in each overlay mode.
//
// A layer covers a window of the pose's canvas with one sample per k × k canvas pixels:
// { mov, fix (canvases w × h), x0, y0 (the window's first canvas pixel), k, w, h }. The engine
// averages the blocks (zc.overlayView), so a layer holds about as many samples as the screen shows.

/** Gray RGBA bytes as a canvas (`cv` reused when it has the size). */
export function toCanvas(rgba, w, h, cv = null) {
  if (!cv || cv.width !== w || cv.height !== h) {
    cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
  }
  cv.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  return cv;
}

/** The moving image's cells of a checkerboard of `tile` canvas pixels, transparent between them
 *  (made when first drawn, and again when the tile changes). */
function checkered(L, tile) {
  if (L.chk && L.chkTile === tile) return L.chk;
  const cv = L.chk || document.createElement("canvas");
  cv.width = L.w;  // (also clears it)
  cv.height = L.h;
  const ctx = cv.getContext("2d");
  const cell = document.createElement("canvas");
  cell.width = cell.height = 2;
  const g = cell.getContext("2d");
  g.fillRect(1, 0, 1, 1);
  g.fillRect(0, 1, 1, 1);
  const pattern = ctx.createPattern(cell, "repeat");
  const t = tile / L.k;
  pattern.setTransform(new DOMMatrix([t, 0, 0, t, -L.x0 / L.k, -L.y0 / L.k]));
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(L.mov, 0, 0);
  ctx.globalCompositeOperation = "destination-in";
  ctx.fillStyle = pattern;
  ctx.fillRect(0, 0, L.w, L.h);
  L.chk = cv;
  L.chkTile = tile;
  return cv;
}

/** Moving green and fixed magenta, added: gray where they agree, a colored fringe where an edge is off. */
function falseColor(L) {
  if (L.color) return L.color;
  const tint = (img, color) => {
    const cv = document.createElement("canvas");
    cv.width = L.w;
    cv.height = L.h;
    const g = cv.getContext("2d");
    g.drawImage(img, 0, 0);
    g.globalCompositeOperation = "multiply";
    g.fillStyle = color;
    g.fillRect(0, 0, L.w, L.h);
    return [cv, g];
  };
  const [cv, g] = tint(L.fix, "#f0f");
  g.globalCompositeOperation = "lighter";
  g.drawImage(tint(L.mov, "#0f0")[0], 0, 0);
  L.color = cv;
  return cv;
}

/** Draw layer L under view { s, ox, oy } (CSS pixels per canvas pixel, and the canvas origin).
 *  mix: the moving image's share in "soft"; moving: which image "flicker" shows; split: where
 *  "swipe" divides them (CSS pixels from the left: moving left of it, fixed right). */
export function drawLayer(ctx, L, view, mode, { mix = 0.5, moving = true, tile = 16, dpr = 1, split = 0 } = {}) {
  const put = (img, alpha = 1) => {
    ctx.globalAlpha = alpha;
    ctx.drawImage(img, view.ox + L.x0 * view.s, view.oy + L.y0 * view.s, L.w * L.k * view.s, L.h * L.k * view.s);
    ctx.globalAlpha = 1;
  };
  // smooth when several samples share a screen pixel, exact squares when zoomed in
  ctx.imageSmoothingEnabled = L.k * view.s * dpr < 1;
  if (mode === "soft") { put(L.fix); put(L.mov, mix); }
  else if (mode === "flicker") put(moving ? L.mov : L.fix);
  else if (mode === "blend") { put(L.fix); put(L.mov, 0.45); }
  else if (mode === "checker") { put(L.fix); put(checkered(L, tile)); }
  else if (mode === "color") put(falseColor(L));
  else if (mode === "swipe") {
    for (const [img, x, w] of [[L.mov, 0, split], [L.fix, split, ctx.canvas.width]]) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, 0, w, ctx.canvas.height);
      ctx.clip();
      put(img);
      ctx.restore();
    }
  }
  else if (mode === "fixed") put(L.fix);
  else put(L.mov);
}
