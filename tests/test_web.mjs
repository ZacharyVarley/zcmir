#!/usr/bin/env node
// The web app end to end in headless Chrome (WebGPU; tests/chrome.mjs, no npm packages).
//
//   node tests/test_web.mjs                        the repo's app (zig build wasm first)
//   node tests/test_web.mjs --dir dist/web         a built site
//   node tests/test_web.mjs --part register,phone  some of the parts, each in a browser of its own
//   node tests/test_web.mjs --default-limits       on WebGPU's default limits, as a phone may offer
//   CHROME=/path/to/chrome node tests/test_web.mjs
//   node tests/test_web.mjs --dir dist/web --save-pipelines dist/web/zcmir/pipelines.json
//                                                  … and record the pipelines every part
//                                                  compiled: the site's first-visit warm-up
//                                                  (web/zcmir.js)
//
// register   the Landsat example (known ground truth) → Auto → the pose against the truth
// stack      two IN718 sections as a stack → Register stack → the export, whose ZIP entries'
//            checksums and TIFF page counts are verified
// interface  opening files (a 16-bit Deflate TIFF, one that is no image), undo and redo, swap, the
//            map preview, the exports, the help
// phone      a phone's screen: nothing wider than it, Auto with the steps in view, pinches
// Every part fails on an error the page logs.
import { writeFileSync } from "node:fs";
import { openApp } from "./chrome.mjs";

const args = process.argv.slice(2);
const opt = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const dir = opt("--dir"), savePipelines = opt("--save-pipelines"), defaultLimits = args.includes("--default-limits");

const failures = [];
const check = (name, ok, info = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${info ? "  " + info : ""}`);
  if (!ok) failures.push(name);
  // on GitHub, a note on the run's page too: its log needs a sign-in
  if (!ok && process.env.GITHUB_ACTIONS) console.log(`::error title=test_web::${`${name}  ${info}`.replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 1500)}`);
};

// what the parts share in the page
const HELPERS = `
  window.t = {
    el: (id) => document.getElementById(id),
    frames: async (n) => { while (n-- > 0) await new Promise((r) => requestAnimationFrame(r)); },
    until: async (f, ms = 15000) => { for (const t0 = performance.now(); performance.now() - t0 < ms;) { if (f()) return true; await new Promise((r) => setTimeout(r, 25)); } return false; },
    settle: async () => { for (let i = 0; i < 2; i++) { await new Promise((r) => setTimeout(r, 80)); await window.cmir.idle(); } },
    notes: () => [...document.querySelectorAll(".notice > span")].map((e) => e.textContent),
    drop: (id, files) => { const d = new DataTransfer(); for (const f of files) d.items.add(f); t.el(id).dispatchEvent(new DragEvent("drop", { dataTransfer: d, bubbles: true, cancelable: true })); },
    far: (A, B) => Math.max(...A.map((v, i) => Math.abs(v - B[i]))),
    // a one-strip 16-bit Deflate TIFF of an image the browser can decode
    tiff16: async (url, name) => {
      const im = await createImageBitmap(await (await fetch(url)).blob()), w = im.width, h = im.height;
      const c = new OffscreenCanvas(w, h).getContext("2d"); c.drawImage(im, 0, 0);
      const px = c.getImageData(0, 0, w, h).data, raw = new Uint16Array(w * h);
      for (let i = 0; i < raw.length; i++) raw[i] = 500 + 14 * px[4 * i];
      const z = new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"))).arrayBuffer());
      const tags = [[256, w], [257, h], [258, 16], [259, 8], [262, 1], [273, 8], [277, 1], [278, h], [279, z.length]];
      const at = 8 + z.length + (z.length & 1), b = new Uint8Array(at + 6 + 12 * tags.length), v = new DataView(b.buffer);
      b.set([0x49, 0x49, 42, 0]); v.setUint32(4, at, true); b.set(z, 8); v.setUint16(at, tags.length, true);
      tags.forEach(([k, x], i) => { const p = at + 2 + 12 * i; v.setUint16(p, k, true); v.setUint16(p + 2, 4, true); v.setUint32(p + 4, 1, true); v.setUint32(p + 8, x, true); });
      return new File([b], name);
    },
  };`;

const PARTS = {
  register: { async run(evaluate) {
  // a pair with ground truth: the Landsat example, Auto
  const pair = await evaluate(`
    const sel = document.getElementById("preset");
    sel.value = "landsat-b";
    sel.dispatchEvent(new Event("change"));
    for (let i = 0; i < 300 && !(window.cmir.state.left && window.cmir.state.right && window.cmir.state.truth); i++) await new Promise((r) => setTimeout(r, 50));
    const t0 = performance.now();
    await window.cmir.runAuto();
    const H = window.cmir.currentH(), T = window.cmir.state.truth.flat();
    const P = (M, x, y) => { const w = M[6] * x + M[7] * y + M[8]; return [(M[0] * x + M[1] * y + M[2]) / w, (M[3] * x + M[4] * y + M[5]) / w]; };
    const w = window.cmir.state.left.w, h = window.cmir.state.left.h;
    let e = 0;
    for (const [x, y] of [[1, 1], [w, 1], [w, h], [1, h]]) { const a = P(H, x, y), b = P(T, x, y); e = Math.max(e, Math.hypot(a[0] - b[0], a[1] - b[1])); }
    return { e, s: (performance.now() - t0) / 1000, inl: document.getElementById("sum-inl").textContent };`);
  check("Auto recovers the Landsat example's true pose", pair.e < 2, `${pair.e.toFixed(2)} px from the truth, ${pair.inl}, ${pair.s.toFixed(1)} s`);
  } },

  stack: { async run(evaluate) {
  // a stack: two IN718 sections, Register stack, the export
  const st = await evaluate(`
    const { crc32 } = await import("./js/stackio.js");
    const got = [];
    const click = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () { if (this.download) { got.push(this.href); return; } return click.call(this); };
    await window.cmir.openStack(["./presets/in718-65/moving.png", "./presets/in718-85/moving.png"], ["./presets/in718-65/fixed.png", "./presets/in718-85/fixed.png"]);
    const t0 = performance.now();
    await window.cmir.registerStack();
    const res = window.cmir.stackResults();
    const secs = (performance.now() - t0) / 1000;
    await window.cmir.exportStack();
    const b = new Uint8Array(await (await fetch(got[0])).arrayBuffer());
    const v = new DataView(b.buffer);
    let e = b.length - 22;
    while (v.getUint32(e, true) !== 0x06054b50) e--;
    let p = v.getUint32(e + 16, true);
    const entries = [];
    for (let k = 0, n = v.getUint16(e + 10, true); k < n; k++) {
      const len = v.getUint16(p + 28, true), name = new TextDecoder().decode(b.subarray(p + 46, p + 46 + len));
      const crc = v.getUint32(p + 16, true), size = v.getUint32(p + 24, true), lo = v.getUint32(p + 42, true);
      const data = b.subarray(lo + 30 + v.getUint16(lo + 26, true), lo + 30 + v.getUint16(lo + 26, true) + size);
      let pages = 0;
      if (name.endsWith(".tif")) { const dv = new DataView(data.buffer, data.byteOffset); for (let ifd = dv.getUint32(4, true); ifd; ifd = dv.getUint32(ifd + 2 + 12 * dv.getUint16(ifd, true), true)) pages++; }
      entries.push({ name, ok: crc32(data) === crc, pages });
      p += 46 + len;
    }
    // scale: √(area of the moving image's outline under H / its own area)
    const img = window.cmir.state.left;
    const scale = (H) => {
      const P = (x, y) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; };
      const q = [P(1, 1), P(img.w, 1), P(img.w, img.h), P(1, img.h)];
      let a = 0;
      for (let k = 0; k < 4; k++) { const [x0, y0] = q[k], [x1, y1] = q[(k + 1) % 4]; a += x0 * y1 - x1 * y0; }
      return Math.sqrt(Math.abs(a / 2) / ((img.w - 1) * (img.h - 1)));
    };
    return { n: res.n, methods: res.slices.map((s) => s && s.method), scales: res.slices.map((s) => s && scale(s.H)), secs, entries };`);
  check("Register stack: keypoints, then carried", st.n === 2 && st.methods.join() === "keypoints,carry", `${st.methods.join(", ")} in ${st.secs.toFixed(1)} s`);
  check("Register stack: the expected EBSD → BSE scale", st.scales.every((s) => Math.abs(s - 1.16) < 0.02), st.scales.map((s) => s.toFixed(4)).join(", "));
  check("the registered stack export", st.entries.length === 3 && st.entries.every((x) => x.ok) && st.entries.filter((x) => x.pages === 2).length === 2,
    st.entries.map((x) => `${x.name}${x.pages ? ` (${x.pages} pages)` : ""}${x.ok ? "" : " BAD CRC"}`).join(", "));
  } },

  interface: { async run(evaluate) {
    const bad = await evaluate(`t.drop("pane-reg", [new File(["not an image"], "notes.png", { type: "image/png" })]); await t.until(() => t.notes().length); return t.notes();`);
    check("a file that is no image says so on screen", /not an image/.test(bad.join()), bad.join(" | "));
    const two = await evaluate(`
      t.drop("pane-reg", [await t.tiff16("./presets/landsat-b/moving.jpg", "a16.tif"), new File([await (await fetch("./presets/landsat-b/fixed.jpg")).blob()], "b.jpg", { type: "image/jpeg" })]);
      await t.until(() => window.cmir.state.right && window.cmir.state.pose); await t.settle();
      return { names: [t.el("fname-left").textContent, t.el("fname-right").textContent], notes: t.notes() };`);
    check("two dropped files: a 16-bit Deflate TIFF is moving, a JPEG fixed", /^a16\.tif/.test(two.names[0]) && /^b\.jpg/.test(two.names[1]) && /16-bit/.test(two.notes.join()), two.names.join(", "));
    const undo = await evaluate(`
      await window.cmir.runAuto(); await t.settle();
      const H = window.cmir.currentH();
      t.el("btn-undo").click(); await t.settle(); const before = window.cmir.currentH(), none = t.el("btn-undo").disabled;
      t.el("btn-redo").click(); await t.settle();
      return { rot: Math.atan2(H[3], H[0]) * 180 / Math.PI, identity: t.far(before, [1, 0, 0, 0, 1, 0, 0, 0, 1]), none, redo: t.far(window.cmir.currentH(), H) };`);
    check("Auto registers them, one undo takes it back, redo returns it", Math.abs(undo.rot + 30) < 0.5 && undo.identity === 0 && undo.none && undo.redo === 0, `turned ${undo.rot.toFixed(2)}°`);
    const kp = await evaluate(`
      const st = window.cmir.state, cv = t.el("cv-left"); t.el("tab-kp").click(); await t.settle(); const i = st.inlier.findIndex((v, k) => v && st._vis.L[k]);
      const r = cv.getBoundingClientRect(), k = st.kpsL[i], w = st._viewL;
      cv.dispatchEvent(new MouseEvent("click", { clientX: r.left + w.ox + (k[0] - 1) * w.s, clientY: r.top + w.oy + (k[1] - 1) * w.s, bubbles: true }));
      const shown = await t.until(() => !t.el("kp-patch").hidden), px = t.el("cv-patch-l").getContext("2d").getImageData(30, 30, 36, 36).data;
      let lo = 255, hi = 0; for (let j = 0; j < px.length; j += 4) { lo = Math.min(lo, px[j]); hi = Math.max(hi, px[j]); }
      const sel = t.el("kp-line-color"); sel.value = "score"; sel.dispatchEvent(new Event("change", { bubbles: true })); await t.until(() => st.matchScore); const n = st.matchScore?.length; sel.value = "class"; sel.dispatchEvent(new Event("change", { bubbles: true }));
      return { shown, text: t.el("patch-sub-l").textContent + " " + t.el("patch-meta").textContent, range: hi - lo, scores: n === st.kpsL.length };`);
    check("a clicked keypoint shows its patch and its match's; strengths load when asked for", kp.shown && /moving #\d+/.test(kp.text) && /inlier|outlier/.test(kp.text) && kp.range > 10 && kp.scores, kp.text.replace("\n", " "));
    const swap = await evaluate(`
      const H = window.cmir.currentH(); t.el("btn-swap").click(); await t.settle(); const name = t.el("fname-left").textContent, turned = window.cmir.currentH();
      t.el("btn-swap").click(); await t.settle(); return { name, rot: Math.atan2(turned[3], turned[0]) * 180 / Math.PI, back: t.far(window.cmir.currentH(), H) };`);
    check("swap inverts the pose and exchanges the names", /^b\.jpg/.test(swap.name) && Math.abs(swap.rot - 30) < 0.5 && swap.back < 1e-6, swap.name);
    const map = await evaluate(`
      t.el("tab-map").click(); await t.until(() => window.cmir.state.maps.rs); await t.settle();
      const H = window.cmir.currentH(), cv = t.el("cv-map"), r = cv.getBoundingClientRect();
      const click = async () => { cv.dispatchEvent(new MouseEvent("click", { clientX: r.left + 0.6 * r.width, clientY: r.top + 0.4 * r.height, bubbles: true })); await t.until(() => !t.el("preview-bar").hidden); };
      await click(); const label = t.el("preview-label").textContent; t.el("btn-preview-cancel").click(); await t.settle(); const canceled = t.far(window.cmir.currentH(), H);
      await click(); t.el("btn-preview-apply").click(); await t.settle(); const applied = t.far(window.cmir.currentH(), H); t.el("btn-undo").click(); await t.settle();
      return { label, canceled, applied, back: t.far(window.cmir.currentH(), H), hidden: t.el("preview-bar").hidden };`);
    check("a map click previews a pose; Cancel, Apply and undo do what they say", map.canceled === 0 && map.applied > 1 && map.back === 0 && map.hidden, map.label);
    const out = await evaluate(`
      const got = [], click = HTMLAnchorElement.prototype.click;
      HTMLAnchorElement.prototype.click = function () { got.push([this.download, this.href]); };
      for (const id of ["btn-export-png", "btn-export-tif", "btn-export-json", "btn-export-warp"]) { const n = got.length; t.el(id).click(); await t.until(() => got.length > n); await t.settle(); }
      HTMLAnchorElement.prototype.click = click;
      const { readImage } = await import("./js/imageio.js");
      const blob = async (k) => (await fetch(got[k][1])).blob(), [png, tif] = [await readImage(await blob(0)), await readImage(await blob(1))];
      let apart = 0, n = 0;
      for (let i = 0; i < png.rgba.length; i += 4) if (png.rgba[i + 3]) { apart = Math.max(apart, Math.abs(png.rgba[i] - tif.rgba[i])); n++; }
      const js = JSON.parse(await (await blob(2)).text()), f = window.cmir.state.right;
      return { names: got.map((g) => g[0]), size: png.w === f.w && png.h === f.h && tif.w === f.w, apart, cover: n / (f.w * f.h), H: t.far(js.H, window.cmir.currentH()), zip: (await blob(3)).size };`);
    check("the exports: PNG and TIFF agree in the fixed frame, JSON holds the pose", out.names.length === 4 && out.size && out.apart === 0 && out.cover > 0.5 && out.H === 0 && out.zip > 1e5, out.names.join(", "));
    const reset = await evaluate(`
      const card = document.querySelector('[data-card="match"]'), f = t.el("d-inlier_px"), m = t.el("match-method"), was = [f.value, m.value];
      f.value = "4"; f.dispatchEvent(new Event("input", { bubbles: true })); m.value = "magsac"; m.dispatchEvent(new Event("change", { bubbles: true }));
      const marked = card.hasAttribute("data-changed"), others = document.querySelectorAll(".card[data-changed]").length;
      card.querySelector(".card-reset").click(); return { marked, others, back: f.value === was[0] && m.value === was[1], left: card.hasAttribute("data-changed") };`);
    check("a changed card is marked, alone, and resets to the defaults", reset.marked && reset.others === 1 && reset.back && !reset.left, JSON.stringify(reset));
    const res = await evaluate(`const say = () => [t.el("res-verdict").textContent, t.el("res-note").textContent, t.el("res-scale").textContent, t.el("res-rot").textContent];
      t.el("btn-ident").click(); await t.settle(); const before = say(); await window.cmir.runAuto(); await t.settle(); const after = say();
      t.el("btn-undo").click(); await t.settle(); const undone = say(); t.el("btn-redo").click(); await t.settle(); return { before, after, undone, redone: say() };`);
    check("the result says what the pose is, through undo and redo", res.before[0] === "not registered yet" && res.after[0] === "registered" && /keypoints agree/.test(res.after[1]) && String(res.undone) === String(res.before) && String(res.redone) === String(res.after), JSON.stringify(res));
    const ways = await evaluate(`const sel = t.el("reg-mode"), cv = t.el("cv-reg"), key = (k) => window.dispatchEvent(new KeyboardEvent("keydown", { key: k }));
      const left = () => { const g = cv.getContext("2d"), d = g.getImageData(Math.round(cv.width * .3), Math.round(cv.height * .45), 40, 40).data; return d; };
      const far = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
      const show = async (v) => { sel.value = v; sel.dispatchEvent(new Event("change")); await t.frames(3); return left(); };
      const fixed = await show("fixed"), warp = await show("warp"), color = await show("color"); window.cmir.state.swipe = .5; const swiped = await show("swipe");
      const r = cv.getBoundingClientRect(), at = (type, f, buttons) => cv.dispatchEvent(new PointerEvent(type, { pointerId: 1, button: 0, buttons, clientX: r.left + f * r.width, clientY: r.top + r.height / 2, bubbles: true }));
      cv.setPointerCapture = () => {}; at("pointerdown", .5, 1); at("pointermove", .3, 1); at("pointermove", .1, 1); at("pointerup", .1, 0); await t.frames(3); const dragged = left();
      key("v"); const next = sel.value; key("f"); await t.frames(3); const f = left(); key("o"); return { moving: far(swiped, warp), fixed: far(dragged, fixed), f: far(f, fixed), other: Math.min(far(warp, fixed), far(color, warp), far(color, fixed)), next, split: window.cmir.state.swipe };`);
    check("swipe shows moving left of its divider and fixed right, green / magenta both, keys change the view", Math.max(ways.moving, ways.fixed, ways.f) <= 2 && ways.other > 40 && ways.next === "color" && Math.abs(ways.split - 0.1) < 0.02, JSON.stringify(ways));
    const stop = await evaluate(`const pose = () => Array.from(window.cmir.currentH()), H0 = pose(), seen = []; const on = setInterval(() => seen.push(+t.el("btn-stop").style.getPropertyValue("--p")), 5); let n = 0;
      const whole = window.cmir.runSweep(); await whole; clearInterval(on); const rose = seen.some((p) => p > 0 && p < 1) && seen.every((p, i) => !i || p >= seen[i - 1]);
      const H1 = pose(), first = [...document.querySelectorAll(".notice > span")].map((e) => e.textContent).pop(), moved = Math.max(...H1.map((v, i) => Math.abs(v - H0[i])));
      const t0 = performance.now(), run = window.cmir.runSweep(); await t.until(() => +t.el("btn-stop").style.getPropertyValue("--p") > 0); t.el("btn-stop").click(); await run; await t.settle();
      return { rose, first, moved, same: String(pose()) === String(H1), said: [...document.querySelectorAll(".notice > span")].map((e) => e.textContent).pop(), idle: t.el("busy").hidden };`);
    check("brute force shows how far it is, and Stop ends it with the pose unchanged", stop.rose && stop.same && /stopped/.test(stop.said) && stop.idle, JSON.stringify(stop));
    check("? opens the help, and it closes", await evaluate(`window.dispatchEvent(new KeyboardEvent("keydown", { key: "?" })); const open = t.el("help").open && t.el("help-body").childElementCount > 4; t.el("btn-help-close").click(); return open && !t.el("help").open;`));
  } },

  phone: { phone: true, async run(evaluate, send) {
    const wide = await evaluate(`t.el("btn-empty-example").click(); await t.until(() => window.cmir.state.pose); await t.settle(); return [document.documentElement.scrollWidth, innerWidth];`);
    check("nothing is wider than the phone's screen", wide[0] <= wide[1], `${wide[0]} of ${wide[1]} px`);
    const auto = await evaluate(`await window.cmir.runAuto(); await t.settle(); const on = (id) => t.el(id).getClientRects().length > 0; return { off: +/([0-9.]+) px from/.exec(t.el("res-note").textContent)[1], steps: on("steps"), overlay: on("cv-reg"), dock: on("dock") };`);
    check("Auto, with the overlay and the steps in view", auto.off < 2 && auto.steps && auto.overlay && !auto.dock, `${auto.off} px from the truth`);
    const [x, y] = await evaluate(`const r = t.el("cv-reg").getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2];`);
    const pinch = async (a, b) => {  // a, b: the two fingers' offsets from the overlay's centre, before and after
      const at = (f) => a.map((p, k) => ({ id: k, x: x + p[0] + (b[k][0] - p[0]) * f, y: y + p[1] + (b[k][1] - p[1]) * f }));
      await send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: at(0) });
      for (let i = 1; i <= 6; i++) await send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: at(i / 6) });
      await send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      await evaluate(`await t.settle();`);
    };
    await pinch([[-40, 0], [40, 0]], [[-100, 0], [100, 0]]);
    const z = await evaluate(`return window.cmir.state.regView.z;`);
    check("a pinch zooms the overlay", Math.abs(z - 2.5) < 0.3, `×${z.toFixed(2)}`);
    const turn = `(() => { const H = window.cmir.currentH(); return Math.atan2(H[3], H[0]) * 180 / Math.PI; })()`;
    const was = await evaluate(`t.el("tweak").click(); return ${turn};`);
    await pinch([[-40, 0], [40, 0]], [[-28.3, -28.3], [28.3, 28.3]]);
    const now = await evaluate(`return ${turn};`);
    check("with edit pose on, two fingers turn the moving image", Math.abs(now - was - 45) < 3, `${(now - was).toFixed(1)}°`);
  } },
};

const parts = (opt("--part") || Object.keys(PARTS).join()).split(",");
const warm = { fp: null, codes: {}, list: [] };  // the parts' warm-up lists together
for (const name of parts) {
  let app = null;
  try {
    app = await openApp({ dir, phone: !!PARTS[name].phone, defaultLimits });
    const { evaluate, send } = app;
    const ready = await evaluate(`
      for (let i = 0; i < 600 && !window.cmir?.runAuto && !document.getElementById("app").dataset.failed; i++) await new Promise((r) => setTimeout(r, 100));
      const L = window.cmir?.zc.device.limits;
      return { adapter: document.getElementById("adapter").textContent, log: document.getElementById("log").textContent.slice(-600), buffers: L?.maxStorageBuffersPerShaderStage };`);
    check(`${name}: the app starts on WebGPU`, /WebGPU ready/.test(ready.log) && (!defaultLimits || ready.buffers === 8), `adapter: ${ready.adapter}${defaultLimits ? ", default limits" : ""}`);
    if (!/WebGPU ready/.test(ready.log)) throw new Error("no WebGPU: " + ready.log);
    await evaluate(HELPERS);
    await PARTS[name].run(evaluate, send);
    const errs = await evaluate(`return document.getElementById("log").textContent.split("\\n").filter((l) => /error|failed|invalid/i.test(l) && !/is not an image/.test(l)).slice(0, 5);`);
    check(`${name}: no errors in the log`, errs.length === 0, errs.join(" | "));
    if (savePipelines) {
      const rec = await evaluate(`return window.cmir.zc.warmList();`);
      check(`${name}: the pipelines it compiled`, rec?.list?.length > 0 && (!warm.fp || warm.fp === rec.fp), `${rec?.list?.length}`);
      warm.fp = rec.fp;
      Object.assign(warm.codes, rec.codes);
      const have = new Set(warm.list.map((p) => p.join("/")));
      warm.list.push(...rec.list.filter((p) => !have.has(p.join("/"))));
    }
  } catch (e) {
    check(`${name}: the browser run`, false, String(e.stack || e));
  } finally {
    app?.close();
  }
}
if (savePipelines && warm.list.length) {
  writeFileSync(savePipelines, JSON.stringify(warm));
  console.log(`${warm.list.length} pipelines → ${savePipelines}`);
}
console.log("web", failures.length ? `FAILED: ${failures.join(", ")}` : "OK");
process.exit(failures.length ? 1 : 0);
