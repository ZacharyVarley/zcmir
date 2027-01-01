// Headless Chrome (WebGPU) on the app, driven over the DevTools protocol with no npm packages
// (Node 22+: the built-in WebSocket). Used by test_web.mjs.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function chromePath() {
  if (process.env.CHROME) return process.env.CHROME;
  const c = {
    darwin: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"],
    win32: ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"],
    linux: ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser"],
  }[process.platform] || [];
  const found = c.find((p) => existsSync(p));
  if (!found) throw new Error("no Chrome found; set CHROME");
  return found;
}

// A device with WebGPU's default limits and no optional features, as a phone may offer.
const DEFAULT_LIMITS = `{
  const open = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = function () { return open.call(this, {}); };
}`;

/**
 * Open the app: dir a built site (default: the repo's app), phone: a phone's screen with touch,
 * defaultLimits: see above. { send, evaluate, close }: send a DevTools command; run the body of an
 * async function in the page and return its value.
 */
export async function openApp({ dir = null, phone = false, defaultLimits = false } = {}) {
  const port = 4300 + Math.floor(Math.random() * 3000);
  const server = spawn(process.execPath, [join(ROOT, "scripts", "serve.mjs"), "--port", String(port), ...(dir ? ["--dir", dir] : [])], { stdio: "ignore" });
  const profile = mkdtempSync(join(tmpdir(), "zcmir-chrome-"));
  const chrome = spawn(chromePath(), [
    "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
    "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--enable-features=Vulkan", "--window-size=1400,900", "about:blank",
  ], { stdio: ["ignore", "ignore", "pipe"] });
  const close = () => {
    try { chrome.kill(); } catch { /* gone */ }
    try { server.kill(); } catch { /* gone */ }
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* locked */ }
  };
  process.on("exit", close);

  const wsUrl = await new Promise((res, rej) => {
    let err = "";
    const t = setTimeout(() => rej(new Error("Chrome did not start: " + err.slice(-500))), 30000);
    chrome.stderr.on("data", (d) => {
      err += d;
      const m = /DevTools listening on (ws:\/\/\S+)/.exec(err);
      if (m) { clearTimeout(t); res(m[1]); }
    });
  });
  const ws = new WebSocket(wsUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let seq = 0;
  const pending = new Map();
  let onLoad = null;
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.method === "Page.loadEventFired") onLoad?.();
    if (!m.id || !pending.has(m.id)) return;
    const { res, rej } = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) rej(new Error(m.error.message)); else res(m.result);
  };
  const raw = (method, params, sessionId) => new Promise((res, rej) => {
    const id = ++seq;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
  });
  const { targetId } = await raw("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await raw("Target.attachToTarget", { targetId, flatten: true });
  const send = (method, params = {}) => raw(method, params, sessionId);
  const evaluate = async (expr, timeout = 300000) => {
    const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true, timeout });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  await send("Runtime.enable");
  await send("Page.enable");
  if (phone) {
    await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
  }
  if (defaultLimits) await send("Page.addScriptToEvaluateOnNewDocument", { source: DEFAULT_LIMITS });
  // (on a busy machine the address answers well before the page is there to ask anything)
  const loaded = new Promise((res, rej) => { onLoad = res; setTimeout(() => rej(new Error("the page did not load")), 60000).unref(); });
  await send("Page.navigate", { url: `http://127.0.0.1:${port}/${dir ? "" : "web/app/"}` });
  await loaded;
  return { send, evaluate, close: () => { ws.close(); close(); } };
}
