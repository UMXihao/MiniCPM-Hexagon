// Optional local integration test. Node 20+, Playwright with Chromium.
// Run: node tests/browser.js /path/to/host/bin/transport-test
// Set CHROMIUM for a custom binary, or SCREENSHOTS for a PNG output directory.
// No model, phone or real recording device is used.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const crypto = require("node:crypto");
const { spawn } = require("node:child_process");
const { setTimeout: sleep } = require("node:timers/promises");

async function main() {
  assert(process.argv[2], "Supply a path to the transport-test binary");
  const binary = fs.realpathSync(process.argv[2]);
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "omni-browser-"));
  const key = crypto.randomBytes(24).toString("hex");
  const url = "http://127.0.0.1:8765";
  const headers = { "X-Session": key };
  const errors = [], sizes = [];
  const state = async () => {
    const reply = await fetch(url + "/state", { headers, signal: AbortSignal.timeout(2000) });
    assert.equal(reply.status, 200);
    return reply.json();
  };
  let server, browser;
  try {
    fs.symlinkSync(path.resolve(__dirname, "../web"), path.join(tmp, "web"), "dir");
    fs.writeFileSync(path.join(tmp, "session.key"), key, { mode: 0o600 });
    server = spawn(binary, ["--serve"], { cwd: tmp, stdio: "inherit" });
    server.on("error", err => errors.push(err.message));
    for (let retry = 0; ; retry++) {
      if (errors.length || server.exitCode !== null) throw Error("transport-test did not start");
      try { if ((await state()).ready) break; }
      catch (err) { if (retry > 40) throw err; }
      if (retry > 40) throw Error("transport-test readiness timeout");
      await sleep(100);
    }
    assert.equal((await state()).backend, "TEST · PCM");
    assert.equal((await fetch(url + "/state")).status, 401);
    browser = await chromium.launch({
      executablePath: process.env.CHROMIUM || undefined,
      args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--disable-gpu"]
    });
    const page = await browser.newPage({
      viewport: { width: 390, height: 790 }, isMobile: true, hasTouch: true
    });
    page.setDefaultTimeout(8500);
    page.on("pageerror", err => errors.push(err.message));
    const shots = process.env.SCREENSHOTS;
    const shot = async name => {
      if (!shots) return;
      fs.mkdirSync(shots, { recursive: true });
      await page.screenshot({ path: path.join(shots, name + ".png"), fullPage: true });
    };
    // The test backend decides LISTEN/SPEAK solely from the first PCM byte.
    // Script that byte after capture so the test is independent of which phase
    // Chromium happens to choose for its fake mic tone. Keep all other bytes.
    let speak = true;
    await page.route(url + "/frame", async route => {
      const pcm = route.request().postDataBuffer();
      sizes.push(pcm?.length);
      if (!pcm?.length) return route.abort();
      pcm[0] = speak ? 1 : 0;
      await route.continue({ postData: pcm });
    });
    await page.goto(url + "/#" + key);
    await page.waitForSelector("#toggle:enabled");
    assert.equal(page.url(), url + "/");
    await page.reload();
    await page.waitForSelector("#toggle:enabled");
    await shot("ready");
    await page.click("#toggle");
    await page.waitForFunction(() => session?.nodes.size > 0 && state.text === "test");
    assert.equal(await page.evaluate(() => session.record.sampleRate), 16000);
    assert.equal(await page.evaluate(() => [...session.nodes][0].buffer.sampleRate), 24000);
    await shot("speaking");
    speak = false;
    await page.click("#cut");
    await page.waitForFunction(() => epoch === 1 && session?.live && !session.nodes.size);
    await page.waitForFunction(() => state.frame >= 2 && !state.speak);
    await shot("listening");
    speak = true;
    await page.waitForFunction(() => session?.nodes.size > 0 && state.audio >= 2);
    await page.click("#toggle");
    await page.waitForFunction(() => epoch === 2 && !session);
    await shot("paused");
    await sleep(350);
    const before = await state();
    await sleep(1200);
    assert.equal((await state()).frame, before.frame);
    speak = false;
    await page.click("#toggle");
    await page.waitForFunction(n => state.frame > n && session?.live, before.frame);
    await page.click("#toggle");
    await page.waitForFunction(() => epoch === 3 && !session);
    const result = await state();
    assert.equal(result.error, "");
    assert.equal(result.dropped, 0);
    assert.equal(result.output_drops, 0);
    assert(sizes.length >= 4 && sizes.every(n => n === 32000));
    assert.deepEqual(errors, []);
    console.log("PASS: Chromium + native transport, frames", sizes, "audio", result.audio,
                "interrupt epochs", result.epoch);
  } finally {
    await browser?.close().catch(() => {});
    if (server?.pid && server.exitCode === null) {
      server.kill("SIGTERM");
      for (let i = 0; i < 30 && server.exitCode === null && !server.signalCode; i++) await sleep(100);
      if (server.exitCode === null && !server.signalCode) server.kill("SIGKILL");
    }
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}
main().catch(err => { console.error(err); process.exitCode = 1; });
