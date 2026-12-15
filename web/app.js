"use strict";

const $ = id => document.getElementById(id);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const token = location.hash.slice(1) || sessionStorage.getItem("session");
if (location.hash) {
  sessionStorage.setItem("session", token);
  history.replaceState(null, "", location.pathname + location.search);
}

let state = {}, session = null, epoch = 0, clientDrops = 0;
let cutting = false, started = false, offline = false, pausedMs = 0;
let notice = "", noticeUntil = 0, rms = 0;
const missing = "请用启动脚本给出的完整链接重新打开本页。";

function show(message, duration = 4500) {
  notice = message;
  noticeUntil = performance.now() + duration;
  render();
}

function render() {
  const active = !!session?.live;
  const speaking = active && (state.speak || session.nodes.size);
  const ready = state.ready && !state.error && !offline;
  document.body.classList.toggle("ready", !!ready);
  document.body.classList.toggle("active", active);
  $("backend").textContent = offline ? "未连接" : state.backend || "连接中";
  $("phase").textContent = !token || offline ? "未连接" : state.error ? "服务异常" :
    !ready ? "正在加载模型" : active ? (speaking ? "正在回答" : "正在倾听") :
    session ? "正在开启麦克风" : started ? "已暂停" : "准备就绪";
  $("toggle").disabled = !active && (!ready || !!session || cutting);
  $("action").textContent = active ? "暂停对话" : started ? "继续对话" : "开始对话";
  $("cut").disabled = !active || cutting;
  $("mic").textContent = active ? "麦克风已开启" : "麦克风已关闭";
  const elapsed = pausedMs + (active ? performance.now() - session.since : 0);
  $("clock").textContent = [Math.floor(elapsed / 60000), Math.floor(elapsed / 1000) % 60]
    .map(n => String(n).padStart(2, "0")).join(":");
  for (const id of ["frame", "pending"]) $(id).textContent = state[id] ?? "—";
  $("ms").textContent = state.ms > 0 ? Math.round(state.ms) + " ms" : "—";
  const dropped = (state.dropped || 0) + clientDrops;
  $("dropped").textContent = ready || dropped ? dropped : "—";
  $("dropped").classList.toggle("warn", dropped > 0);
  const text = $("text");
  if (text.textContent !== (state.text || "")) {
    const follow = text.scrollHeight - text.scrollTop - text.clientHeight < 32;
    text.textContent = state.text || "";
    if (follow) text.scrollTop = text.scrollHeight;
  }
  const warning = state.error || (performance.now() < noticeUntil && notice);
  $("notice").classList.toggle("warn", !!warning);
  $("notice").textContent = warning || (active ?
    "随时开口插话，或点「打断」立即停止播放。" : "建议佩戴耳机，减少扬声器回声。");
}

function api(path, options = {}) {
  return fetch(path, {
    cache: "no-store", mode: "same-origin", redirect: "error",
    headers: { "X-Session": token }, signal: AbortSignal.timeout(5000), ...options
  });
}

function flush(s) {
  s.generation++;
  s.pull?.abort();
  s.next = 0;
  for (const node of s.nodes) { node.stop(); node.disconnect(); }
  s.nodes.clear();
}

async function interrupt(s, leaving = false) {
  flush(s);
  if (cutting) return;
  cutting = true;
  render();
  try {
    const response = await api("/interrupt", { method: "POST", keepalive: true });
    if (!response.ok) throw Error();
    const result = await response.json();
    if (!Number.isSafeInteger(result.epoch)) throw Error();
    epoch = Math.max(epoch, result.epoch);
  } catch {
    if (!leaving) {
      if (session === s) stop(false);
      show("播放已停止，服务端未确认打断。请检查本机服务。", 8000);
    }
  } finally {
    cutting = false;
    render();
  }
}

function stop(sendCut = true, leaving = false) {
  const s = session;
  if (!s) return;
  session = null;
  if (s.live) pausedMs += performance.now() - s.since;
  rms = 0;
  s.abort.abort();
  s.stream?.getTracks().forEach(track => track.stop());
  s.mic?.port.close();
  s.source?.disconnect();
  s.mic?.disconnect();
  if (sendCut && s.live) void interrupt(s, leaving);
  else flush(s);
  s.record?.close().catch(() => {});
  s.player?.close().catch(() => {});
  render();
}

async function upload(s, frame) {
  // Only one request in flight and one waiting frame. Never retry an accepted
  // frame whose reply was lost, as that would duplicate model input.
  if (s.sending) {
    if (s.pending) {
      clientDrops++;
      show("上传积压，已跳过较早的一秒音频。");
    }
    s.pending = frame;
    return;
  }
  s.sending = true;
  try {
    while (session === s && frame) {
      const response = await api("/frame", {
        method: "POST", body: frame,
        signal: AbortSignal.any([s.abort.signal, AbortSignal.timeout(4000)])
      });
      if (response.status === 429) show("推理队列已满，已跳过这一秒音频。");
      else if (response.status !== 202) throw Error();
      frame = s.pending;
      s.pending = null;
    }
  } catch {
    if (session === s) {
      clientDrops++;
      stop();
      show("麦克风已关闭，本机服务未能接收音频。");
    }
  } finally {
    s.sending = false;
  }
}

function enqueue(s, raw) {
  if (!raw.byteLength || raw.byteLength % 2) throw Error("Invalid PCM");
  const pcm = new DataView(raw);
  const ctx = s.player;
  const buffer = ctx.createBuffer(1, pcm.byteLength / 2, 24000);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < channel.length; i++) channel[i] = pcm.getInt16(i * 2, true) / 32768;
  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  node.onended = () => { s.nodes.delete(node); node.disconnect(); };
  s.nodes.add(node);
  const when = s.next > ctx.currentTime ? s.next : ctx.currentTime + 0.055;
  node.start(when);
  s.next = when + buffer.duration;
}

async function listen(s) {
  while (session === s) {
    if (cutting || s.next - s.player.currentTime > 2.5) {
      await sleep(60);
      continue;
    }
    const generation = s.generation;
    s.pull = new AbortController();
    try {
      const response = await api("/audio", {
        signal: AbortSignal.any([s.pull.signal, AbortSignal.timeout(4500)])
      });
      if (response.status === 204) {
        await sleep(20);
        continue;
      }
      const header = response.headers.get("X-Epoch");
      if (response.status !== 200 || !header || !Number.isSafeInteger(+header)) throw Error();
      const raw = await response.arrayBuffer();
      if (session !== s || generation !== s.generation || cutting || +header < epoch) continue;
      if (+header > epoch) { flush(s); epoch = +header; }
      enqueue(s, raw);
    } catch {
      if (session === s && generation === s.generation) {
        stop();
        show("接收回复音频失败，对话已暂停。");
      }
    }
  }
}

async function start() {
  if (session || !state.ready || cutting) return;
  if (!window.isSecureContext || !navigator.mediaDevices || !window.AudioWorkletNode ||
      !AbortSignal.any) {
    show("请使用新版 Chrome，通过本机 127.0.0.1 打开完整链接。", 10000);
    return;
  }
  notice = "";
  const s = session = {
    abort: new AbortController(), nodes: new Set(), generation: 0, next: 0
  };
  render();
  try {
    // Separate contexts keep playback at full bandwidth. Chromium resamples
    // capture to 16 kHz and the 24 kHz response to the default device rate.
    s.player = new AudioContext({ latencyHint: "interactive" });
    s.record = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
    await Promise.all([s.player.resume(), s.record.resume(), s.record.audioWorklet.addModule("/mic.js")]);
    if (session !== s) return;
    if (s.record.sampleRate !== 16000) throw Error("16 kHz capture unavailable");
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false
    });
    if (session !== s) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    s.stream = stream;
    const failed = () => {
      if (session === s) { stop(); show("音频设备已中断，请重新开启对话。"); }
    };
    stream.getAudioTracks()[0].onended = failed;
    s.source = s.record.createMediaStreamSource(stream);
    s.mic = new AudioWorkletNode(s.record, "mic-frames", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1]
    });
    s.mic.onprocessorerror = failed;
    s.mic.port.onmessage = ({data}) => {
      if (session !== s) return;
      if (typeof data === "number") rms = data;
      else if (data === null) { clientDrops++; show("页面繁忙，跳过一秒录音。"); }
      else {
        s.mic.port.postMessage(1);
        void upload(s, data);
      }
    };
    s.source.connect(s.mic).connect(s.record.destination);
    s.since = performance.now();
    s.live = started = true;
    render();
    void listen(s);
  } catch (err) {
    if (session !== s) return;
    stop(false);
    show(err.name === "NotAllowedError" ? "请允许 Chrome 和本页访问麦克风，然后重试。" :
      "音频设备启动失败，请检查麦克风和 Chrome 版本。", 10000);
  }
}

async function poll() {
  if (!token) { offline = true; state.error = missing; render(); return; }
  while (true) {
    try {
      const response = await api("/state");
      if (response.status === 401 || response.status === 403) {
        offline = true;
        state = { error: missing };
        stop(false);
        render();
        return;
      }
      if (!response.ok) throw Error();
      const next = await response.json();
      if (next.epoch > epoch) {
        epoch = next.epoch;
        if (session) flush(session);
      }
      state = next;
      offline = false;
      if (session && (!state.ready || state.error)) stop();
    } catch {
      offline = true;
      state = { error: "无法连接本机服务，正在重试。" };
      stop(false);
    }
    render();
    await sleep(offline ? 1800 : session ? 400 : 900);
  }
}

$("toggle").onclick = () => { if (session) stop(); else void start(); };
$("cut").onclick = () => { if (session?.live) void interrupt(session); };
window.addEventListener("pagehide", () => stop(true, true));
void poll();

// The ribbon responds to mic RMS. Limit canvas updates on mobile so the UI
// leaves time for inference. Respect reduced motion without hiding mic status.
const canvas = $("wave");
const paint = canvas.getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let width, height, gradient, level = 0, lastPaint = 0;
function sizeWave() {
  const ratio = Math.min(devicePixelRatio, 2);
  width = canvas.clientWidth;
  height = canvas.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  paint.setTransform(ratio, 0, 0, ratio, 0, 0);
  gradient = paint.createLinearGradient(0, 0, width, 0);
  for (const [u, color] of [[0,"#8ad4fc"], [.26,"#307ee8"], [.56,"#3737ec"], [.8,"#914ceb"], [1,"#cca5fd"]])
    gradient.addColorStop(u, color);
  drawWave(0);
}
function drawWave(t) {
  level += (Math.min(1, Math.sqrt(rms * 8)) - level) * .3;
  const amplitude = height * (.225 + level * .11);
  paint.clearRect(0, 0, width, height);
  paint.strokeStyle = gradient;
  for (let line = 0; line < 26; line++) {
    const f = line / 25;
    paint.globalAlpha = .28 + .32 * Math.abs(f - .5);
    paint.beginPath();
    for (let x = 0; x <= width; x += 2) {
      const u = x / width;
      const envelope = Math.sin(u * Math.PI) ** 1.5;
      const offset = Math.sin(u * 15 - f * 3 + t) + .4 * Math.sin(u * 25 + f * 2 - t * .8);
      const y = height * .5 + amplitude * envelope * offset;
      if (x) paint.lineTo(x, y);
      else paint.moveTo(x, y);
    }
    paint.stroke();
  }
}
function animate(time) {
  if (!reduced.matches && time - lastPaint >= (session?.live ? 48 : 130)) {
    lastPaint = time;
    drawWave(time * .0007);
  }
  requestAnimationFrame(animate);
}
new ResizeObserver(sizeWave).observe(canvas);
sizeWave();
requestAnimationFrame(animate);
