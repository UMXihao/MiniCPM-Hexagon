#!/usr/bin/env python3
"""通过 ADB 使用手机上已有的 MiniCPM-o 全双工语音权重，不下载或推送模型。"""
import argparse
import contextlib
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
if __package__:
    from . import contention, duplex_diag
else:
    import contention
    import duplex_diag

ROOT = Path(__file__).resolve().parents[1]
BASE = "/data/local/tmp/minicpm45-v81-diag"
MODEL_DIR = "/data/local/tmp/models/MiniCPM-o-4_5-gguf"
MODEL_FILES = (
    "MiniCPM-o-4_5-Q4_0.gguf",
    "audio/MiniCPM-o-4_5-audio-F16.gguf",
    "tts/MiniCPM-o-4_5-projector-F16.gguf",
    "tts/MiniCPM-o-4_5-tts-F16.gguf",
    "token2wav-gguf/encoder.gguf",
    "token2wav-gguf/flow_extra.gguf",
    "token2wav-gguf/flow_matching.gguf",
    "token2wav-gguf/hifigan2.gguf",
    "token2wav-gguf/prompt_cache.gguf",
)
ADB = [os.environ.get("ADB", "adb")]
HOST = "127.0.0.1:8765"
BUILD_MARKER = b"PHONE_TTS_NPU_V3_CONTENTION"
DSP_BUILD_MARKER = b"PHONE_HTP_CONTENTION_V3"
TRACE_INCOMPLETE = 3


class TraceIncomplete(RuntimeError):
    """Replay succeeded but the diagnostic stream could not be reconciled."""


FILES = {
    "prebuilt/omni-phone": "omni-phone",
    "prebuilt/libggml-htp-v81.so": "lib/libggml-htp-v81.so",
    "assets/ref.wav": "assets/ref.wav",
    **{"web/"+p:"web/"+p for p in ("index.html","app.js","style.css","mic.js")},
}


def adb(*args, timeout=30, display=False):
    result = subprocess.run(ADB + list(map(str,args)), check=True, timeout=timeout,
                            stdout=None if display else subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    return (result.stdout or "").strip()


def shell(script, timeout=30):
    return adb("shell",script, timeout=timeout)


def check_phone():
    if not shutil.which(ADB[0]):
        raise RuntimeError("请安装 Android SDK Platform-Tools，并将 adb 加入 PATH")
    if adb("get-state") != "device":
        raise RuntimeError("手机尚未授权 USB 调试")
    abi = shell("getprop ro.product.cpu.abilist")
    api = int(shell("getprop ro.build.version.sdk"))
    model = shell("getprop ro.soc.model")
    board = shell("getprop ro.board.platform")
    print(f"设备 {model}  平台 {board}  API {api}  ABI {abi}",flush=True)
    if "arm64-v8a" not in abi or api < 31:
        raise RuntimeError("需要 Android 12 或更高版本的 arm64-v8a 设备")
    if model and re.fullmatch(r"SM[0-9]{4}.*",model,re.I) and not model.upper().startswith("SM8850"):
        raise RuntimeError("预编译包仅面向 SM8850 / Hexagon V81，检测到 " + model)
    if not model.upper().startswith("SM8850"):
        print("未从系统属性确认 SM8850，将由驱动探测 DSP 架构。")
    print(shell("grep -E '^Mem(Total|Available):' /proc/meminfo; df -h /data | tail -n 1"))


def running():
    got = shell(f"cd {BASE} 2>/dev/null || exit 0; "
                'p=$(cat service.pid 2>/dev/null) || exit 0; '
                'case "$p" in ""|*[!0-9]*) exit 0;; esac; '
                'if kill -0 "$p" 2>/dev/null && [ "$(readlink /proc/$p/exe)" = "$PWD/omni-phone" ]; then echo "$p"; fi')
    return got if got.isdigit() else None


def stop():
    pid = running()
    if pid:
        shell(f'if [ "$(readlink /proc/{pid}/exe)" = "{BASE}/omni-phone" ]; then kill -TERM {pid}; fi')
        for _ in range(40):
            if not running(): break
            time.sleep(.5)
        else:
            raise RuntimeError("服务还在退出，请稍后重试 stop")
    print("服务已停止")


def ensure_idle():
    if running():
        raise RuntimeError("已有会话，使用 open 继续。需要新会话请先执行 stop。")


def check_dist():
    for path in FILES:
        if not (ROOT/path).is_file():
            raise RuntimeError(f"缺少 {path}；请先执行 bash scripts/build.sh local 重新编译")
    if BUILD_MARKER not in (ROOT/"prebuilt/omni-phone").read_bytes():
        raise RuntimeError("检测到旧版 omni-phone，缺少 V3 争用采集；请先重新编译，再执行 install")
    if DSP_BUILD_MARKER not in (ROOT/"prebuilt/libggml-htp-v81.so").read_bytes():
        raise RuntimeError("检测到旧版 DSP 库，缺少 V3 争用采集；请重新编译 host 和 DSP，再执行 install")
    if not (ROOT/"prebuilt/SHA256SUMS").is_file():
        raise RuntimeError("缺少 prebuilt/SHA256SUMS，请使用 bash scripts/build.sh local 重新编译")
    entries = (ROOT/"prebuilt/SHA256SUMS").read_text().splitlines()
    hashes = {}
    for line in entries:
        sha, name = line.split()
        if name not in ("omni-phone","libggml-htp-v81.so") or sha != hashlib.sha256((ROOT/"prebuilt"/name).read_bytes()).hexdigest():
            raise RuntimeError("预编译文件校验失败，请重新解压或编译")
        hashes[FILES["prebuilt/"+name]] = sha
    if len(hashes)!=2: raise RuntimeError("预编译文件清单不完整")
    return hashes


def check_deployed():
    """Require the installed host/DSP pair to match the verified local build."""
    expected = check_dist()
    try:
        report = shell(f"cd {BASE} && sha256sum omni-phone lib/libggml-htp-v81.so")
        actual = {name:sha for sha,name in (line.split() for line in report.splitlines())}
    except (ValueError,subprocess.SubprocessError) as exc:
        raise RuntimeError("无法验证手机上的 host/DSP 文件；请先执行 install，保留已有日志可用 logs --full") from exc
    if actual != expected:
        raise RuntimeError("手机上的 host/DSP SHA256 与本地 V3 编译产物不一致；请先执行 install，保留已有日志可用 logs --full")


def execution_config(one, tts_backend="npu", tts_gpu_layers=99):
    """Keep each concurrently executing llama model on its own HTP session."""
    if tts_backend not in ("cpu", "npu"):
        raise RuntimeError("TTS 后端必须是 cpu 或 npu")
    if tts_backend == "npu" and not (0 < tts_gpu_layers <= 2147483647):
        raise RuntimeError("NPU TTS 的 --tts-gpu-layers 必须是正整数")
    llm_sessions = 1 if one else 2
    return (llm_sessions, llm_sessions + (tts_backend == "npu"),
            f"HTP{llm_sessions}" if tts_backend == "npu" else "cpu",
            tts_gpu_layers if tts_backend == "npu" else 0)


def measurement_config(mode, counters):
    if mode not in contention.MODES:
        raise RuntimeError("未知争用模式")
    if counters and mode == "off":
        raise RuntimeError("--ddr-counter 需要启用 --contention")
    if (len(counters) > 2 or len(set(counters)) != len(counters) or
            any(not re.fullmatch(r"/sys/[-a-zA-Z0-9_./:@]+", p) or ".." in p for p in counters)):
        raise RuntimeError("--ddr-counter 只接受一至两个不同的 /sys/ 累计字节计数器路径")
    return f"export OMNI_CONTENTION={mode} OMNI_DDR_COUNTERS={shlex.quote(','.join(counters))}"


def environment(one, tts_backend="npu", tts_gpu_layers=99, mode="off", counters=()):
    llm_sessions, npu_sessions, tts_device, layers = execution_config(one, tts_backend, tts_gpu_layers)
    return f"""export LD_LIBRARY_PATH="$PWD/lib"
export ADSP_LIBRARY_PATH="$PWD/lib"
export OMNI_LLM_NDEV={llm_sessions}
export GGML_HEXAGON_NDEV={npu_sessions}
export OMNI_TTS_DEVICE={tts_device} OMNI_TTS_GPU_LAYERS={layers}
{measurement_config(mode, counters)}
export GGML_HEXAGON_PROFILE=1 GGML_HEXAGON_OPSTAGE=3 GGML_HEXAGON_HOSTBUF=1
export GGML_HEXAGON_VERBOSE=0 OMNI_VOC_DEVICE=cpu"""


def check_models(model_dir):
    """Check the device files in one ADB call without copying or modifying them."""
    if not model_dir.startswith("/") or any(c in model_dir for c in "\r\n\0"):
        raise RuntimeError("模型目录必须是手机上的绝对路径")
    report = shell(f"""root={shlex.quote(model_dir)}
if [ ! -d "$root" ] || [ ! -x "$root" ]; then
    echo "目录不存在或无法访问 $root"
    exit 0
fi
for name in {shlex.join(MODEL_FILES)}; do
    file="$root/$name"
    if [ ! -f "$file" ] || [ ! -r "$file" ] || [ ! -s "$file" ]; then
        echo "文件缺失、不可读或为空 $file"
    elif [ "$(head -c 4 "$file" 2>/dev/null)" != GGUF ]; then
        echo "文件头不是 GGUF $file"
    fi
done""")
    if report:
        raise RuntimeError("手机模型检查未通过\n" + report)
    print(f"手机端 {len(MODEL_FILES)} 个语音模型文件可读，GGUF 文件头正常，目录 {model_dir}", flush=True)


def prepare_runtime(model_dir):
    """The prebuilt executable opens relative paths. Leave any old BASE/models alone."""
    ensure_idle()
    check_models(model_dir)
    shell(f"""set -e
umask 077
mkdir -p {BASE}
cd {BASE}
if [ -L runtime ]; then echo "运行目录不能为链接 $PWD/runtime" >&2; exit 1; fi
mkdir -p runtime
cd runtime
link_path() {{
    if [ -L "$1" ]; then
        if [ "$(readlink "$1")" = "$2" ]; then return 0; fi
        # Only replace a managed symlink, never a real file or directory.
        ln -sfn "$2" "$1"
    elif [ -e "$1" ]; then
        echo "路径已被占用，已保留原文件 $PWD/$1" >&2
        exit 1
    else
        ln -s "$2" "$1"
    fi
}}
link_path models {shlex.quote(model_dir)}
link_path assets ../assets
link_path web ../web
link_path session.key ../session.key
""")


def deploy(probe_only=False):
    ensure_idle()
    check_dist()
    shell(f"umask 077; mkdir -p {BASE} && cd {BASE} && chmod 700 . && mkdir -p lib assets web")
    for src,dest in FILES.items():
        if not probe_only or src.startswith("prebuilt/"):
            adb("push", ROOT/src, f"{BASE}/{dest}", timeout=120)
    shell(f"cd {BASE} && chmod 700 omni-phone lib/libggml-htp-v81.so")
    check_deployed()


def probe(one, deployed=False, tts_backend="npu", tts_gpu_layers=99):
    """Check LLM Q4_0 and, if requested, TTS F16 without any model files."""
    llm_sessions, npu_sessions, tts_device, _ = execution_config(one, tts_backend, tts_gpu_layers)
    if not deployed:
        deploy(probe_only=True)
    check_deployed()
    script=f"""cd {BASE} || exit 1
{environment(one, tts_backend, tts_gpu_layers)}
./omni-phone --probe"""
    try:
        report=adb("shell",script,timeout=90)
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
        if e.stdout: print(e.stdout)
        raise RuntimeError("Hexagon 运算自检未通过，请检查 FastRPC、V81 和 OEM 驱动。若 TTS 专用会话不可用，可用 --tts-backend cpu 运行 CPU 对照。") from e
    print(report)
    for i in range(llm_sessions):
        if f"PROBE_OK HTP{i} Q4_0 " not in report:
            raise RuntimeError(f"没有收到 HTP{i} 的自检结果")
    if tts_backend == "npu" and f"PROBE_OK {tts_device} F16 " not in report:
        raise RuntimeError(f"没有收到 TTS 专用 {tts_device} 的 F16 自检结果，请检查新程序和会话配置")
    for i in range(npu_sessions):
        if f"PROBE_OK HTP{i} F16_DDR_STRIDED " not in report:
            raise RuntimeError(f"没有收到 HTP{i} 的 F16_DDR_STRIDED 自检结果，请检查 V3 host/DSP 编译产物")
    for i in range(npu_sessions):
        if f"PROBE_OK HTP{i} VTCM_V3 " not in report:
            raise RuntimeError(f"没有收到 HTP{i} 的 VTCM_V3 采集结果，请检查 host/DSP 配套版本")


@contextlib.contextmanager
def bridge(key):
    port = int(adb("forward","tcp:0","tcp:8765"))
    def http(path, data=None, timeout=6):
        conn = HTTPConnection("127.0.0.1",port,timeout=timeout)
        try:
            conn.request("POST" if data is not None else "GET",path,body=data,
                         headers={"Host":HOST,"X-Session":key,"Content-Type":"application/octet-stream"})
            res=conn.getresponse()
            body=res.read()
            if res.status not in (200,202,204,429):
                raise RuntimeError(f"{path} HTTP {res.status}")
            return res.status, body
        finally:
            conn.close()
    try:
        yield http
    finally:
        adb("forward","--remove",f"tcp:{port}")


def state(http):
    s = json.loads(http("/state")[1])
    if s["error"]: raise RuntimeError(s["error"])
    return s


def read_key():
    if not running(): raise RuntimeError("服务没有运行，先执行 run")
    s = shell(f"cat {BASE}/session.key")
    if not re.fullmatch("[a-f0-9]{48}",s): raise RuntimeError("会话密钥错误")
    return s


def launch(key):
    url = f"http://{HOST}/#{key}"
    command = "am start -a android.intent.action.VIEW -d " + shlex.quote(url)
    try:
        result = shell(command + " -p com.android.chrome")
        if "Error" in result:
            shell(command)
    except subprocess.CalledProcessError:
        shell(command)
    print("已请求在手机上打开本机页面。若未打开，用手机 Chrome 访问以下本次会话专用链接，请勿分享。")
    print(url)


def require_tts_state(s):
    required = {"npu_sessions", "tts_backend", "tts_gpu_layers", "tts_htp_ops", "tts_htp_us", "tts_npu_verified"}
    if not required.issubset(s) or s.get("build") != BUILD_MARKER.decode("ascii"):
        raise RuntimeError("手机返回旧版或不匹配的服务 build，无法验证 V3 TTS NPU；请 stop，重新编译并 install 后再运行")


def start(one, tts_backend="npu", tts_gpu_layers=99, mode="off", counters=()):
    llm_sessions, npu_sessions, tts_device, layers = execution_config(one, tts_backend, tts_gpu_layers)
    env = environment(one, tts_backend, tts_gpu_layers, mode, counters)
    ensure_idle()
    # Both builds bind device loopback port 8765. Leave the original service alone.
    old = shell("""cd /data/local/tmp/minicpm45-v81 2>/dev/null || exit 0
p=$(cat service.pid 2>/dev/null) || exit 0
case "$p" in ""|*[!0-9]*) exit 0;; esac
if [ "$(readlink /proc/$p/exe)" = "$PWD/omni-phone" ]; then echo busy; fi""")
    if old == "busy":
        raise RuntimeError("原版仍在运行，请先在原版工程目录执行 python3 scripts/phone.py stop")
    check_deployed()
    key = secrets.token_hex(24)
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/"session.key"
        f.write_bytes(key.encode("ascii"))
        adb("push",f,BASE+"/session.key")
    shell(f"""cd {BASE} || exit 1
test -x ./omni-phone && test -r ./lib/libggml-htp-v81.so || exit 1
umask 077
chmod 600 session.key
{env}
cd runtime || exit 1
nohup ../omni-phone --serve </dev/null >../service.log 2>&1 &
echo $! >../service.pid
""")
    print("正在加载语音模型并检查 DSP 返回的矩阵计算计数，首次加载可能需要几分钟。",flush=True)
    time.sleep(1)
    with bridge(key) as http:
        deadline = time.monotonic()+360
        while time.monotonic()<deadline:
            try:
                s=state(http)
                if s["ready"]:
                    require_tts_state(s)
                    if s["sessions"] != llm_sessions or not all(s[f"htp{i}"]>0 for i in range(s["sessions"])):
                        raise RuntimeError("未验证请求的 HTP 会话")
                    if (s["npu_sessions"] != npu_sessions or s["tts_backend"] != tts_device or
                            s["tts_gpu_layers"] != layers):
                        raise RuntimeError(f"TTS 配置与请求不一致：请求 {tts_device} / {layers} 层，"
                                           f"手机返回 {s['tts_backend']} / {s['tts_gpu_layers']} 层；请重新编译并 install")
                    if s.get("contention_mode") != mode or s.get("ddr_counters",0) != len(counters):
                        raise RuntimeError("争用模式或 DDR 计数器数量与请求不一致，请检查部署")
                    print(f"已就绪 {s['backend']}，启动预填充计数 {s['htp0']} / {s['htp1']}，争用模式 {mode}",flush=True)
                    if tts_backend == "npu":
                        print(f"TTS Transformer 配置 {tts_device} / {layers} 层，DSP 计数 {s['tts_htp_ops']}；"
                              "首次 SPEAK 后由 smoke 验证计数增量。Token2Wav 仍在 CPU。", flush=True)
                    else:
                        print("TTS Transformer 和 Token2Wav 使用 CPU 对照配置。", flush=True)
                    return key
            except (OSError, HTTPException):
                pass
            if not running(): raise RuntimeError("手机进程已退出")
            time.sleep(1.5)
    raise RuntimeError("等待服务就绪超时，请检查日志")


def smoke(http, out):
    before=state(http)
    require_tts_state(before)
    if before["frame"] or before["pending"] or not before["ready"]:
        raise RuntimeError("回放测试需要全新的会话")
    chunks, faults, events = [], [], []
    end=threading.Event()
    def pull():
        try:
            while not end.is_set():
                status,b = http("/audio")
                if status==200:
                    if not b or len(b)%2: raise RuntimeError("PCM 格式错误")
                    chunks.append(b)
                    events.append(round(time.monotonic()-t0,3))
                elif status!=204: raise RuntimeError("读取音频失败")
        except Exception as e:
            faults.append(str(e))
    t0=time.monotonic()
    worker=threading.Thread(target=pull,daemon=True)
    worker.start()
    rejected=0
    try:
        with wave.open(str(ROOT/"assets/duplex-test.wav"),"rb") as src:
            if src.getparams()[:4]!=(1,2,16000,576000): raise RuntimeError("测试 WAV 格式错误")
            for n in range(36):
                time.sleep(max(0,t0+n-time.monotonic()))
                code,_=http("/frame",src.readframes(16000))
                if code==429: rejected+=1
                elif code!=202: raise RuntimeError("手机未接受输入")
                if faults: raise RuntimeError(faults[0])
        deadline=time.monotonic()+90
        quiet_counts=None
        while True:
            s=state(http)
            if (not s["pending"] and not s.get("measured_in_flight") and chunks
                    and time.monotonic()-t0-events[-1]>5):
                # Native counters advance just before the SPAN and DSP lines
                # are printed. Require two idle snapshots for measured runs.
                counts=s.get("measured_calls")
                if counts is None or counts == quiet_counts:
                    break
                quiet_counts=counts
            else:
                quiet_counts=None
            if time.monotonic()>deadline: break
            time.sleep(.4)
    finally:
        end.set()
        worker.join(8)
    if faults: raise RuntimeError(faults[0])
    s=state(http)
    require_tts_state(s)
    delta=[s[f"htp{i}"]-before[f"htp{i}"] for i in range(s["sessions"])]
    tts_delta = s["tts_htp_ops"] - before["tts_htp_ops"]
    tts_device = before["tts_backend"]
    tts_config_stable = all(s[k] == before[k] for k in ("tts_backend", "tts_gpu_layers", "npu_sessions"))
    tts_valid = tts_config_stable and (tts_device == "cpu" or tts_delta > 0)
    valid=(len(delta) in (1,2) and all(d>0 for d in delta) and s["speaks"]>0 and
           s["frame"]+rejected==36 and not s["pending"] and bool(chunks) and any(any(b) for b in chunks) and tts_valid)
    report=dict(s, incoming_seconds=36, htp_delta=delta, received_chunks=len(chunks),
                tts_backend=tts_device, tts_htp_delta=tts_delta,
                tts_npu_execution_pass=(tts_valid if tts_device != "cpu" else None),
                audio_at_seconds=events, rejected=rejected, functional_pass=valid,
                frame_budget_pass=bool(valid and s["p95_ms"]<1000 and not rejected and not s["output_drops"]))
    out.mkdir(parents=True,exist_ok=True)
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    if chunks:
        with wave.open(str(out/"answer.wav"),"wb") as wav:
            wav.setparams((1,2,24000,0,"NONE","not compressed"))
            wav.writeframes(b"".join(chunks))
    print(f"HTP 增量 {delta}，SPEAK 帧 {s['speaks']}，输出 {len(chunks)} 块，丢帧 {rejected}，帧 P95 {s['p95_ms']:.0f} ms")
    print(f"TTS Transformer 后端 {tts_device}，DSP 矩阵运算增量 {tts_delta}")
    print("测试结果目录",out)
    if not tts_valid:
        raise RuntimeError("未通过 TTS NPU 执行验证：配置发生变化或没有实际 DSP 计数增量，请检查 report.json 和日志")
    if not valid: raise RuntimeError("未通过语音回放测试，请检查 report.json 和日志")
    if not report["frame_budget_pass"]: print("未满足每秒一帧的处理预算，请检查积压和音频连续性。")
    return report


def capture(out, serial, mode, report):
    """Capture structured diagnostics before a new launch replaces service.log."""
    out.mkdir(parents=True, exist_ok=True)
    audit = None
    for attempt in range(2):
        log = duplex_diag.device_log(True,serial)
        data = duplex_diag.analyze(log)
        d = data.get("contention")
        if not report or not d or not d.get("config"):
            break
        audit = contention.audit(d,report)
        data["trace_audit"] = audit
        if audit["complete"] or attempt:
            break
        # Re-read the same log once. Never concatenate snapshots or add
        # synthetic spans for a missing DSP partner.
        time.sleep(.5)
    (out/"events.log").write_text(contention.event_log(log), encoding="utf-8")
    (out/"diag.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not report:
        return
    if not d or not d["config"] or d["config"]["mode"] != mode or report.get("contention_mode") != mode:
        raise RuntimeError("未收到匹配的争用记录，请检查 diag.json")
    contention.show_audit(audit)
    if not audit["complete"]:
        raise TraceIncomplete(f"争用样本不完整，回放成功，诊断保存在 {out}/diag.json")
    contention.show(d)


def logs(full=False):
    command = "cat service.log" if full else "tail -n 70 service.log"
    print(shell(f"cd {BASE} && {command}"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["doctor","probe","install","quickstart","run","open","stop","logs","smoke","status"])
    p.add_argument("--serial",help="adb devices 中的序列号")
    p.add_argument("--full",action="store_true",help="配合 logs 输出完整现存 service.log，服务崩溃后仍可使用")
    p.add_argument("--device-model-dir", "--dir", default=MODEL_DIR, metavar="PATH",
                   help=f"手机上的 GGUF 根目录，默认为 {MODEL_DIR}")
    p.add_argument("--single",action="store_true",help="LLM 仅用 HTP0，卸载 14 层；NPU TTS 另用 HTP1")
    p.add_argument("--tts-backend",choices=("cpu", "npu"),default="npu",
                   help="TTS Transformer 后端，默认 npu；Token2Wav 仍在 CPU")
    p.add_argument("--tts-gpu-layers",type=int,default=99,metavar="N",
                   help="TTS Transformer 卸载层数，默认 99；仅用于 npu，必须大于 0")
    p.add_argument("--contention",choices=contention.MODES,default="off",
                   help="run/quickstart/smoke 的争用分析。trace 保持并发，tts/apm/voc/all 与 LLM 错峰")
    p.add_argument("--ddr-counter",action="append",default=[],metavar="/sys/PATH",
                   help="可选，厂商提供的单调累计 DDR 字节计数器，总量一个或读写各一个")
    p.add_argument("--result-dir",type=Path,help="smoke 的新结果目录，默认 results/时间")
    args=p.parse_args()
    if args.contention != "off" and args.action not in ("run","quickstart","smoke"):
        p.error("--contention 仅用于 run/quickstart/smoke")
    try:
        measurement_config(args.contention,args.ddr_counter)
    except RuntimeError as e:
        p.error(str(e))
    if args.result_dir and (args.action != "smoke" or args.result_dir.exists()):
        p.error("--result-dir 仅用于 smoke，请指定尚不存在的目录")
    if args.tts_backend == "npu" and not (0 < args.tts_gpu_layers <= 2147483647):
        p.error("NPU TTS 的 --tts-gpu-layers 必须是正整数")
    if args.serial: ADB.extend(["-s",args.serial])
    a=args.action
    if a=="stop": return stop()
    if a=="logs": return logs(args.full)
    if a=="open": return launch(read_key())
    if a=="status":
        with bridge(read_key()) as http:
            s=state(http)
            s.pop("text",None)
            print(json.dumps(s,ensure_ascii=False,indent=2))
        return
    check_phone()
    if a in ("install","quickstart","run","smoke"):
        prepare_runtime(args.device_model_dir)
    if a in ("install","quickstart"):
        deploy()
        print("程序、DSP 库、参考音频和通话页已部署，直接使用手机已有权重。")
    if a in ("probe","quickstart"):
        probe(args.single, deployed=(a=="quickstart"),
              tts_backend=args.tts_backend, tts_gpu_layers=args.tts_gpu_layers)
    if a in ("run","smoke","quickstart"):
        try:
            key=start(args.single, args.tts_backend, args.tts_gpu_layers, args.contention, args.ddr_counter)
            if a=="smoke":
                out = args.result_dir or ROOT/"results"/time.strftime("%Y%m%d-%H%M%S")
                report = None
                try:
                    with bridge(key) as http:
                        report = smoke(http,out)
                finally:
                    try:
                        if args.contention != "off":
                            try:
                                capture(out,args.serial,args.contention,report)
                            except Exception as error:
                                if report is not None:
                                    raise
                                print("原始回放失败，额外诊断采集也失败",error,file=sys.stderr)
                    finally:
                        stop()
            else: launch(key)
        except TraceIncomplete:
            raise
        except Exception:
            print("请先用 python3 scripts/phone.py logs --full > service.log 保存完整错误和启动信息；"
                  "再次 run 会覆盖手机日志，重试前先执行 stop。",file=sys.stderr)
            raise

if __name__=="__main__":
    try: main()
    except TraceIncomplete as exc:
        print(exc,file=sys.stderr)
        sys.exit(TRACE_INCOMPLETE)
    except (RuntimeError,OSError,ValueError,subprocess.SubprocessError,HTTPException) as exc:
        sys.exit(f"操作失败，{exc}")
