#!/usr/bin/env python3
"""离线分析 MiniCPM-o 4.5 手机服务日志。默认只读现有部署，--diag 选择诊断版。"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
if __package__:
    from . import contention
else:
    import contention

BASE = "/data/local/tmp/minicpm45-v81"
ROW = re.compile(r"PHONE_(FRAME|READY|COST|STAGE|ENCODER|VOC|REJECT)\s+")
NUM = r"-?\d+(?:\.\d+)?"
FIELDS = re.compile(r"\b([a-z_]+)=(" + NUM + r")")
ENC = re.compile(r"\[prof\] encoder index=(\d+).*?APM=([\d.]+)ms")
PRE = re.compile(r"\[prof\] llm prefill( \(fused\))? n_past=\d+->\d+ tokens=(-?\d+) ms=([\d.]+)")
DEC = re.compile(r"\[prof\] llm decode n_past=\d+->\d+ tokens=(-?\d+) ms=([\d.]+) listen=([01])")
HTP = re.compile(r"\bhtp=(\d+),(\d+)")
# Keep this expression compatible with both Python re and Android grep -E.
# Restrict retained text to backend/configuration diagnostics, not generated speech.
DIAGNOSTIC_PATTERN = (
    r"PHONE_(TTS_CONFIG|BUILD|HTP_[A-Z0-9_]+|ERROR)([ :]|$)|HTP_MATMUL_[A-Z0-9_]+([ :]|$)|ggml-hex:|"
    r"GGML_(ABORT|ASSERT)|VTCM-TOO-SMALL|^[ ]*build[ :]|"
    r"(load_tensors|llama_model_load_tensors|llama_context|llama_kv_cache[^ :]*):.*(buffer|offload|allocat)|"
    r"ggml_(gallocr|backend)[^ :]*:.*(failed|error|allocat)"
)
DIAGNOSTIC = re.compile(DIAGNOSTIC_PATTERN)
KEYS = {
    "FRAME": "seq speak ms queued pcm", "STAGE": "seq pre dec tts_wait",
    "COST": "seq at before worker kv mm_us small", "ENCODER": "seq apm",
    "VOC": "ms samples wait", "REJECT": "at dropped", "READY": "ndev"
}


def device_log(diag, serial):
    base = BASE + ("-diag" if diag else "")
    adb = [os.environ.get("ADB","adb")] + (["-s",serial] if serial else [])
    # Do not fetch session.key, generated text, or arbitrary log lines.
    pattern = r"PHONE_(FRAME|READY|COST|STAGE|ENCODER|VOC|REJECT|RESOURCE_CONFIG|SPAN|DSP) |\[prof\] (encoder|llm) |" + DIAGNOSTIC_PATTERN
    script = rf"""cd {base} && test -r service.log || exit 2
grep -E {shlex.quote(pattern)} service.log
if [ -r service.pid ]; then
    pid=$(cat service.pid)
    case "$pid" in ''|*[!0-9]*) exit 0;; esac
    if [ "$(readlink /proc/$pid/exe)" = "$PWD/omni-phone" ]; then
        grep -E '^(VmRSS|VmSwap|Threads):' /proc/$pid/status 2>/dev/null
        grep -E '^(MemAvailable|SwapFree):' /proc/meminfo 2>/dev/null
        dumpsys thermalservice 2>/dev/null | grep -i 'Thermal Status:'
    fi
fi
exit 0"""
    result = subprocess.run(adb+["shell",script], capture_output=True, text=True, timeout=45,
                            encoding="utf-8",errors="replace")
    if result.returncode:
        raise RuntimeError("无法读取 " + base + "/service.log，请核对 ADB 设备和部署版本。")
    return result.stdout


def summary(xs):
    v = sorted(xs)
    if not v:
        return None
    return {"n":len(v), "mean":round(statistics.mean(v),3),
            "p50":round(statistics.median(v),3), "p95":round(v[math.ceil(len(v)*.95)-1],3),
            "max":round(v[-1],3)}


def analyze(log):
    frames, stages, costs, enc = {}, {}, {}, {}
    baseline = None
    prof = defaultdict(list)
    voc, reject, system, diagnostics = [], [], {}, []
    for line in log.splitlines():
        if DIAGNOSTIC.search(line):
            diagnostics.append(line)
        # Do not join profiler lines by position: the encoders overlap and
        # forced LISTEN returns before the normal decode profiler is logged.
        m = ENC.search(line)
        if m:
            enc.setdefault(int(m[1]), float(m[2]))
        m = PRE.search(line)
        if m:
            prof["prefill_ms"].append(float(m[3]))
            prof["prefill_fused"].append(int(bool(m[1])))
            if int(m[2]) > 0:
                prof["prefill_kv_growth"].append(int(m[2]))
        m = DEC.search(line)
        if m:
            key = "listen" if m[3]=="1" else "speak"
            prof[key+"_decode_ms"].append(float(m[2]))
            if int(m[1]) > 0:
                prof[key+"_decode_kv_growth"].append(int(m[1]))
        m = re.match(r"^\s*(VmRSS|VmSwap|MemAvailable|SwapFree|Threads|Thermal Status):\s*(\d+)",line,re.I)
        if m:
            system[m[1]+("_kB" if "kB" in line else "")]=int(m[2])
        m = ROW.search(line)
        if not m:
            continue
        typ=m[1]
        fields=dict(FIELDS.findall(line[m.end():]))
        if not all(k in fields for k in KEYS[typ].split()):
            continue
        d = {k:float(fields[k]) if "." in fields[k] else int(fields[k]) for k in KEYS[typ].split()}
        seq=d.get("seq")
        h=HTP.search(line)
        if typ=="READY" and h:
            if frames:
                raise ValueError("日志含多个启动会话，请分别分析各次服务的日志。")
            baseline=(int(h[1]),int(h[2]))
        elif typ=="FRAME" and h:
            if seq in frames:
                raise ValueError("帧序号重复，请使用一次启动的日志。")
            d.update(htp0=int(h[1]),htp1=int(h[2]))
            frames[seq]=d
        elif typ=="COST":
            costs[seq]=d
        elif typ=="STAGE":
            stages[seq]=d
        elif typ=="ENCODER":
            enc[seq]=d["apm"]
        elif typ=="VOC":
            voc.append(d)
        elif typ=="REJECT":
            reject.append(d)
    resource = contention.analyze(log)
    if not frames and not diagnostics and not resource:
        raise ValueError("未找到完整的 PHONE_FRAME。请先运行一次会话并等待处理完输入。")
    rows=[]
    for i,f in sorted(frames.items()):
        out={"seq":i, "speak":f["speak"], "total_ms":f["ms"], "queued_after":f["queued"]}
        prev=frames.get(i-1)
        h=(prev["htp0"],prev["htp1"]) if prev else (baseline if i==1 else None)
        if h:
            out["q4_ops"]=f["htp0"]+f["htp1"]-sum(h)
        if i in enc:
            out["apm_ms"]=enc[i]
        if i in stages:
            s=stages[i]
            out.update(prefill_ms=s["pre"],decode_ms=s["dec"],tts_wait_ms=s["tts_wait"],
                       decode_other_ms=round(s["dec"]-s["tts_wait"],3),
                       llm_stage_ms=round(s["pre"]+s["dec"],3))
        if i in costs:
            c=costs[i]
            out.update(before_ms=c["before"],worker_ms=c["worker"],kv=c["kv"],at_ms=c["at"])
            if i in stages:
                out["worker_other_ms"]=round(c["worker"]-out["llm_stage_ms"],3)
            if i-1 in costs:
                p=costs[i-1]
                out["q4_dsp_ms"]=round((c["mm_us"]-p["mm_us"])/1000,3)
                out["q4_m_lt_32"]=c["small"]-p["small"]
                if i>1 and prev and prev["queued"]>0:
                    out["busy_interval_ms"]=round(c["at"]-p["at"],3)
        rows.append(out)
    metrics=("total_ms","before_ms","worker_ms","apm_ms","prefill_ms","decode_ms","tts_wait_ms",
             "decode_other_ms","llm_stage_ms","worker_other_ms","q4_ops","q4_dsp_ms","busy_interval_ms")
    def group(items):
        return {k:summary([d[k] for d in items if k in d]) for k in metrics if any(k in d for d in items)}
    groups={"all":group(rows), "listen_after_3":group([r for r in rows if not r["speak"] and r["seq"]>3]),
            "speak":group([r for r in rows if r["speak"]])}
    data={"groups":groups,"profiler":{k:summary(v) for k,v in prof.items()},"frames":rows,
          "rejections":reject,"vocoder":voc,"device_snapshot":system,"diagnostics":diagnostics}
    if resource:
        data["contention"] = resource
    audio_samples=sum(x["samples"] for x in voc)
    if audio_samples:
        data["voc_rtf"]=round(24*sum(x["ms"] for x in voc)/audio_samples,4)
    both=[r for r in rows if "q4_ops" in r and "q4_m_lt_32" in r and r["q4_ops"]>0]
    if both:
        data["q4_short_fraction"]=round(sum(r["q4_m_lt_32"] for r in both)/sum(r["q4_ops"] for r in both),5)
    return data


def show(d):
    rows=d["frames"]
    contention.show(d.get("contention"))
    if d["diagnostics"]:
        print("启动配置、后端及错误日志")
        for record in d["diagnostics"]:
            print(record)
    if not rows:
        print("未找到完整的 PHONE_FRAME，保留以上启动/错误信息；没有可报告的完整帧性能样本。")
        return
    print(f"已完成帧记录 {len(rows)}，其中 SPEAK {sum(r['speak'] for r in rows)}，"
          f"完成时仍有其他输入在途 {sum(r['queued_after']>0 for r in rows)}")
    if len(rows)!=rows[-1]["seq"]:
        print("日志不完整，以下统计仅基于已解析记录。")
    if d["rejections"]:
        print("输入拒收累计",d["rejections"][-1]["dropped"])
    print("以下时间为毫秒。每行依次为样本数、均值、中位数、P95 和最大值。")
    def line(name,v):
        if v:
            print(f"  {name:<23} {v['n']:5} {v['mean']:10.2f} {v['p50']:10.2f} {v['p95']:10.2f} {v['max']:10.2f}")
    for k,title in [("all","全部"),("listen_after_3","LISTEN，排除前三帧"),("speak","SPEAK")]:
        if d["groups"][k]:
            print(title)
            for name,v in d["groups"][k].items():
                line(name,v)
    if d["profiler"]:
        print("原始分段日志独立汇总。普通 decode 记录不含开场强制 LISTEN，kv_growth 是上下文净增长量。")
        for k,v in d["profiler"].items():
            line(k,v)
    if "before_ms" not in d["groups"]["all"]:
        print("旧版日志未计时 TTS 入队和 worker 启动前等待，缺项不能视作零。")
    else:
        print("before_ms 可与 apm_ms 重叠。worker_ms 含等编码、预填和解码。tts_wait_ms 已计入 decode_ms。")
        print("busy_interval_ms 仅取上一帧完成后仍有在途输入的相邻完成间隔。")
    if "q4_short_fraction" in d:
        print(f"短矩阵操作占比 M<32 为 {100*d['q4_short_fraction']:.2f}%。q4_dsp_ms 是算子时间之和，不代表利用率。")
    if "voc_rtf" in d:
        print("Token2Wav 计算时间 / 生成音频时长",d["voc_rtf"])
    if d["device_snapshot"]:
        print("读取时的系统快照",json.dumps(d["device_snapshot"],ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diag",action="store_true",help="选择手机上的单独诊断版目录")
    p.add_argument("--serial",help="ADB 序列号")
    p.add_argument("--file",type=Path,help="改为分析电脑上已有的单次 service.log")
    p.add_argument("--out",type=Path,help="保存数值和后端/错误日志的 JSON 报告，不含生成语音文本")
    a=p.parse_args()
    if a.file and a.out and a.file.resolve()==a.out.resolve():
        p.error("请勿使用输入日志作为输出路径")
    source=a.file.read_text(encoding="utf-8",errors="replace") if a.file else device_log(a.diag,a.serial)
    data=analyze(source)
    show(data)
    if a.out:
        a.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as err:
        sys.exit(f"分析失败，{err}")
