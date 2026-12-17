#!/usr/bin/env python3
"""同一音频、权重与设备映射下比较并发与分模块错峰，也可离线汇总。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from . import contention, duplex_diag, phone
else:
    import contention
    import duplex_diag
    import phone


def read_run(folder):
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    diag = json.loads((folder/"diag.json").read_text(encoding="utf-8"))
    return report,diag


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def reparse(previous, log, report):
    """A different run can have the same mode, IDs and call counts."""
    current = contention.analyze(log)
    if not current or current["config"] != previous["config"]:
        raise ValueError("候选日志的采集配置不匹配")
    def identity(data):
        return {(r["id"],r["mod"],r["start_us"],r["end_us"]) for r in data["spans"]}
    old = identity(previous)
    if not old or not old.issubset(identity(current)):
        raise ValueError("候选日志与原记录的调用 ID 或时间戳不一致，禁止跨会话拼接")
    audit = contention.audit(current,report)
    if not audit["complete"]:
        contention.show_audit(audit)
        raise ValueError("重读后仍缺失记录")
    return current,audit


def reuse(folder, destination, args, mode, use_phone_log=False):
    report,diag = read_run(folder)
    d = diag.get("contention")
    if (not report.get("functional_pass") or not d or mode not in contention.MODES[1:]
            or report.get("contention_mode") != mode):
        raise ValueError("原回放失败或未保存对应模式的数据")
    if not args.offline:
        mapping = phone.execution_config(args.single,args.tts_backend,args.tts_gpu_layers)
        if (tuple(report[k] for k in ("sessions","npu_sessions","tts_backend","tts_gpu_layers")) != mapping
                or report["build"] != phone.BUILD_MARKER.decode() or report["incoming_seconds"] != 36
                or report["ddr_counters"] != len(args.ddr_counter)):
            raise ValueError("回放配置与当前请求不同")
    check = contention.audit(d,report)
    if check["complete"] and args.offline:
        return folder
    log = None
    if not check["complete"]:
        contention.show_audit(check)
        # The previous log is available only until a new process starts.
        if mode == "trace" and args.trace_log:
            log = args.trace_log.read_text(encoding="utf-8",errors="replace")
        elif (folder/"events.log").is_file():
            log = (folder/"events.log").read_text(encoding="utf-8")
        elif use_phone_log:
            print("启动前尝试从手机现存 service.log 重新读取本轮记录",flush=True)
            log = duplex_diag.device_log(True,args.serial)
        else:
            raise ValueError("缺少可复查的事件日志")
        diag["contention"],check = reparse(d,log,report)
    diag["trace_audit"] = check
    diag["reused_from"] = str(folder)
    destination.mkdir(parents=True)
    # Keep the source folder untouched and do not copy generated text or audio.
    report.pop("text",None)
    save(destination/"report.json",report)
    save(destination/"diag.json",diag)
    if log is not None:
        (destination/"events.log").write_text(contention.event_log(log),encoding="utf-8")
    print("复查通过，已保存到",destination)
    return destination


def replay(base, out, label, mode, retries, excluded, cooldown):
    for attempt in range(retries+1):
        if attempt and cooldown:
            time.sleep(cooldown)
        folder = out/(label if not attempt else f"{label}-retry{attempt}")
        print("正在回放",folder,flush=True)
        try:
            subprocess.run(base+["--contention",mode,"--result-dir",str(folder)],check=True)
            return folder
        except subprocess.CalledProcessError as exc:
            if exc.returncode != phone.TRACE_INCOMPLETE:
                raise
            report,diag = read_run(folder)
            if not report.get("functional_pass") or not diag.get("trace_audit"):
                raise
            excluded.append(dict(folder=folder.name,mode=mode,problems=diag["trace_audit"]["problems"]))
            print("该次采集未计入对照。"+("将重试本组。" if attempt < retries else "继续后续组。"),flush=True)
    return None


def compare(folders):
    modes = defaultdict(list)
    runs = []
    config = None
    for folder in folders:
        report,diag = read_run(folder)
        data = diag.get("contention")
        if (not report["functional_pass"] or not data or not data["config"] or
                report["contention_mode"] != data["config"]["mode"]):
            raise ValueError(f"{folder} 缺少有效回放或争用记录")
        problems = contention.audit(data,report)["problems"]
        if problems:
            raise ValueError(f"{folder} " + "，".join(problems))
        settings = {k:report[k] for k in ("build","sessions","npu_sessions","tts_backend",
                                          "tts_gpu_layers","incoming_seconds","ddr_counters")}
        if config is not None and settings != config:
            raise ValueError("构建、卸载配置、输入时长或计数器数量不同，不能合并")
        config = settings
        mode = report["contention_mode"]
        modes[mode].extend(r for r in data["spans"] if r["mod"] == "llm")
        runs.append(dict(folder=folder.name, mode=mode, reused_from=diag.get("reused_from"), p95_ms=report["p95_ms"],
                         rejected=report["rejected"], output_drops=report["output_drops"],
                         frame_budget_pass=report["frame_budget_pass"], voc_rtf=diag.get("voc_rtf"),
                         snapshot=diag.get("device_snapshot"), modules=data["modules"], devices=data["devices"],
                         llm_overlap=data["llm_overlap"]))
    if not modes.get("trace") or len(modes) < 2:
        raise ValueError("至少需要 trace 与一组错峰回放")
    pairs = {}
    for mode,rows in modes.items():
        if mode == "trace":
            continue
        peer = "any" if mode == "all" else mode
        baseline = modes["trace"]
        exposed = [r for r in baseline if r["overlap_us"][peer]]
        pairs[mode] = dict(trace_exposed_calls=len(exposed), gated_calls=len(rows),
                           trace_vs_gated=contention.matched(rows,baseline),
                           exposed_trace_vs_gated=contention.matched(rows,exposed))
    return dict(config=config, runs=runs, comparisons=pairs,
                ratio_definition="target = trace, base = gated. Ratio = target/base. Delta = target - base.")


def show(result):
    for r in result["runs"]:
        llm = r["modules"]["llm"]
        print(f"{r['mode']:5} 帧 P95 {r['p95_ms']:.1f} ms，拒收 {r['rejected']}，"
              f"输出丢块 {r['output_drops']}，LLM 错峰等待 {llm['wait_us']/1000:.2f} ms，"
              f"VTCM 申请 {llm['acquire_us']/1000:.2f} ms，释放请求 {llm['callbacks']} 次")
    print("同工作量下，并发 / 错峰的 LLM 计算耗时倍数。正差值表示并发时更慢。")
    for peer,pair in result["comparisons"].items():
        m = pair["trace_vs_gated"]
        if not m or not pair["exposed_trace_vs_gated"]:
            print(peer, "缺少匹配的工作量或真实重叠，不能判断")
            continue
        print(f"  {peer:4} {m['us']['ratio']}×，Q4 DSP {m['q_us']['ratio']}×，"
              f"Q4 逻辑带宽变化 {m['logical_q4_dsp_GBps']['delta']:+.3f} GB/s，"
              f"每次 LLM 调用的 VTCM 申请耗时差 {m['acquire_us']['delta']} us，"
              f"匹配并发/错峰 {m['target_calls']}/{m['base_calls']} 次")
        if m["system_ddr_GBps"]:
            print(f"       LLM 计算区间内，系统 DDR 变化 {m['system_ddr_GBps']['delta']:+.3f} GB/s")
    print("该比较包含调度及其他共享资源的影响，温控和输入拒收也可能改变结果。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial")
    p.add_argument("--device-model-dir", "--dir", default=phone.MODEL_DIR)
    p.add_argument("--single",action="store_true")
    p.add_argument("--tts-backend",choices=("cpu","npu"),default="npu")
    p.add_argument("--tts-gpu-layers",type=int,default=99)
    p.add_argument("--ddr-counter",action="append",default=[],metavar="/sys/PATH")
    p.add_argument("--modes",nargs="+",choices=contention.MODES[2:],default=list(contention.MODES[2:]),
                   help="需要与 trace 对比的错峰模式，默认 tts apm voc all")
    p.add_argument("--repeat",type=int,default=1,help="重复轮数，偶数轮反转顺序")
    p.add_argument("--cooldown",type=int,default=0,help="两次回放间的冷却秒数")
    p.add_argument("--out",type=Path,help="新建结果目录")
    p.add_argument("--offline",nargs="+",type=Path,help="仅读取已有回放目录，不访问手机")
    p.add_argument("--resume",type=Path,help="从旧的 ab-时间 目录复用合格回放，只补测缺失组，输出到新目录")
    p.add_argument("--trace-log",type=Path,help="恢复首轮 trace 时使用本地保存的原 service.log")
    p.add_argument("--retries",type=int,default=1,help="仅对回放成功但采集不完整的组额外重试次数，默认 1")
    a = p.parse_args()
    if a.retries < 0 or (a.offline and a.resume):
        p.error("--retries 不能为负，--offline 与 --resume 不能同时使用")
    if a.resume and not (a.resume/"01-trace").is_dir():
        p.error("--resume 需要含 01-trace 的 ab-时间 目录")
    if a.trace_log and (not a.trace_log.is_file() or not (a.resume or a.offline)):
        p.error("--trace-log 需要已有文件，并配合 --resume 或 --offline")
    if a.repeat < 1 or a.cooldown < 0 or len(a.modes) != len(set(a.modes)):
        p.error("轮数必须为正，冷却秒数不能为负，模式不能重复")
    out = a.out or phone.ROOT/"results"/time.strftime("ab-%Y%m%d-%H%M%S")
    if out.exists():
        p.error("输出目录已存在，请用 --out 指定新目录")
    folders,excluded,missing = [],[],[]
    if a.offline:
        for i,source in enumerate(a.offline):
            report,diag = read_run(source)
            mode = report["contention_mode"]
            if len(a.offline)==1 and not a.trace_log:
                if not report["functional_pass"]:
                    raise ValueError("回放未通过功能验证")
                audit = contention.audit(diag["contention"],report)
                contention.show_audit(audit)
                out.mkdir(parents=True)
                save(out/"audit.json",audit)
                print("核对报告",out/"audit.json")
                if not audit["complete"]:
                    raise ValueError("请提供同一轮 service.log 复查或补测")
                return
            folders.append(reuse(source,out/f"{i+1:02}-{mode}",a,mode))
        if len(folders)==1:
            report,diag = read_run(folders[0])
            audit = contention.audit(diag["contention"],report)
            contention.show_audit(audit)
            out.mkdir(parents=True,exist_ok=True)
            save(out/"audit.json",audit)
            return
    else:
        phone.measurement_config("trace",a.ddr_counter)
        phone.execution_config(a.single,a.tts_backend,a.tts_gpu_layers)
        base = [sys.executable, str(phone.ROOT/"scripts/phone.py"),"smoke","--tts-backend",a.tts_backend,
                "--tts-gpu-layers",str(a.tts_gpu_layers),"--device-model-dir",a.device_model_dir]
        if a.serial:
            base.extend(["--serial",a.serial])
        if a.single:
            base.append("--single")
        for path in a.ddr_counter:
            base.extend(["--ddr-counter",path])
        out.mkdir(parents=True)
        order = ["trace",*a.modes]
        launched = False
        for i in range(a.repeat):
            for mode in (order if i % 2 == 0 else reversed(order)):
                label = f"{i+1:02}-{mode}"
                if a.resume:
                    candidates = [a.resume/label,*sorted(a.resume.glob(label+"-retry*"))]
                    for old in candidates:
                        if not (old/"report.json").is_file() or not (old/"diag.json").is_file():
                            continue
                        try:
                            prior = reuse(old,out/label,a,mode,use_phone_log=not launched and label=="01-trace")
                        except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as err:
                            print(f"无法复用 {old}，{err}。保留原文件。",flush=True)
                            continue
                        print("复用通过核对的回放",prior,flush=True)
                        folders.append(prior)
                        break
                    else:
                        prior = None
                    if prior is not None:
                        continue
                if launched and a.cooldown:
                    time.sleep(a.cooldown)
                launched = True
                folder = replay(base,out,label,mode,a.retries,excluded,a.cooldown)
                if folder is None:
                    missing.append(label)
                else:
                    folders.append(folder)
                save(out/"progress.json",dict(accepted=[str(f) for f in folders],excluded=excluded,missing=missing))
        if missing:
            accepted = {read_run(f)[0]["contention_mode"] for f in folders}
            if "trace" not in accepted or len(accepted) < 2:
                raise ValueError(f"缺少合格基线或错峰组，详情见 {out/'progress.json'}")
    result = compare(folders)
    result.update(complete=not missing,excluded=excluded,missing=missing)
    if a.offline:
        out.mkdir(parents=True, exist_ok=True)
    save(out/"comparison.json",result)
    show(result)
    print("对照报告",out/"comparison.json")
    if missing:
        raise ValueError("仅完成部分对照，仍缺少 "+", ".join(missing))


if __name__ == "__main__":
    try:
        main()
    except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as err:
        sys.exit(f"对照失败，已保留已有结果。{err}")
