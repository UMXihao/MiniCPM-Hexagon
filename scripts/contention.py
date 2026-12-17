"""Analyze host compute intervals and DSP batch metrics. Times are integer us."""
from collections import defaultdict
import re
import statistics

PEERS = ("tts", "apm", "voc")
MODULES = ("llm",) + PEERS
MODES = ("off", "trace") + PEERS + ("all",)
# stderr shares a file with partially flushed stdout. A marker can follow a
# digit or a CJK character directly. Split BEFORE interpreting any fields.
MARKER = re.compile(r"PHONE_([A-Z][A-Z0-9_]*)[ \t]+")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FIELDS = re.compile(r"(?<!\S)([a-z_]+)=(-?\d+|[a-z]+)(?=\s|$)")
SPAN = "id start_us end_us wait_us tokens ok cpu_ops cpu_bytes ddr_ok ddr_bytes".split()
DSP = ("id dev batches mm_ops mm_bytes mm_us q_ops q_bytes q_us requested granted "
       "acquires acquire_us longest_us callbacks releases hvx_ops hvx_peak ddr_ops").split()


def ratio(n, d):
    return round(n/d, 6) if d else None


def distribution(values):
    if not values:
        return None
    v = sorted(values)
    return dict(n=len(v), mean=round(statistics.mean(v), 3),
                p50=round(statistics.median(v), 3), p95=v[(95*len(v)+99)//100-1], max=v[-1])


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append((start, end))
        else:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
    return result


def intersections(rows, intervals, key):
    """Two sorted lists of half-open intervals. Merge nested peer spans first."""
    merged = union(intervals)
    j = 0
    for r in rows:
        start, end = r["start_us"], r["end_us"]
        while j < len(merged) and merged[j][1] <= start:
            j += 1
        i, duration = j, 0
        while i < len(merged) and merged[i][0] < end:
            duration += min(merged[i][1], end) - max(merged[i][0], start)
            i += 1
        r.setdefault("overlap_us", {})[key] = duration


def aggregate(rows):
    def total(key):
        return sum(x[key] for x in rows)
    elapsed = total("us")
    sampled = [r for r in rows if r["ddr_ok"]]
    q_timed = [r for r in rows if r["q_us"] > 0]
    byte_count = total("cpu_bytes") + total("mm_bytes")
    return dict(calls=len(rows), active_us=elapsed, wait_us=total("wait_us"),
                duration_us=distribution([r["us"] for r in rows]),
                cpu_mm_ops=total("cpu_ops"), cpu_mm_bytes=total("cpu_bytes") or None,
                htp_mm_ops=total("mm_ops"), htp_mm_bytes=total("mm_bytes") or None,
                logical_mm_GBps=ratio(byte_count, elapsed*1000) if byte_count else None,
                q4_ops=total("q_ops"), q4_bytes=total("q_bytes"), q4_dsp_us=total("q_us"),
                logical_q4_dsp_GBps=ratio(sum(r["q_bytes"] for r in q_timed),
                                          sum(r["q_us"] for r in q_timed)*1000),
                system_ddr_samples=len(sampled),
                system_ddr_GBps=ratio(sum(r["ddr_bytes"] for r in sampled),
                                       sum(r["ddr_us"] for r in sampled)*1000),
                acquire_us=total("acquire_us"), callbacks=total("callbacks"))


def device_summary(samples):
    def total(key):
        return sum(s[key] for s in samples)
    peak = max(s["hvx_peak"] for s in samples)
    fractions = [s["hvx_peak"]/s["granted"] for s in samples if s["granted"] and s["hvx_ops"]]
    return dict(batches=total("batches"), requested_bytes=max(s["requested"] for s in samples),
                min_granted_bytes=min(s["granted"] for s in samples),
                short_grant_spans=sum(s["requested"] > s["granted"] for s in samples),
                cached_acquires=total("acquires"), acquire_us=total("acquire_us"),
                mean_acquire_us=ratio(total("acquire_us"),total("acquires")),
                max_acquire_us=max(s["longest_us"] for s in samples),
                release_requests=total("callbacks"), cached_releases=total("releases"),
                hvx_ops=total("hvx_ops"), hvx_peak_bytes=peak if total("hvx_ops") else None,
                peak_fraction=round(max(fractions),6) if fractions else None,
                f16_ddr_ops=total("ddr_ops"), mm_ops=total("mm_ops"), mm_us=total("mm_us"),
                logical_mm_bytes=total("mm_bytes"), q4_ops=total("q_ops"), q4_us=total("q_us"))


def matched(base, target):
    """Weight baseline by the target's mix of phases, token counts and Q4 work."""
    def group(rows):
        classes = defaultdict(list)
        for r in rows:
            if r["q_ops"] and r["q_bytes"] and r["q_us"]:
                classes[(r["phase"], r["tokens"], r["q_ops"], r["q_bytes"])].append(r)
        return classes

    a, b = group(base), group(target)
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return None
    n = sum(len(b[k]) for k in keys)
    result = dict(base_calls=sum(len(a[k]) for k in keys), target_calls=n, shape_groups=len(keys))
    means = {}
    for metric in ("us","q_us","acquire_us","callbacks","wait_us","q_bytes","ddr_bytes","ddr_us"):
        if metric.startswith("ddr_") and not all(x["ddr_ok"] for k in keys for x in a[k]+b[k]):
            continue
        before = sum(len(b[k])*statistics.mean(x[metric] for x in a[k]) for k in keys)/n
        after = sum(sum(x[metric] for x in b[k]) for k in keys)/n
        means[metric] = (before,after)
        result[metric] = dict(base_mean=round(before,3), target_mean=round(after,3),
                              delta=round(after-before,3), ratio=ratio(after,before))
    for key,size,time in (("logical_q4_wall_GBps","q_bytes","us"),
                          ("logical_q4_dsp_GBps","q_bytes","q_us"),
                          ("system_ddr_GBps","ddr_bytes","ddr_us")):
        if size not in means:
            result[key] = None
            continue
        before,after = [v/(1000*t) for v,t in zip(means[size],means[time])]
        result[key] = dict(base=round(before,6),target=round(after,6),
                           delta=round(after-before,6),ratio=ratio(after,before),
                           drop_pct=round(100*(1-after/before),3) if before else None)
    return result


def failures(log):
    # Host error, DSP detail and the abort may describe the same failure.
    # Preserve separate evidence instead of summing the different log sources.
    alloc, failed, scratch = [], [], []
    for line in log.splitlines():
        if "PHONE_HTP_VTCM_ALLOC " in line:
            item = dict(re.findall(r"\b(session|requested|granted|rctx|initial_us)=(\d+)",line))
            if item:
                alloc.append({**{k:int(v) for k,v in item.items()},
                              "failed":"acquire_failed" in line or "pointer_query_failed" in line})
        if "PHONE_HTP_OP_FAIL device=" in line and "VTCM-TOO-SMALL" in line:
            failed.extend(re.findall(r"device=(HTP\d+)",line))
        if "HTP_MATMUL_VTCM path=" in line:
            m = re.search(r"needed=(\d+) have=(\d+)",line)
            if m:
                scratch.append(dict(needed=int(m[1]), granted=int(m[2])))
        if "PHONE_HTP_VTCM_FAIL device=" in line:
            m = re.search(r"device=(HTP\d+).*?granted=(\d+) hvx_peak=(\d+)",line)
            if m and int(m[3]) > int(m[2]):
                scratch.append(dict(device=m[1],needed=int(m[3]),granted=int(m[2])))
    return dict(allocations=alloc, capacity_error_devices=failed, scratch_evidence=scratch)


def records(log):
    """Yield isolated records and filtered-log line numbers, without free text."""
    for number, line in enumerate(log.splitlines(),1):
        if "PHONE_" not in line:
            continue
        line = ANSI.sub("",line)
        marks = list(MARKER.finditer(line))
        for i,m in enumerate(marks):
            if m[1] not in ("SPAN","DSP","RESOURCE_CONFIG"):
                continue
            end = marks[i+1].start() if i+1 < len(marks) else len(line)
            fields = FIELDS.findall(line[m.end():end])
            yield number, m[1], fields, m.start() > 0 or len(marks) > 1


def event_log(log):
    """Export only telemetry and allowed labels. Never store the surrounding text."""
    fields = set(SPAN + DSP + ["llm_sessions","tts_session","ddr_counters","ddr_us","seq"])
    labels = {"mod":MODULES,"mode":MODES,"phase":("prefill","decode","encode","other")}
    lines = []
    for _,kind,pairs,_ in records(log):
        values = [f"{k}={v}" for k,v in pairs if
                  (k in fields and re.fullmatch(r"-?[0-9]+",v)) or v in labels.get(k,())]
        lines.append("PHONE_"+kind+" "+" ".join(values)+"\n")
    return "".join(lines)


def analyze(log):
    config, spans, dsps, issues = None, {}, {}, []
    joined = 0
    for number,kind,pairs,inline in records(log):
        joined += int(inline)
        d = dict(pairs)
        info = {"line":number, "kind":kind}
        for k in ("id","dev"):
            if d.get(k,"").isdigit():
                info[k] = int(d[k])
        if len(d) != len(pairs):
            issues.append(dict(info,reason="duplicate_field"))
            continue
        if kind == "RESOURCE_CONFIG":
            if config is not None:
                raise ValueError("多次启动的争用日志不能合并，请分开分析")
            if d.get("mode") not in MODES:
                raise ValueError("无法识别争用模式")
            try:
                config = dict(mode=d["mode"],llm_sessions=int(d["llm_sessions"]),
                              tts_session=int(d["tts_session"]),ddr_counters=int(d["ddr_counters"]))
            except (KeyError,ValueError):
                issues.append(dict(info,reason="bad_config"))
            continue
        required = SPAN + ["mod"] if kind == "SPAN" else DSP
        missing = [k for k in required if k not in d]
        if missing:
            issues.append(dict(info,reason="missing_fields",fields=missing))
            continue
        try:
            if kind == "SPAN":
                v = {k:int(d[k]) for k in SPAN}
                if v["id"] in spans:
                    issues.append(dict(info,reason="duplicate_span"))
                    continue
                phase = d.get("phase","other")
                if (d["mod"] not in MODULES or v["end_us"] < v["start_us"]
                        or min(v.values()) < 0 or not v["id"] or v["ddr_ok"] > 1 or v["ok"] > 1
                        or phase not in ("other","prefill","decode","encode")):
                    issues.append(dict(info,reason="invalid_span"))
                    continue
                v.update(mod=d["mod"],us=v["end_us"]-v["start_us"],phase=phase,seq=int(d.get("seq",-1)))
                v["ddr_us"] = int(d.get("ddr_us",v["us"]))
                if v["ddr_us"] <= 0:
                    v["ddr_ok"] = 0
                spans[v["id"]] = v
            else:
                v = {k:int(d[k]) for k in DSP}
                key = v["id"], v["dev"]
                if key in dsps:
                    issues.append(dict(info,reason="duplicate_dsp"))
                    continue
                if min(v.values()) < 0 or not v["id"] or v["dev"] > 2:
                    issues.append(dict(info,reason="invalid_dsp"))
                    continue
                dsps[key] = v
        except ValueError:
            issues.append(dict(info,reason="invalid_number"))
    evidence = failures(log)
    if config is None and not spans and not dsps and not issues and not any(evidence.values()):
        return None
    devices = defaultdict(list)
    by_id = defaultdict(list)
    for (span_id,dev),v in dsps.items():
        r = spans.get(span_id)
        if r is None or (config and not (
                (r["mod"]=="llm" and dev < config["llm_sessions"]) or
                (r["mod"]=="tts" and dev == config["tts_session"]))):
            issues.append(dict(kind="DSP", id=span_id, dev=dev, batches=v["batches"],
                               reason="orphan_dsp" if r is None else "wrong_device"))
            continue
        by_id[span_id].append(v)
        devices[f"HTP{dev}"].append(v)
    success = sorted((r for r in spans.values() if r["ok"] and r["us"] > 0),key=lambda r:r["start_us"])
    for row in success:
        samples = by_id[row["id"]]
        for key in ("mm_ops","mm_bytes","mm_us","q_ops","q_bytes","q_us","acquire_us","callbacks"):
            row[key] = sum(x[key] for x in samples)
    groups = {mod:[r for r in success if r["mod"] == mod] for mod in MODULES}
    llm = groups["llm"]
    peers = {mod:[(r["start_us"], r["end_us"]) for r in groups[mod]] for mod in PEERS}
    peers["any"] = [item for intervals in peers.values() for item in intervals]
    for mod,intervals in peers.items():
        intersections(llm,intervals,mod)
    alone = [r for r in llm if not r["overlap_us"]["any"]]
    wall = sum(r["us"] for r in llm)
    overlap = {}
    for mod in peers:
        active = [r for r in llm if r["overlap_us"][mod]]
        only = [r for r in active if mod == "any" or all(not r["overlap_us"][p] for p in PEERS if p != mod)]
        micros = sum(r["overlap_us"][mod] for r in active)
        overlap[mod] = dict(us=micros, fraction=ratio(micros,wall), calls=len(active),
                            exclusive=aggregate(only), matched_to_alone=matched(alone,only))
    phases = {p:aggregate([r for r in llm if r["phase"]==p]) for p in sorted({r["phase"] for r in llm})}
    return dict(config=config, malformed_or_unmatched=len(issues), llm_phases=phases,
                issues=issues, inline_records=joined,
                failed_or_empty_calls=len(spans)-len(success),
                modules={k:aggregate(v) for k,v in groups.items()}, llm_alone=aggregate(alone),
                llm_overlap=overlap, devices={k:device_summary(v) for k,v in sorted(devices.items())},
                evidence=evidence, spans=success, dsp_records=list(dsps.values()))


def show(d):
    if not d:
        return
    config = d["config"]
    if config and config["mode"] != "off":
        print(f"争用模式 {config['mode']}。以下为主机计算区间，重叠比例以 LLM 计算时间为分母。")
        for mod,s in d["modules"].items():
            print(f"  {mod:4} {s['calls']:5} 次，计算 {s['active_us']/1000:.2f} ms，错峰等待 {s['wait_us']/1000:.2f} ms",
                  "矩阵逻辑 GB/s",s["logical_mm_GBps"],"系统 DDR GB/s",s["system_ddr_GBps"])
        for mod,s in d["llm_overlap"].items():
            pair = s["matched_to_alone"]
            factor = pair["us"]["ratio"] if pair else "样本不足"
            pct = f"{s['fraction']*100:.2f}%" if s["fraction"] is not None else "无 LLM 样本"
            print(f"  LLM × {mod:4} {s['us']/1000:.2f} ms，{pct}，同工作量耗时倍数 {factor}")
        for phase,s in d["llm_phases"].items():
            print(f"  LLM {phase} {s['calls']} 次，Q4 DSP 逻辑 GB/s",s["logical_q4_dsp_GBps"])
        print("单模块倍数只比较仅与该模块重叠和无重叠的调用。系统计数缺失时显示 None，逻辑字节仅覆盖已观测的矩阵乘。")
        if d["malformed_or_unmatched"] or d["failed_or_empty_calls"]:
            print("日志缺项或未匹配",d["malformed_or_unmatched"],"失败或空调用",d["failed_or_empty_calls"])
    for dev,s in d["devices"].items():
        print(f"  {dev} VTCM 缓存申请 {s['cached_acquires']} 次，累计 {s['acquire_us']} us，"
              f"单次最大 {s['max_acquire_us']} us，释放请求 {s['release_requests']} 次，"
              f"HVX 峰值/获批 {s['hvx_peak_bytes']}/{s['min_granted_bytes']} B")
    if d["evidence"]["capacity_error_devices"]:
        print("VTCM 容量错误设备",d["evidence"]["capacity_error_devices"])


def check(d, report):
    """Keep functional success and trace completeness separate."""
    problems = []
    cfg = d.get("config")
    if not cfg or cfg["mode"] == "off":
        return ["未启用采集"]
    if (cfg["llm_sessions"] != report["sessions"] or
            cfg["tts_session"] != (-1 if report["tts_backend"] == "cpu" else report["sessions"]) or
            cfg["ddr_counters"] != report.get("ddr_counters", 0)):
        problems.append("采集配置与回放不一致")
    if d["malformed_or_unmatched"]:
        problems.append(f"解析异常或无法关联的记录 {d['malformed_or_unmatched']} 条")
    if report.get("unassigned_batches"):
        problems.append(f"手机端未归属批次 {report['unassigned_batches']} 个")
    if cfg["mode"] != report.get("contention_mode"):
        problems.append("争用模式与回放不一致")
    if report.get("measured_in_flight"):
        problems.append("采集截止时仍有在途计算")
    if d["failed_or_empty_calls"]:
        problems.append("存在失败或空调用")
    for mod,summary in d["modules"].items():
        expected = report.get("measured_calls",{}).get(mod)
        if not summary["calls"] or (expected is not None and summary["calls"] != expected):
            problems.append(f"{mod} 区间数异常（日志 {summary['calls']}，手机 {expected}）")
        if cfg["ddr_counters"] and summary["system_ddr_samples"] != summary["calls"]:
            problems.append(f"{mod} 系统 DDR 计数器读取失败或重置")
    for dev in range(report["npu_sessions"]):
        key = f"HTP{dev}"
        s = d["devices"].get(key)
        expected = report.get("measured_htp",{}).get(key,{})
        if (not s or not s["min_granted_bytes"] or not s["requested_bytes"] or
                not s["mm_ops"] or (dev < report["sessions"] and not s["q4_ops"])):
            problems.append(f"{key} 计数缺失")
            continue
        if "batches" in expected and s["batches"] != expected["batches"]:
            problems.append(f"{key} 批次数异常（关联 {s['batches']}，手机 {expected['batches']}）")
        # Also compare the independent lifetime counters. Equal event counts
        # alone do not protect against a truncated numeric field.
        counters = {"mm_bytes":"logical_mm_bytes","mm_us":"mm_us","q4_us":"q4_us",
                    "acquires":"cached_acquires","acquire_us":"acquire_us","longest_us":"max_acquire_us",
                    "callbacks":"release_requests","releases":"cached_releases",
                    "hvx_ops":"hvx_ops","ddr_ops":"f16_ddr_ops"}
        mismatch = [k for k,v in counters.items() if k in expected and s.get(v) != expected[k]]
        if mismatch:
            problems.append(f"{key} 累计值不一致（{', '.join(mismatch)}）")
        if dev < report["sessions"]:
            deltas = report.get("htp_delta",[])
            actual, wanted = s["q4_ops"], deltas[dev] if dev < len(deltas) else None
        else:
            actual, wanted = s["mm_ops"], report.get("tts_htp_delta")
        if wanted is not None and actual != wanted:
            problems.append(f"{key} 矩阵次数异常（关联 {actual}，手机 {wanted}）")
    mode = cfg["mode"]
    gated = "any" if mode == "all" else mode
    if gated in d["llm_overlap"] and d["llm_overlap"][gated]["us"]:
        problems.append(f"{mode} 错峰后仍有重叠")
    return problems


def audit(d, report):
    """Compare the independent /state counters with parsed data, including V3 archives."""
    problems = check(d,report)
    seen = {r["id"] for r in d["spans"]}
    counts = report.get("measured_calls",{})
    expected = sum(counts.values()) if all(m in counts for m in MODULES) else None
    missing = [] if expected is None else [i for i in range(1,expected+1) if i not in seen]
    if missing and not any("区间数异常" in p for p in problems):
        problems.append("缺少预期的调用 ID")
    orphans = [{"id":r["id"],"dev":r["dev"],"batches":r["batches"],"mm_ops":r["mm_ops"]}
               for r in d["dsp_records"] if r["id"] not in seen]
    return dict(complete=not problems, problems=problems, expected_calls=expected,
                valid_calls=len(seen), missing_or_failed_ids=missing, dsp_without_valid_span=orphans,
                unassigned_batches=report.get("unassigned_batches"), issues=d.get("issues",[]))


def show_audit(a):
    if a["complete"]:
        print(f"已核对 {a['valid_calls']} 个计算区间及对应的设备计数。")
        return
    print("争用采集未通过核对，"+"，".join(a["problems"]))
    if a["missing_or_failed_ids"]:
        print("缺失或失败的区间 ID（前 12 个）",a["missing_or_failed_ids"][:12])
    for v in a["dsp_without_valid_span"][:8]:
        print(f"  HTP{v['dev']} 未关联到有效区间 id={v['id']}，批次 {v['batches']}，矩阵 {v['mm_ops']}")
    for v in a["issues"][:8]:
        if v["reason"] != "orphan_dsp":
            print("  记录问题",v)
