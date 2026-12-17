"""Deterministic overlap, matching, A/B and host native tests. No hardware."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import bench_contention
import contention
import duplex_diag
import phone


def span(i, mod, start, end, n=1, ddr=None):
    return (f"PHONE_SPAN id={i} mod={mod} start_us={start} end_us={end} wait_us=7 tokens={n} "
            f"ok=1 cpu_ops=1 cpu_bytes=1000 ddr_ok={int(ddr is not None)} ddr_bytes={ddr or 0}\n")


def dsp(i, dev=0, us=40, wait=1):
    q4 = int(dev == 0)
    return (f"PHONE_DSP id={i} dev={dev} batches=2 mm_ops=2 mm_bytes=100000 mm_us={us} "
            f"q_ops={q4} q_bytes={q4*80000} q_us={q4*us} requested=8192 granted=8192 "
            f"acquires=1 acquire_us={wait} longest_us={wait} callbacks=1 releases=1 "
            "hvx_ops=1 hvx_peak=4096 ddr_ops=1\n")


def session(mode="trace"):
    cfg = f"PHONE_RESOURCE_CONFIG mode={mode} llm_sessions=1 tts_session=1 ddr_counters=0\n"
    t = 200 if mode=="trace" else 100
    return (cfg + dsp(1) + span(1,"llm",0,100) + span(2,"llm",100,100+t) +
            dsp(2,us=t//2,wait=t//10) + span(3,"tts",200,300) + dsp(3,1) +
            span(4,"apm",310,330) + span(5,"voc",340,350))


def report(mode):
    return dict(contention_mode=mode, build=phone.BUILD_MARKER.decode(), sessions=1,npu_sessions=2,
                ddr_counters=0, functional_pass=True, tts_backend="HTP1",tts_gpu_layers=99,
                incoming_seconds=36,p95_ms=800,rejected=0,output_drops=0,frame_budget_pass=True)


class AnalysisTest(unittest.TestCase):
    def test_intersections_and_matched_GBps(self):
        d = contention.analyze(session())
        self.assertEqual(d["modules"]["llm"]["active_us"],300)
        self.assertEqual(d["modules"]["llm"]["wait_us"],14)
        self.assertEqual(d["llm_alone"]["calls"],1)
        self.assertEqual(d["llm_alone"]["logical_q4_dsp_GBps"],2)
        self.assertEqual(d["llm_alone"]["logical_mm_GBps"],1.01)
        self.assertIsNone(d["llm_alone"]["system_ddr_GBps"])
        overlap = d["llm_overlap"]["tts"]
        self.assertEqual(overlap["fraction"],0.333333)
        self.assertEqual(overlap["matched_to_alone"]["us"]["ratio"],2)
        self.assertEqual(overlap["matched_to_alone"]["q_us"]["ratio"],2.5)
        self.assertEqual(overlap["matched_to_alone"]["acquire_us"]["delta"],19)
        self.assertEqual(overlap["matched_to_alone"]["logical_q4_dsp_GBps"]["drop_pct"],60)
        self.assertIsNone(overlap["matched_to_alone"]["system_ddr_GBps"])
        self.assertEqual(d["devices"]["HTP0"]["peak_fraction"],0.5)
        self.assertEqual(d["devices"]["HTP0"]["max_acquire_us"],20)
        self.assertEqual(d["devices"]["HTP0"]["cached_acquires"],2)
        self.assertEqual(d["devices"]["HTP0"]["release_requests"],2)
        self.assertEqual(d["devices"]["HTP1"]["q4_ops"],0)
        self.assertEqual(contention.check(d,report("trace")),[])

    def test_union_and_boundary(self):
        log = session() + span(6,"apm",130,250) + span(7,"voc",140,270)
        result = contention.analyze(log)
        overlaps = result["llm_overlap"]
        self.assertEqual(overlaps["any"]["us"],170)
        for mod in contention.PEERS:
            self.assertIsNone(overlaps[mod]["matched_to_alone"])
        self.assertEqual(overlaps["any"]["matched_to_alone"]["target_calls"],1)
        self.assertEqual(contention.analyze(session("all"))["llm_overlap"]["any"]["us"],0)

    def test_counter_reset_and_work_mix(self):
        log = session().replace("ddr_counters=0","ddr_counters=1")
        log = log.replace(span(1,"llm",0,100),span(1,"llm",0,100,8,300000))
        d = contention.analyze(log)
        self.assertEqual(d["modules"]["llm"]["system_ddr_samples"],1)
        self.assertEqual(d["modules"]["llm"]["system_ddr_GBps"],3)
        self.assertIsNone(d["llm_overlap"]["tts"]["matched_to_alone"])
        self.assertTrue(any("DDR" in p for p in contention.check(d,report("trace"))))

    def test_phase_and_measured_ddr(self):
        base = span(1,"llm",0,100,ddr=600000).strip()+" phase=prefill seq=1\n"
        other = span(2,"llm",100,300,ddr=900000).strip()+" phase=decode seq=1\n"
        log = session().replace(span(1,"llm",0,100),base).replace(span(2,"llm",100,300),other)
        d = contention.analyze(log)
        self.assertEqual(d["llm_phases"]["prefill"]["calls"],1)
        self.assertEqual(d["llm_phases"]["decode"]["active_us"],200)
        self.assertIsNone(d["llm_overlap"]["tts"]["matched_to_alone"])
        d = contention.analyze(log.replace("phase=prefill","phase=decode"))
        match = d["llm_overlap"]["tts"]["matched_to_alone"]
        self.assertEqual(match["system_ddr_GBps"]["drop_pct"],25)
        first = contention.analyze(log.replace("phase=prefill","ddr_us=120 phase=prefill"))
        self.assertEqual(first["llm_alone"]["system_ddr_GBps"],5)

    def test_cpu_tts_and_dual_llm_sessions(self):
        log = session().replace("llm_sessions=1 tts_session=1","llm_sessions=2 tts_session=-1")
        log = log.replace(dsp(3,1),"") + dsp(1).replace("dev=0","dev=1") + dsp(2).replace("dev=0","dev=1")
        d = contention.analyze(log)
        r = dict(report("trace"),tts_backend="cpu",sessions=2,tts_gpu_layers=0)
        self.assertFalse(contention.check(d,r))
        self.assertEqual(d["modules"]["llm"]["q4_ops"],4)
        self.assertEqual(d["modules"]["tts"]["htp_mm_ops"],0)
        self.assertIsNone(d["modules"]["tts"]["htp_mm_bytes"])

    def test_capture_failure_stops_the_service(self):
        with patch.object(sys,"argv",["phone","smoke","--contention","trace"]), \
             patch.object(phone,"check_phone"), patch.object(phone,"prepare_runtime"), \
             patch.object(phone,"start",return_value="key"),patch.object(phone,"bridge"), \
             patch.object(phone,"smoke",return_value=report("trace")), \
             patch.object(phone,"capture",side_effect=RuntimeError("fixture error")), \
             patch.object(phone,"stop") as stop, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,"fixture error"):
                phone.main()
            stop.assert_called_once_with()

    def test_device_mapping_and_incomplete_lines(self):
        log = session()+dsp(2,1)+dsp(90)+span(8,"voc",40,41).split(" end_us")[0]+"\n"
        d = contention.analyze(log)
        self.assertEqual(d["malformed_or_unmatched"],3)
        self.assertEqual(d["devices"]["HTP1"]["mm_ops"],2)
        self.assertTrue(contention.check(d,report("trace")))
        with self.assertRaisesRegex(ValueError,"多次"):
            contention.analyze(session()+session())
        d = contention.analyze(session().replace("mode=trace","mode=tts"))
        self.assertIn("错峰后"," ".join(contention.check(d,report("tts"))))

    def test_capacity_failure_without_frames(self):
        log = ("PHONE_HTP_VTCM_ALLOC session=1 requested=8388608 initial_us=300 acquire_failed\n"
               "PHONE_HTP_OP_FAIL device=HTP1 status=VTCM-TOO-SMALL\n"
               "PHONE_HTP_VTCM_FAIL device=HTP1 requested=8192 granted=4096 hvx_peak=5120\n"
               "ggml-hex: HTP1 dspcall : dsp-rsp: VTCM-TOO-SMALL\n")
        e = duplex_diag.analyze(log)["contention"]["evidence"]
        self.assertEqual(e["capacity_error_devices"],["HTP1"])
        self.assertTrue(e["allocations"][0]["failed"])
        self.assertEqual(e["allocations"][0]["initial_us"],300)
        self.assertEqual(e["scratch_evidence"][0]["needed"],5120)

    def test_ab_offline_and_config_guard(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for mode in ("trace","tts"):
                p = Path(td)/mode
                p.mkdir()
                paths.append(p)
                (p/"report.json").write_text(json.dumps(report(mode)))
                (p/"diag.json").write_text(json.dumps(duplex_diag.analyze(session(mode))))
            result = bench_contention.compare(paths)["comparisons"]["tts"]
            self.assertEqual(result["trace_vs_gated"]["us"]["ratio"],1.5)
            self.assertEqual(result["exposed_trace_vs_gated"]["us"]["ratio"],2)
            with patch.object(sys,"argv",["bench","--offline",*map(str,paths),"--out",td+"/out"]), \
                 patch.object(subprocess,"run",side_effect=AssertionError("offline")), \
                 contextlib.redirect_stdout(io.StringIO()):
                bench_contention.main()
                self.assertTrue((Path(td)/"out/comparison.json").is_file())
            (paths[1]/"report.json").write_text(json.dumps(dict(report("tts"),tts_gpu_layers=3)))
            with self.assertRaisesRegex(ValueError,"不能合并"):
                bench_contention.compare(paths)

    def test_capture_and_filter(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)
            (output/"service.log").write_text(session()+"TTS private text SECRET\n")
            run = subprocess.run
            def local(cmd,**kwargs):
                return run(["sh","-c",cmd[-1]],**kwargs)
            with patch.object(duplex_diag,"BASE",td), \
                 patch.object(duplex_diag.subprocess,"run",side_effect=local), \
                 contextlib.redirect_stdout(io.StringIO()):
                got = duplex_diag.device_log(False,None)
            self.assertNotIn("SECRET",got)
            self.assertIn("PHONE_DSP id=1",got)
            with patch.object(duplex_diag,"device_log",return_value=got),contextlib.redirect_stdout(io.StringIO()):
                phone.capture(output,None,"trace",report("trace"))
                self.assertNotIn("SECRET",(output/"diag.json").read_text())
                with self.assertRaisesRegex(RuntimeError,"不完整"):
                    phone.capture(output,None,"trace",dict(report("trace"),unassigned_batches=1))

    def test_cli_modes_and_invalid_counter(self):
        for m in contention.MODES:
            self.assertIn("OMNI_CONTENTION="+m,phone.environment(False,mode=m))
        self.assertIn("/sys/r,/sys/w",phone.environment(True,mode="voc",counters=["/sys/r","/sys/w"]))
        for mode,counters in [("bad",[]),("off",["/sys/r"]),("tts",["/sys/a","/sys/a"]),
                              ("trace",["/sys/..."]),("apm",["/sys/a;bad"]),("voc",["/data/abc"])]:
            with self.assertRaises(RuntimeError):
                phone.measurement_config(mode,counters)
        with patch.object(phone,"check_phone"),patch.object(phone,"prepare_runtime"), \
             patch.object(phone,"start",return_value="key") as start,patch.object(phone,"launch"), \
             patch.object(sys,"argv",["phone","run","--contention","all","--ddr-counter","/sys/r"]):
            phone.main()
            start.assert_called_once_with(False,"npu",99,"all",["/sys/r"])

    def test_wrapped_native(self):
        compiler = shlex.split(os.environ.get("CXX","c++"))
        with tempfile.TemporaryDirectory() as td:
            binary = td+"/native"
            command = compiler+["-std=c++17","-O1","-Wall","-Wextra","-Werror","-pthread",
                    "-I",str(ROOT/"native"),str(ROOT/"tests/contention_native.cpp"),
                    str(ROOT/"tests/contention_stubs.cpp"),"-Wl,--wrap=llama_decode",
                    "-Wl,--wrap=ggml_graph_compute","-o",binary]
            subprocess.run(command,check=True)
            proc = subprocess.run([binary,td+"/counter"],capture_output=True,text=True,timeout=15)
            self.assertEqual(proc.returncode,0,proc.stderr)
            d = contention.analyze(proc.stderr)
            self.assertEqual(d["modules"]["apm"]["cpu_mm_bytes"],12544)
            self.assertEqual(d["devices"]["HTP1"]["max_acquire_us"],11)
            self.assertEqual(d["devices"]["HTP0"]["q4_ops"],1)
            self.assertEqual(d["llm_phases"]["decode"]["calls"],1)
            self.assertEqual(d["spans"][0]["seq"],7)
            self.assertEqual(d["failed_or_empty_calls"],1)
            self.assertEqual(d["llm_overlap"]["tts"]["us"],0)
