"""Synthetic V3 replay, archived diagnostics and script-only recovery. No ADB required."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_contention import dsp, report, session, span
import bench_contention as bench
import contention
import duplex_diag
import phone


def fixture():
    """Use the reported totals. 418 calls of 141 ops each are a test hypothesis."""
    rows = ["PHONE_RESOURCE_CONFIG mode=trace llm_sessions=2 tts_session=2 ddr_counters=0\n"]
    calls = dict(llm=129, tts=418, apm=32, voc=17)
    devices = {f"HTP{i}":{"batches":0} for i in range(3)}
    seq = 0
    for mod,count in calls.items():
        for j in range(count):
            seq += 1
            prefix = {30:"进度", 80:"100"}.get(j,"") if mod == "tts" else ""
            rows.append(prefix + span(seq,mod,100*seq,100*seq+90))
            for dev,ops in ([(0,133),(1,119)] if mod=="llm" else [(2,141)] if mod=="tts" else []):
                line = dsp(seq,dev).replace("mm_ops=2",f"mm_ops={ops}")
                if dev != 2:
                    line = line.replace(f"q_ops={int(dev==0)}",f"q_ops={ops}")
                rows.append(line)
                devices[f"HTP{dev}"]["batches"] += 2
    r = dict(report("trace"),sessions=2,npu_sessions=3,tts_backend="HTP2",p95_ms=4315,
             rejected=4,frame_budget_pass=False,htp_delta=[17157,15351],tts_htp_delta=58938,
             measured_calls=calls,measured_htp=devices,measured_in_flight=0,unassigned_batches=0)
    return "".join(rows),r


def save_run(folder, mode, log=None, rep=None):
    folder.mkdir(parents=True)
    r = rep or report(mode)
    diag = duplex_diag.analyze(log or session(mode))
    diag["trace_audit"] = contention.audit(diag["contention"],r)
    bench.save(folder/"report.json",r)
    bench.save(folder/"diag.json",diag)


def old_sample(tmp):
    root = tmp/"ab-20261216-181907"
    log = session().replace(span(3,"tts",200,300),"中文"+span(3,"tts",200,300))
    damaged = "".join(line+"\n" for line in log.splitlines() if not line.startswith("中文"))
    r = dict(report("trace"),measured_calls=dict(llm=2,tts=1,apm=1,voc=1),
             measured_htp={"HTP0":{"batches":4},"HTP1":{"batches":2}},
             tts_htp_delta=2,htp_delta=[2],text="PRIVATE")
    save_run(root/"01-trace","trace",damaged,r)
    # Emulate an original V3 archive without the new audit or issues fields.
    path = root/"01-trace/diag.json"
    data = json.loads(path.read_text())
    del data["trace_audit"]
    del data["contention"]["issues"]
    bench.save(path,data)
    return root,log


class RecoveryTest(unittest.TestCase):
    def cli(self,*argv):
        with patch.object(sys,"argv",["bench",*map(str,argv)]),contextlib.redirect_stdout(io.StringIO()):
            bench.main()

    def test_sm8850_counts_and_orphans(self):
        log,r = fixture()
        damaged = "\n".join(x for x in log.splitlines() if not x.startswith(("进度","100PHONE")))
        d = contention.analyze(damaged)
        self.assertEqual(d["modules"]["tts"]["calls"],416)
        self.assertEqual(d["malformed_or_unmatched"],2)
        audit = contention.audit(d,r)
        self.assertFalse(audit["complete"])
        self.assertEqual(audit["missing_or_failed_ids"],[160,210])
        self.assertEqual(sum(x["mm_ops"] for x in audit["dsp_without_valid_span"]),282)
        recovered, audit = bench.reparse(d,log,r)
        self.assertTrue(audit["complete"])
        self.assertEqual(recovered["modules"]["tts"]["calls"],418)
        self.assertEqual(recovered["devices"]["HTP2"]["mm_ops"],58938)
        self.assertFalse(r["frame_budget_pass"])

    def test_inline_records_ansi_no_private_text(self):
        raw = session().replace("\nPHONE_DSP","PHONE_DSP").replace("\nPHONE_SPAN","PHONE_SPAN")
        raw = "private123"+raw.replace("mod=tts","\x1b[32mmod=tts\x1b[0m")
        d = contention.analyze(raw)
        self.assertEqual(contention.check(d,report("trace")),[])
        self.assertEqual(d["modules"]["llm"]["calls"],2)
        filtered = contention.event_log(raw)
        self.assertNotIn("private",filtered)
        self.assertEqual(contention.analyze(filtered)["devices"],d["devices"])

    def test_malformed_cannot_steal_next_id(self):
        d=contention.analyze("PHONE_SPAN id=6 mod=tts tokens=bad "+session())
        self.assertEqual(d["issues"][0]["id"],6)
        self.assertEqual(d["issues"][0]["reason"],"missing_fields")
        self.assertFalse(contention.audit(d,report("trace"))["complete"])
        self.assertFalse(contention.audit(contention.analyze(session()),dict(report("trace"),tts_htp_delta=99))["complete"])
        self.assertFalse(contention.audit(contention.analyze(session()),dict(report("trace"),unassigned_batches=1))["complete"])
        changed = dict(report("trace"),measured_htp={"HTP1":{"batches":2,"acquire_us":999}})
        self.assertIn("acquire_us"," ".join(contention.check(contention.analyze(session()),changed)))

    def test_resume_uses_saved_trace_without_adb_or_new_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            t=Path(td)
            root=t/"prior"
            log,r=fixture()
            raw=t/"service.log"
            raw.write_text(log)
            damaged="\n".join(x for x in log.splitlines() if not x.startswith(("进度","100PHONE")))
            save_run(root/"01-trace","trace",damaged,r)
            with patch.object(duplex_diag,"device_log",side_effect=AssertionError("no ADB")):
                self.cli("--offline",root/"01-trace","--trace-log",raw,"--out",t/"fixed")
            restored,diag=bench.read_run(t/"fixed/01-trace")
            self.assertEqual(restored["tts_htp_delta"],58938)
            self.assertTrue(diag["trace_audit"]["complete"])
            self.assertEqual(diag["trace_audit"]["valid_calls"],596)
            self.assertFalse(restored["frame_budget_pass"])

    def test_successful_retry_keeps_both_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"new"
            def launch(cmd,**kwargs):
                folder=Path(cmd[-1])
                mode=cmd[cmd.index("--contention")+1]
                if folder.name=="01-trace":
                    save_run(folder,mode,session(mode)+dsp(90))
                    raise subprocess.CalledProcessError(phone.TRACE_INCOMPLETE,cmd)
                save_run(folder,mode)
            with patch.object(subprocess,"run",side_effect=launch):
                self.cli("--out",out,"--modes","tts")
            result=json.loads((out/"comparison.json").read_text())
            self.assertTrue(result["complete"])
            self.assertEqual(result["excluded"][0]["folder"],"01-trace")
            self.assertEqual([r["folder"] for r in result["runs"]],["01-trace-retry1","01-tts"])
            self.assertTrue((out/"01-trace/diag.json").is_file())

    def test_offline_read_only_and_identity(self):
        with tempfile.TemporaryDirectory() as td,patch.object(subprocess,"run",side_effect=AssertionError("no ADB")):
            t=Path(td)
            root,log = old_sample(t)
            old = root/"01-trace"
            original = (old/"diag.json").read_bytes()
            with self.assertRaisesRegex(ValueError,"同一轮"):
                self.cli("--offline",old,"--out",t/"audit")
            self.assertEqual(json.loads((t/"audit/audit.json").read_text())["missing_or_failed_ids"],[3])
            f=t/"service.log"
            f.write_text(log.replace("start_us=0 ","start_us=1 "))
            with self.assertRaisesRegex(ValueError,"时间戳"):
                self.cli("--offline",old,"--trace-log",f,"--out",t/"wrong")
            f.write_text(log)
            self.cli("--offline",old,"--trace-log",f,"--out",t/"offline")
            self.assertTrue(json.loads((t/"offline/audit.json").read_text())["complete"])
            self.assertNotIn("PRIVATE",(t/"offline/01-trace/report.json").read_text())
            self.assertEqual((old/"diag.json").read_bytes(),original)
            self.assertIn("PRIVATE",(old/"report.json").read_text())

    def test_resume_reads_old_log_before_launch(self):
        with tempfile.TemporaryDirectory() as td:
            t=Path(td)
            root,log = old_sample(t)
            order=[]
            def get_log(*_):
                order.append("read")
                return log
            def launch(cmd,**kwargs):
                mode=cmd[cmd.index("--contention")+1]
                order.append(mode)
                save_run(Path(cmd[-1]),mode)
            with patch.object(duplex_diag,"device_log",side_effect=get_log),patch.object(subprocess,"run",side_effect=launch):
                self.cli("--resume",root,"--single","--out",t/"new")
            self.assertEqual(order,["read","tts","apm","voc","all"])
            result=json.loads((t/"new/comparison.json").read_text())
            self.assertTrue(result["complete"])
            self.assertEqual(len(result["comparisons"]),4)
            self.assertTrue((t/"new/01-trace/events.log").is_file())

    def test_bad_trace_retried_and_rejected_if_still_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            t=Path(td)
            order=[]
            def launch(cmd,**kwargs):
                mode=cmd[cmd.index("--contention")+1]
                order.append(mode)
                if mode=="tts":
                    save_run(Path(cmd[-1]),mode,session(mode)+dsp(90))
                    raise subprocess.CalledProcessError(phone.TRACE_INCOMPLETE,cmd)
                save_run(Path(cmd[-1]),mode)
            with patch.object(subprocess,"run",side_effect=launch):
                with self.assertRaisesRegex(ValueError,"部分对照"):
                    self.cli("--out",t/"new")
            self.assertEqual(order,["trace","tts","tts","apm","voc","all"])
            result=json.loads((t/"new/comparison.json").read_text())
            self.assertFalse(result["complete"])
            self.assertEqual(result["missing"],["01-tts"])
            self.assertNotIn("tts",result["comparisons"])
            self.assertEqual(len(result["excluded"]),2)

    def test_true_failure_stops(self):
        with tempfile.TemporaryDirectory() as td,patch.object(subprocess,"run",side_effect=subprocess.CalledProcessError(1,"smoke")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                self.cli("--out",Path(td)/"new")
            self.assertEqual(run.call_count,1)

    def test_capture_snapshot_retry(self):
        with tempfile.TemporaryDirectory() as td,patch.object(phone.time,"sleep"),contextlib.redirect_stdout(io.StringIO()):
            out=Path(td)
            with patch.object(duplex_diag,"device_log",side_effect=[session()+dsp(40),session()]) as read:
                phone.capture(out,None,"trace",report("trace"))
                self.assertEqual(read.call_count,2)
                self.assertTrue(json.loads((out/"diag.json").read_text())["trace_audit"]["complete"])
                self.assertTrue((out/"events.log").is_file())
