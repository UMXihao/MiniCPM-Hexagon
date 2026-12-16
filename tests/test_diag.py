"""No phone needed. Synthetic records exercise both existing and diagnostic logs."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import duplex_diag as diag

ORIGINAL = """PHONE_READY ndev=2 htp=133,119
10:01:02.003 [prof] encoder index=2 VPM=0.0ms APM=245.1ms wall=245.3ms parallel_savings=0.0ms
10:01:02.004 [prof] encoder index=1 VPM=0.0ms APM=321.1ms wall=321.1ms parallel_savings=0.0ms
10:01:02.005 [prof] llm prefill (fused) n_past=35->46 tokens=11 ms=382.3
Duplex decode: force_listen 1/3, emit __IS_LISTEN__
PHONE_FRAME seq=1 speak=0 ms=910.4 queued=0 pcm=0 htp=532,476
TTS private text SENTINEL_76487
10:01:02.006 [prof] llm prefill n_past=48->59 tokens=11 ms=399.1
PHONE_FRAME seq=2 speak=0 ms=932.8 queued=0 pcm=0 htp=931,833
PHONE_FRAME seq=3 speak=0 ms=1283.6 queued=1 pcm=0 htp=1330,1190
10:01:04.000 [prof] llm decode n_past=92->98 tokens=6 ms=1454.5 listen=0
PHONE_FRAME seq=4 speak=1 ms=2457.3 queued=2 pcm=0 htp=2261,2023
10:01:08.000 [prof] llm decode n_past=109->111 tokens=2 ms=405.0 listen=1
PHONE_FRAME seq=5 speak=0 ms=2222.0 queued=0 pcm=1 htp=2660,2380
"""
DETAIL = """PHONE_COST seq=3 at=5300.000 before=0.000 worker=1283.000 kv=90 mm_us=1000000 small=2520
PHONE_COST seq=4 at=7300.000 before=457.000 worker=1999.900 kv=98 mm_us=1830000 small=4284
PHONE_REJECT at=6550.000 dropped=1
PHONE_STAGE seq=4 pre=500.000 dec=1454.500 tts_wait=685.250
PHONE_ENCODER seq=4 apm=323.345
PHONE_VOC ms=100.000 samples=0 wait=20.000
PHONE_VOC ms=600.000 samples=24000 wait=20.000
VmRSS:   654321 kB
Thermal Status: 2
"""
CRASH = """PHONE_TTS_CONFIG build=PHONE_TTS_NPU_V2_VTCM device=HTP2 gpu_layers=99 llm_sessions=2 total_sessions=3 token2wav=cpu
PHONE_BUILD host=PHONE_TTS_NPU_V2_VTCM
ggml-hex: HTP1 new session : session-id 1 domain-id 3
PHONE_HTP_VTCM_V2 session 1 started: n-hvx 4 vtcm-size 8388608
PHONE_HTP_VTCM_ALLOC session=1 requested=8388608 granted=8388608 rctx=1
load_tensors: HTP1 model buffer size = 123.00 MiB
llama_context: HTP2 compute buffer size = 42.00 MiB
PHONE_HTP_OP_FAIL device=HTP1 batch=4 index=3 status=VTCM-TOO-SMALL op=MUL_MAT dims=128,128,1,1
HTP_MATMUL_VTCM path=hvx needed=9437184 have=8388608 threads=4
HTP_MATMUL_TENSOR tensor=src0 ne=64,5,2,2 nb=2,128,640,1280
HTP_MATMUL_LAYOUT path=ddr unsupported_layout=1
ggml-hex: HTP1 dspcall : dsp-rsp: VTCM-TOO-SMALL
TTS private text SENTINEL_CRASH
"""

class ProfileTest(unittest.TestCase):
    def test_legacy(self):
        d=diag.analyze(ORIGINAL)
        self.assertEqual(d['groups']['all']['total_ms']['p95'],2457.3)
        self.assertEqual(d['groups']['listen_after_3']['total_ms']['n'],1)
        self.assertEqual(d['frames'][0]['q4_ops'],756)
        self.assertEqual(d['frames'][1]['apm_ms'],245.1)
        self.assertEqual(d['profiler']['prefill_fused']['mean'],0.5)
        self.assertEqual(d['profiler']['speak_decode_ms']['n'],1)
        self.assertNotIn('tts_wait_ms',d['groups']['speak'])
        self.assertNotIn('SENTINEL',json.dumps(d))
        with contextlib.redirect_stdout(io.StringIO()):
            diag.show(d)

    def test_diag(self):
        d=diag.analyze(ORIGINAL+DETAIL)
        r=d['frames'][3]
        self.assertEqual(r['decode_other_ms'],769.25)
        self.assertEqual(r['worker_other_ms'],45.4)
        self.assertEqual(r['busy_interval_ms'],2000.0)
        self.assertEqual(r['q4_dsp_ms'],830)
        self.assertEqual(d['q4_short_fraction'],1.0)
        self.assertEqual(d['voc_rtf'],.7)
        self.assertEqual(d['device_snapshot']['VmRSS_kB'],654321)
        self.assertEqual(d['rejections'][0]['dropped'],1)
        with contextlib.redirect_stdout(io.StringIO()):
            diag.show(d)

    def test_partial(self):
        with self.assertRaises(ValueError):
            diag.analyze("PHONE_FRAME seq=1 speak=1")
        with self.assertRaises(ValueError):
            diag.analyze(ORIGINAL+ORIGINAL)
        self.assertNotIn('q4_ops',diag.analyze(ORIGINAL.splitlines()[-1])['frames'][0])

    def test_crash_without_completed_frames(self):
        d=diag.analyze(CRASH)
        self.assertEqual(d['frames'],[])
        self.assertEqual(d['groups']['all'],{})
        self.assertEqual(len(d['diagnostics']),12)
        report=json.dumps(d)
        for marker in ('PHONE_TTS_NPU_V2_VTCM','PHONE_HTP_VTCM_ALLOC','PHONE_HTP_OP_FAIL',
                       'VTCM-TOO-SMALL','model buffer size','compute buffer size',
                       'HTP_MATMUL_VTCM path=hvx needed=9437184 have=8388608 threads=4',
                       'HTP_MATMUL_TENSOR tensor=src0 ne=64,5,2,2 nb=2,128,640,1280',
                       'HTP_MATMUL_LAYOUT path=ddr unsupported_layout=1'):
            self.assertIn(marker,report)
        self.assertNotIn('SENTINEL',report)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            diag.show(d)
        self.assertIn('没有可报告的完整帧性能样本',output.getvalue())
        self.assertIn('VTCM-TOO-SMALL',output.getvalue())

    def test_diagnostics_preserve_completed_frame_metrics(self):
        d=diag.analyze(CRASH+ORIGINAL+DETAIL)
        self.assertEqual(d['groups']['all']['total_ms']['p95'],2457.3)
        self.assertEqual(d['frames'][3]['decode_other_ms'],769.25)
        self.assertIn('PHONE_HTP_OP_FAIL',"\n".join(d['diagnostics']))
        self.assertNotIn('SENTINEL',json.dumps(d))

    def test_readonly(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)/"service"
            original=subprocess.run
            def local(args,**kw):
                self.assertEqual(args[:4],['adb','-s','TEST','shell'])
                return original(['sh','-c',args[4]],**kw)
            import shutil
            if not shutil.which('sh') or not shutil.which('grep'): self.skipTest("local shell required")
            for suffix in ['','-diag']:
                d=Path(str(base)+suffix)
                d.mkdir()
                (d/'service.log').write_text(ORIGINAL+DETAIL+CRASH,encoding='utf-8')
                with patch.object(diag,"BASE",str(base)),patch.dict(diag.os.environ,{'ADB':'adb'}), \
                     patch.object(diag.subprocess,'run',side_effect=local):
                    got=diag.device_log(bool(suffix),'TEST')
                    self.assertEqual(len(diag.analyze(got)['frames']),5)
                    self.assertNotIn("SENTINEL",got)
                    self.assertIn('[prof] llm',got)
                    self.assertIn('PHONE_TTS_CONFIG',got)
                    self.assertIn('PHONE_HTP_OP_FAIL',got)
                    self.assertIn('VTCM-TOO-SMALL',got)
                    self.assertIn('model buffer size',got)
                    self.assertIn('HTP_MATMUL_VTCM path=hvx needed=9437184 have=8388608 threads=4',got)
                    self.assertIn('HTP_MATMUL_TENSOR tensor=src0 ne=64,5,2,2 nb=2,128,640,1280',got)
                    self.assertIn('HTP_MATMUL_LAYOUT path=ddr unsupported_layout=1',got)
                    self.assertEqual((d/'service.log').read_text(),ORIGINAL+DETAIL+CRASH)
