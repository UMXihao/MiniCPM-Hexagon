"""Offline checks. No USB connection or network downloads are used here."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import phone


class PhoneTests(unittest.TestCase):
    def test_bundle(self):
        native = ROOT/"prebuilt/omni-phone"
        if not native.is_file() or phone.BUILD_MARKER not in native.read_bytes():
            self.skipTest("source package: the TTS NPU Android binary has not been built here")
        phone.check_dist()
        for file,machine,elfclass in (("omni-phone",183,2),("libggml-htp-v81.so",164,1)):
            data=(ROOT/"prebuilt"/file).read_bytes()
            self.assertEqual(data[:4],b"\x7fELF")
            self.assertEqual(data[4],elfclass)
            self.assertEqual(struct.unpack_from("<H",data,18)[0],machine)
            if elfclass==1:
                self.assertEqual(struct.unpack_from("<I",data,36)[0]&255,0x81)
                self.assertIn(phone.DSP_BUILD_MARKER,data)
            else:
                self.assertIn(b"libcdsprpc.so",data)
                self.assertIn(b"GGML_HEXAGON_PROFILE",data)
                self.assertIn(phone.BUILD_MARKER,data)
                self.assertNotIn(b"TEST \xc2\xb7 PCM",data)

    def test_audio_assets(self):
        for name in ["duplex-test.wav","ref.wav"]:
            with wave.open(str(ROOT/"assets"/name)) as wav:
                self.assertEqual(wav.getparams()[:3],(1,2,16000))
                if name.startswith("duplex"): self.assertEqual(wav.getnframes(),36*16000)

    def test_start_modes(self):
        for single in [True,False]:
            for tts in ("cpu", "npu"):
                with self.subTest(single=single, tts=tts):
                    n=1 if single else 2
                    npu_sessions=n+(tts=="npu")
                    device=f"HTP{n}" if tts=="npu" else "cpu"
                    layers=99 if tts=="npu" else 0
                    state={"ready":True,"sessions":n,"htp0":4,"htp1":0 if single else 5,"backend":"test","contention_mode":"off",
                           "build":phone.BUILD_MARKER.decode("ascii"),
                           "npu_sessions":npu_sessions,"tts_backend":device,"tts_gpu_layers":layers,
                           "tts_htp_ops":0,"tts_htp_us":0,"tts_npu_verified":False}
                    with patch.object(phone,"shell") as shell, patch.object(phone,"running",return_value=None), \
                         patch.object(phone,"adb"),patch.object(phone,"bridge"),patch.object(phone.time,"sleep"), \
                         patch.object(phone,"state",return_value=state),patch.object(phone,"check_deployed"), \
                         contextlib.redirect_stdout(io.StringIO()):
                        # Loading need not execute TTS. Its counter may legitimately still be zero.
                        self.assertRegex(phone.start(single,tts),r"^[a-f0-9]{48}$")
                        script=shell.call_args.args[0]
                        for var in [f"GGML_HEXAGON_NDEV={npu_sessions}",f"OMNI_LLM_NDEV={n}",
                                    f"OMNI_TTS_DEVICE={device}",f"OMNI_TTS_GPU_LAYERS={layers}",
                                    "OMNI_VOC_DEVICE=cpu","GGML_HEXAGON_PROFILE=1","GGML_HEXAGON_OPSTAGE=3",
                                    "ADSP_LIBRARY_PATH","cd runtime","nohup ../omni-phone --serve",
                                    ">../service.log","echo $! >../service.pid"]:
                            self.assertIn(var,script)
                        state["htp0"]=0
                        with self.assertRaisesRegex(RuntimeError,"未验证"):
                            phone.start(single,tts)

    def test_start_rejects_old_or_mismatched_service(self):
        old={"ready":True,"sessions":2,"htp0":4,"htp1":5,"backend":"test"}
        cpu=dict(old,npu_sessions=2,tts_backend="cpu",tts_gpu_layers=0,
                 tts_htp_ops=0,tts_htp_us=0,tts_npu_verified=False,build=phone.BUILD_MARKER.decode("ascii"))
        legacy=dict(cpu,build="PHONE_TTS_NPU_V1")
        wrong=dict(cpu,build=phone.BUILD_MARKER.decode("ascii")+"_unverified")
        for state,message in ((old,"旧版"),(legacy,"旧版"),(wrong,"不匹配"),(cpu,"不一致")):
            with patch.object(phone,"shell"),patch.object(phone,"running",return_value=None), \
                 patch.object(phone,"adb"),patch.object(phone,"bridge"),patch.object(phone.time,"sleep"), \
                 patch.object(phone,"state",return_value=state),patch.object(phone,"check_deployed"), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,message):
                    phone.start(False)

    def make_dist(self, root, legacy=False, legacy_dsp=False):
        """Synthetic deployment fixture; these bytes are never claimed to be compiled programs."""
        dist=root/"dist"
        for name in phone.FILES:
            dst=dist/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            if name.startswith("prebuilt/"):
                data=b"synthetic offline deployment fixture\n"
                if name.endswith("omni-phone") and not legacy:
                    data+=phone.BUILD_MARKER
                if name.endswith("libggml-htp-v81.so") and not legacy_dsp:
                    data+=phone.DSP_BUILD_MARKER
                dst.write_bytes(data)
            else:
                shutil.copyfile(ROOT/name,dst)
        sums=[]
        for name in ("omni-phone","libggml-htp-v81.so"):
            sha=hashlib.sha256((dist/"prebuilt"/name).read_bytes()).hexdigest()
            sums.append(f"{sha}  {name}\n")
        (dist/"prebuilt/SHA256SUMS").write_text("".join(sums))
        return dist

    def test_dist_rejects_legacy_binary_even_with_valid_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            dist=self.make_dist(Path(directory),legacy=True)
            with patch.object(phone,"ROOT",dist):
                with self.assertRaisesRegex(RuntimeError,"旧版.*重新编译"):
                    phone.check_dist()

    def test_dist_rejects_missing_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            dist=self.make_dist(Path(directory))
            (dist/"prebuilt/omni-phone").unlink()
            with patch.object(phone,"ROOT",dist):
                with self.assertRaisesRegex(RuntimeError,"重新编译"):
                    phone.check_dist()

    def test_dist_rejects_legacy_dsp_even_with_valid_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            dist=self.make_dist(Path(directory),legacy_dsp=True)
            with patch.object(phone,"ROOT",dist):
                with self.assertRaisesRegex(RuntimeError,"旧版 DSP.*重新编译"):
                    phone.check_dist()

    def test_offline_layout(self):
        self.assertEqual(phone.MODEL_DIR,"/data/local/tmp/models/MiniCPM-o-4_5-gguf")
        expected=json.loads((ROOT/"models.json").read_text())["files"]
        self.assertCountEqual(phone.MODEL_FILES,expected)
        self.assertEqual(len(phone.MODEL_FILES),9)
        self.assertFalse(any(name.startswith("vision/") for name in phone.MODEL_FILES))

    @contextlib.contextmanager
    def device(self):
        if not shutil.which("sh"):
            self.skipTest("local shell needed to emulate adb shell")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            dist=self.make_dist(root)
            base=root/"app"
            weights=root/"phone's models"
            for name in phone.MODEL_FILES:
                file=weights/name
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(b"GGUF"+bytes(20))
            sent=[]
            def adb(op,*args,**kwargs):
                if op=="shell":
                    if args[0].endswith("./omni-phone --probe"):
                        return ("PROBE_OK HTP0 Q4_0 test\nPROBE_OK HTP1 Q4_0 test\n"
                                "PROBE_OK HTP0 VTCM_V3 test\nPROBE_OK HTP1 VTCM_V3 test\nPROBE_OK HTP2 VTCM_V3 test\n"
                                "PROBE_OK HTP1 F16 test\nPROBE_OK HTP2 F16 test\n"
                                "PROBE_OK HTP0 F16_DDR_STRIDED test\n"
                                "PROBE_OK HTP1 F16_DDR_STRIDED test\n"
                                "PROBE_OK HTP2 F16_DDR_STRIDED test")
                    return subprocess.run(["sh","-c",args[0]],text=True,capture_output=True,
                                          check=True).stdout.strip()
                if op=="push":
                    src,dest=args
                    self.assertFalse(str(src).endswith(".gguf"))
                    self.assertFalse(str(dest).endswith(".gguf"))
                    sent.append(str(src))
                    shutil.copyfile(src,dest)
                    return ""
                raise AssertionError(op)
            with patch.object(phone,"BASE",str(base)),patch.object(phone,"MODEL_DIR",str(weights)), \
                 patch.object(phone,"ROOT",dist), \
                 patch.object(phone,"adb",side_effect=adb),patch.object(phone,"check_phone"), \
                 contextlib.redirect_stdout(io.StringIO()):
                yield base,weights,sent

    def cli(self,*args):
        with patch.object(sys,"argv",["phone.py",*args]):
            phone.main()

    def test_install_twice_with_existing_models(self):
        with self.device() as (base,weights,sent):
            (base/"models").mkdir(parents=True)
            keep=base/"models/keep"
            keep.write_bytes(b"old data")
            vision=weights/"vision/MiniCPM-o-4_5-vision-F16.gguf"
            vision.parent.mkdir()
            vision.write_bytes(b"ignored")
            for _ in range(2):
                self.cli("install")
                self.assertTrue((base/"runtime/models").is_symlink())
                self.assertTrue((base/"runtime/models").samefile(weights))
                self.assertTrue((base/"runtime/assets/ref.wav").samefile(base/"assets/ref.wav"))
                self.assertTrue((base/"runtime/web/index.html").samefile(base/"web/index.html"))
                self.assertEqual(keep.read_bytes(),b"old data")
                self.assertEqual(vision.read_bytes(),b"ignored")
                self.assertEqual(len(list(weights.rglob("*.gguf"))),10)
            self.assertCountEqual(sent,[str(phone.ROOT/name) for name in phone.FILES]*2)

    def test_deployed_hashes_reject_stale_host_or_dsp(self):
        with self.device() as (base,weights,sent):
            self.cli("install")
            phone.check_deployed()
            for name in ("omni-phone","lib/libggml-htp-v81.so"):
                file=base/name
                original=file.read_bytes()
                file.write_bytes(original+b"stale")
                with self.assertRaisesRegex(RuntimeError,"SHA256.*不一致"):
                    phone.check_deployed()
                file.write_bytes(original)
            (base/"lib/libggml-htp-v81.so").unlink()
            with self.assertRaisesRegex(RuntimeError,"无法验证"):
                phone.check_deployed()

    def test_stale_deployment_fails_before_start_or_probe(self):
        with patch.object(phone,"running",return_value=None),patch.object(phone,"shell",return_value="") as shell, \
             patch.object(phone,"check_deployed",side_effect=RuntimeError("SHA256 不一致")), \
             patch.object(phone,"adb") as adb:
            with self.assertRaisesRegex(RuntimeError,"SHA256"):
                phone.start(False)
            adb.assert_not_called()
            self.assertFalse(any("service.log" in call.args[0] for call in shell.call_args_list))
            with self.assertRaisesRegex(RuntimeError,"SHA256"):
                phone.probe(False,deployed=True)
            adb.assert_not_called()

    def test_full_logs_without_build_or_running_service(self):
        with self.device() as (base,weights,sent):
            base.mkdir()
            record="PHONE_TTS_CONFIG build=startup\n"+"frame\n"*100+"VTCM-TOO-SMALL\n"
            (base/"service.log").write_text(record)
            with patch.object(phone,"ROOT",base/"missing-build"), \
                 patch.object(phone,"check_dist",side_effect=AssertionError("read-only logs must not check build")), \
                 patch.object(phone,"running",side_effect=AssertionError("crash logs must not require a live PID")):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.cli("logs","--full")
                self.assertEqual(output.getvalue(),record)
                with contextlib.redirect_stdout(io.StringIO()) as tail:
                    self.cli("logs")
                self.assertNotIn("startup",tail.getvalue())
                self.assertIn("VTCM-TOO-SMALL",tail.getvalue())
            self.assertEqual((base/"service.log").read_text(),record)
            self.assertEqual(sent,[])

    def test_missing_or_invalid_files_abort_before_push(self):
        with self.device() as (base,weights,sent):
            (weights/phone.MODEL_FILES[0]).unlink()
            (weights/phone.MODEL_FILES[1]).write_bytes(b"")
            (weights/phone.MODEL_FILES[2]).write_bytes(b"html")
            with self.assertRaises(RuntimeError) as e:
                self.cli("quickstart")
            for name in phone.MODEL_FILES[:3]:
                self.assertIn(str(weights/name),str(e.exception))
            self.assertEqual(sent,[])
            self.assertFalse(base.exists())

    def test_real_runtime_directory_is_preserved(self):
        with self.device() as (base,weights,sent):
            target=base/"runtime/models"
            target.mkdir(parents=True)
            with self.assertRaises(subprocess.CalledProcessError):
                self.cli("install")
            self.assertTrue(target.is_dir())
            self.assertFalse(target.is_symlink())
            self.assertEqual(list(target.iterdir()),[])
            self.assertEqual(sent,[])

    def test_quickstart_then_run_and_smoke(self):
        with self.device() as (base,weights,sent),patch.object(phone,"start",return_value="key"), \
             patch.object(phone,"launch") as launch,patch.object(phone,"bridge"), \
             patch.object(phone,"smoke") as smoke,patch.object(phone,"stop") as stop:
            self.cli("quickstart")
            self.assertCountEqual(sent,[str(phone.ROOT/name) for name in phone.FILES])
            (base/"session.key").write_bytes(b"key")
            self.assertEqual((base/"runtime/session.key").read_bytes(),b"key")
            sent.clear()
            for action in ("run","smoke"):
                (base/"runtime/models").unlink()
                self.cli(action)
                self.assertTrue((base/"runtime/models").samefile(weights))
            self.assertEqual(sent,[])
            self.assertEqual(launch.call_count,2)
            smoke.assert_called_once()
            stop.assert_called_once()

    def test_change_device_directory(self):
        with self.device() as (base,weights,sent):
            self.cli("install")
            other=weights.parent/"other"
            shutil.copytree(weights,other)
            self.cli("install","--device-model-dir",str(other))
            self.assertTrue((base/"runtime/models").samefile(other))
            self.assertEqual(len(list(weights.rglob("*.gguf"))),9)
            self.assertFalse((weights/"other").exists())
            with self.assertRaisesRegex(RuntimeError,"绝对路径"):
                self.cli("install","--dir","relative")
            self.assertTrue((base/"runtime/models").samefile(other))

    def test_probe_requires_requested_sessions(self):
        ok="PROBE_OK HTP0 Q4_0 4096x128 max_relative_error=0.01\nPROBE_OK HTP0 VTCM_V3 test"
        ddr="PROBE_OK HTP0 F16_DDR_STRIDED K=64 N=5 M=2 heads=2:4 batches=2 max_relative_error=0.001"
        with patch.object(phone,"running",return_value=None),patch.object(phone,"shell"), \
             patch.object(phone,"check_deployed"),patch.object(phone,"adb",return_value=ok+"\n"+ddr) as adb, \
             contextlib.redirect_stdout(io.StringIO()):
            phone.probe(True,deployed=True,tts_backend="cpu")
            with self.assertRaisesRegex(RuntimeError,"HTP1"):
                phone.probe(False,deployed=True,tts_backend="cpu")
            adb.return_value+="\n"+ok.replace("HTP0","HTP1")+"\n"+ddr.replace("HTP0","HTP1")
            phone.probe(False,deployed=True,tts_backend="cpu")
            # LLM Q4 counters are insufficient proof that the F16 TTS session works.
            with self.assertRaisesRegex(RuntimeError,"HTP2.*F16"):
                phone.probe(False,deployed=True)
            adb.return_value+="\nPROBE_OK HTP2 F16 768x128 max_relative_error=0.0"
            with self.assertRaisesRegex(RuntimeError,"HTP2.*F16_DDR_STRIDED"):
                phone.probe(False,deployed=True)
            adb.return_value+="\n"+ddr.replace("HTP0","HTP2")
            with self.assertRaisesRegex(RuntimeError,"HTP2.*VTCM_V3"):
                phone.probe(False,deployed=True)
            adb.return_value+="\nPROBE_OK HTP2 VTCM_V3 test"
            phone.probe(False,deployed=True)
            complete=adb.return_value
            for i in range(3):
                adb.return_value=complete.replace(ddr.replace("HTP0",f"HTP{i}"),"")
                with self.assertRaisesRegex(RuntimeError,f"HTP{i}.*F16_DDR_STRIDED"):
                    phone.probe(False,deployed=True)
            adb.return_value=(ok+"\nPROBE_OK HTP1 F16 768x128 max_relative_error=0.0\n"+
                              ddr+"\n"+ddr.replace("HTP0","HTP1")+"\nPROBE_OK HTP1 VTCM_V3 test")
            phone.probe(True,deployed=True)

    def test_cli_tts_selection_and_layers(self):
        with patch.object(phone,"check_phone"),patch.object(phone,"prepare_runtime"), \
             patch.object(phone,"start",return_value="key") as start,patch.object(phone,"launch"):
            self.cli("run","--tts-backend","cpu")
            start.assert_called_with(False,"cpu",99,"off",[])
            self.cli("run","--single","--tts-gpu-layers","8")
            start.assert_called_with(True,"npu",8,"off",[])
        for value in ("0","-1","2147483648"):
            with patch.object(phone,"check_phone") as check,contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    self.cli("run","--tts-gpu-layers",value)
                self.assertEqual(e.exception.code,2)
                check.assert_not_called()

    def test_wrong_chip(self):
        with patch.object(phone.shutil,"which",return_value="adb"),patch.object(phone,"adb",return_value="device"), \
             patch.object(phone,"shell",side_effect=["arm64-v8a","36","SM8750","sun"]),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,"SM8850"): phone.check_phone()

    def test_bridge_cleanup_on_exception(self):
        with patch.object(phone,"adb",return_value="21134") as adb:
            with self.assertRaisesRegex(RuntimeError,"example"):
                with phone.bridge("k"):
                    raise RuntimeError("example")
            adb.assert_called_with("forward","--remove","tcp:21134")

    def test_synthetic_report(self):
        # LLM activity and PCM output must not hide a TTS CPU fallback.
        for tts_device,delta,tts_delta in [("cpu",0,0),("cpu",321,0),("HTP2",321,0),("HTP2",321,37)]:
            expected_pass=bool(delta and (tts_device=="cpu" or tts_delta))
            start={"ready":True,"pending":0,"frame":0,"sessions":2,"htp0":100,"htp1":100,
                   "build":phone.BUILD_MARKER.decode("ascii"),
                   "speaks":0,"p95_ms":480,"output_drops":0,"error":"",
                   "npu_sessions":2 if tts_device=="cpu" else 3,"tts_backend":tts_device,
                   "tts_gpu_layers":0 if tts_device=="cpu" else 99,"tts_htp_ops":0,"tts_htp_us":0,
                   "tts_npu_verified":False}
            got=[]
            class Clock:
                def __init__(self): self.t=0
                def monotonic(self): self.t+=1;return self.t
                def sleep(self,t): self.t+=t
            def http(path,b=None):
                if path=="/state":return 200,json.dumps(start).encode()
                if path=="/frame":
                    start["htp0"]+=delta
                    start["htp1"]+=delta
                    start["tts_htp_ops"]+=tts_delta
                    start["tts_npu_verified"]=start["tts_htp_ops"]>0
                    start["speaks"]+=1
                    got.append(len(b))
                    start["frame"]+=1
                    return 202,b""
                raise AssertionError(path)
            class Pull:
                def __init__(self,target,**kw): self.target=target
                def start(self):
                    cells=dict(zip(self.target.__code__.co_freevars,self.target.__closure__))
                    cells["events"].cell_contents.append(.5)
                    cells["chunks"].cell_contents.append(b"\x01\x00"*24000)
                def join(self,*_): pass
            with tempfile.TemporaryDirectory() as name, patch.object(phone,"time",Clock()), \
                 patch.object(phone.threading,"Thread",Pull), contextlib.redirect_stdout(io.StringIO()):
                if expected_pass: phone.smoke(http,Path(name))
                else:
                    with self.assertRaisesRegex(RuntimeError,"未通过"): phone.smoke(http,Path(name))
                self.assertEqual(got,[32000]*36)
                report=json.loads((Path(name)/"report.json").read_text())
                self.assertEqual(report["functional_pass"],expected_pass)
                self.assertEqual(report["tts_backend"],tts_device)
                self.assertEqual(report["tts_htp_delta"],36*tts_delta)
                self.assertEqual(report["tts_npu_execution_pass"],bool(tts_delta) if tts_device!="cpu" else None)
                with wave.open(str(Path(name)/"answer.wav")) as wav:
                    self.assertEqual(wav.getparams()[:4],(1,2,24000,24000))
