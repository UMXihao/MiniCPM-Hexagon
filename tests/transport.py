"""Exercise the local protocol against the test-only server and the host missing-model case."""
import contextlib
import http.client
import json
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
PORT=8765


@contextlib.contextmanager
def service(exe):
    with tempfile.TemporaryDirectory() as d:
        key=secrets.token_hex(24)
        (Path(d)/"web").symlink_to(ROOT/"web",target_is_directory=True)
        (Path(d)/"session.key").write_text(key,encoding="ascii")
        def request(path,body=None,headers=None):
            c=http.client.HTTPConnection("127.0.0.1",PORT,timeout=3)
            try:
                h={"X-Session":key,"Content-Type":"application/octet-stream"}
                if headers: h.update(headers)
                c.request("GET" if body is None else "POST",path,body=body,headers=h)
                r=c.getresponse()
                return r.status,r.read(),r.getheader("X-Epoch")
            finally:
                c.close()
        p=subprocess.Popen([str(exe.resolve()),"--serve"],cwd=d)
        try:
            for _ in range(100):
                if p.poll() is not None: raise RuntimeError("Failed to start on 127.0.0.1")
                try:
                    code,raw,_=request("/state")
                    assert code==200
                    s=json.loads(raw)
                    if s["ready"] or s["error"]: break
                except OSError: pass
                time.sleep(.05)
            else: raise TimeoutError("No readiness state")
            yield request
        finally:
            p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise


def main():
    bindir=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"build/host/bin"
    with service(bindir/"omni-phone") as req:
        s=json.loads(req("/state")[1])
        assert not s["ready"] and s["error"]
        assert req("/frame",bytes(32000))[0]==503
    with service(bindir/"transport-test") as req:
        assert req("/state",headers={"X-Session":"wrong"})[0]==401
        assert req("/state",headers={"Host":"wrong"})[0]==403
        assert req("/state",headers={"Origin":"http://example.invalid"})[0]==403
        assert req("/session.key")[0]==404
        assert req("/frame",bytes(31999))[0]==400
        assert req("/frame",bytes(32001))[0]==413
        v=b"\x01"+bytes(31999)
        assert [req("/frame",v)[0] for _ in range(4)]==[202,202,202,429]
        code,raw,ep=req("/audio")
        assert (code,len(raw),ep)==(200,48000,"0")
        assert json.loads(req("/interrupt",b"")[1])["epoch"]==1
        assert req("/audio")[0]==204
        s=json.loads(req("/state")[1])
        assert s["frame"]==3 and s["dropped"]==1 and s["pending"]==0
        assert req("/frame",bytes(32000))[0]==202
        assert req("/frame",v)[0]==202
        code,raw,ep=req("/audio")
        assert (code,len(raw),ep)==(200,48000,"1")
        print("PASS missing model, auth, input bounds, FIFO, backpressure and playback epochs")

if __name__=="__main__":main()
