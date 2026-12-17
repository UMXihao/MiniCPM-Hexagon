"""Rebuild ONLY the context in the supplied patch, not the missing upstream code."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import prepare

# Only cached HAP calls and the release callback predate all V2 hunks.
# Stand-ins exercise the source transform. Full upstream still requires prepare.
CACHED = """
static void vtcm_acquire(struct htp_context * ctx) {
    if (!ctx->vtcm_valid) {
        int err = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
        if (err != 0) abort();
    }
}
static void vtcm_release(struct htp_context * ctx) {
    if (ctx->vtcm_valid) {
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
    }
}
static int vtcm_release_callback(unsigned int rctx, void * state) {
    struct htp_context * ctx = (struct htp_context *) state;
    ctx->vtcm_needs_release = true;
    return 0;
}
"""


def fixture(dst):
    files = {}
    lines = None
    hunk = False
    for line in (ROOT/"native/android.patch").read_text().splitlines(keepends=True):
        if line.startswith("diff --git "):
            hunk = False
        elif line.startswith("+++ b/"):
            path = line[6:].strip()
            lines = files[path] = []
        elif line.startswith("@@ "):
            pos = int(re.match(r"@@ -([0-9]+)",line)[1]) - 1
            assert pos >= len(lines)
            lines.extend(f"// gap {i}\n" for i in range(len(lines), pos))
            hunk = True
        elif hunk and line[0] in " -":
            lines.append(line[1:])
    for path, lines in files.items():
        if path == prepare.HTP+"main.c":
            lines[260:260+len(CACHED.splitlines())] = CACHED.splitlines(keepends=True)
        f = dst/path
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text("".join(lines))
    def git(*args):
        subprocess.run(["git",*args],cwd=dst,check=True)
    git("init","-q")
    git("add",".")
    git("-c","user.name=test","-c","user.email=test@example.com","commit","-qm","fixture")


class PrepareTest(unittest.TestCase):
    def test_generated_profiler_loop(self):
        """Compile the actual modified host loop from the patch with stand-in descriptors."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"omni"
            fixture(src)
            prepare.prepare(src)
            text = (src/prepare.HEX/"ggml-hexagon.cpp").read_text()
            loop = text[text.index("const htp_prof_desc * pd ="):text.index('GGML_LOG_DEBUG("ggml-hex: %s profile-batch')]
            counters = text[text.index("static std::atomic<uint64_t> duplex_matmuls"):text.index("static int    opt_arch")]
            code = r"""
#include <cassert>
#include <cstring>
int ggml_row_size(int,int);
#include "phone_contention.hpp"
""" + counters + r"""
enum { GGML_OP_MUL_MAT=1, HTP_STATUS_OK=0, HTP_OPSTAGE_COMPUTE=2, HTP_OP_MUL_MAT=1, GGML_TYPE_Q4_0=2 };
struct Tensor { int type, ne[4]; const char *name; };
int ggml_row_size(int type, int n) { return type==GGML_TYPE_Q4_0 ? n/32*18 : n*4; }
struct Node {
    Tensor *w, *x;
    Tensor *src0() const {return w;}
    Tensor *src1() const {return x;}
    int op() const {return GGML_OP_MUL_MAT;}
};
struct htp_prof_desc { uint32_t usecs, cycles, opcode, pmu[8]; };
#define ggml_hexagon_dump_op_prof(...) ((void) 0)
int main() {
    struct Session { int dev_id; } sess{0};
    struct Buffer { Session *sess; } buf{&sess};
    auto *shm_buf=&buf;
    struct Rsp { uint32_t n_ops, status; phone_vtcm_batch phone; } rsp{3,0,{}};
    rsp.phone.granted=8192;
    Tensor w{2,{4096,128,1,1},"blk.3.ffn_up"}, x{0,{4096,1,1,1},"x"};
    Node ops[]={{&w,&x},{&w,&x},{&w,&x}};
    const htp_prof_desc profs[]={{7,1,1,{}},{0,0,1,{}},{32,1,0,{}}};
    const void *p_ptr=profs;
    unsigned opt_opstage=3, htp_usec=0, opt_verbose=0;
    phone_resource::start(phone_resource::TRACE,&w,&x,1,1);
    phone_resource::Span span(phone_resource::LLM,1);
""" + loop + r"""
    assert(htp_usec==39 && duplex_htp_count(0)==1 && duplex_htp_usec()==7);
    const auto & d=span.devices[0];
    assert(d.ops==1 && d.granted==8192 && d.qops==1 && d.qus==7);
    assert(d.qbytes==4096/32*18*128 + 4096*4 + 128*4);
    span.finish(true);
}
"""
            binary = Path(tmp)/"loop"
            compiler = shlex.split(os.environ.get("CXX","c++"))
            subprocess.run(compiler+["-std=c++11","-Wall","-Werror","-I",str(ROOT/"native"),
                          "-x","c++","-","-pthread","-o",str(binary)],input=code,text=True,check=True)
            subprocess.run([str(binary)],check=True,capture_output=True,timeout=10)

    def test_c_hap_hooks(self):
        compiler = shlex.split(os.environ.get("CC","cc"))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"omni"
            fixture(src)
            prepare.prepare(src)
            text = (src/prepare.HTP/"main.c").read_text()
            code = text[text.index("static void vtcm_acquire"):text.index("static int vtcm_alloc")]
            program = r"""
#include <stdbool.h>
#include <stdlib.h>
#include <assert.h>
#include "phone_vtcm.h"
struct htp_context {
    struct phone_vtcm_state phone;
    uint32_t vtcm_rctx;
    bool vtcm_valid, vtcm_needs_release;
};
static unsigned ticks;
static unsigned HAP_perf_get_qtimer_count(void) { return (ticks+=120); }
static unsigned HAP_perf_qtimer_count_to_us(unsigned t) { return t/10; }
static int HAP_compute_res_acquire_cached(unsigned r, unsigned t) { return 0; }
static void HAP_compute_res_release_cached(unsigned r) {}
""" + code + r"""
int main(void) {
    struct htp_context ctx = {0};
    _Static_assert(sizeof(struct phone_vtcm_batch)==40, "wire");
    vtcm_acquire(&ctx);
    ctx.vtcm_valid = true;
    vtcm_acquire(&ctx);
    vtcm_release_callback(1, &ctx);
    assert(ctx.vtcm_needs_release);
    vtcm_release(&ctx);
    const struct phone_vtcm_batch v = phone_vtcm_take(&ctx.phone, 1024);
    assert(v.acquires==1 && v.acquire_us==12 && v.longest_us==12);
    assert(v.callbacks==1 && v.releases==1 && v.granted==1024);
}
"""
            binary = Path(tmp)/"test"
            subprocess.run(compiler+["-std=c11","-Wall","-Werror","-I",str(ROOT/"native"),
                          "-x","c","-","-o",str(binary)],input=program,text=True,check=True)
            subprocess.run([str(binary)],check=True,timeout=10)

    def test_transform_v2_clean_idempotent_and_local_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"omni"
            fixture(src)
            dsp = src/prepare.HTP/"main.c"
            original = dsp.read_bytes()
            prepare.prepare(src)
            v3 = dsp.read_bytes()
            self.assertIn(b"phone_vtcm_take",v3)
            self.assertIn(b"phone_vtcm_requested",v3)
            self.assertIn(b"phone_vtcm_acquired",v3)
            self.assertIn(b"rsp.pad       = failed_op",v3)
            self.assertIn(b"phone_batch.matmul",(src/prepare.HEX/"ggml-hexagon.cpp").read_bytes())
            self.assertIn(b"phone_voc.finish",(src/prepare.OMNI).read_bytes())
            prepare.prepare(src)
            self.assertEqual(v3, dsp.read_bytes())
            # Simulate a fresh V2 checkout and upgrade it.
            subprocess.run(["git","restore","."],cwd=src,check=True)
            self.assertEqual(original,dsp.read_bytes())
            subprocess.run(["git","apply",str(ROOT/"native/android.patch")],cwd=src,check=True)
            prepare.prepare(src)
            self.assertEqual(v3,dsp.read_bytes())
            (src/prepare.OMNI).write_text("edited")
            dsp.write_bytes(original)
            with self.assertRaisesRegex(ValueError,"unexpected local changes"):
                prepare.prepare(src)
            self.assertEqual(original,dsp.read_bytes())
            self.assertEqual((src/prepare.OMNI).read_text(),"edited")
            self.assertEqual(0,subprocess.call(["git","diff","--cached","--quiet"],cwd=src))

    def test_missing_hook_stops(self):
        with self.assertRaises(ValueError):
            prepare.hook_call("nothing to patch","HAP_compute_res_acquire_cached","", "")
