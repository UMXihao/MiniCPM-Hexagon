"""Apply the V2 patch and V3 profiling hooks to the pinned tree.

Build the expected V2 blobs in a throwaway index first. Refuse to overwrite
unknown changes to patched files, including partially instrumented sources.
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HEX = "ggml/src/ggml-hexagon/"
HTP = HEX + "htp/"
OMNI = "tools/omni/omni.cpp"


def once(s, anchor, replacement):
    if s.count(anchor) != 1:
        raise ValueError(f"expected one occurrence of {anchor!r}, found {s.count(anchor)}")
    return s.replace(anchor, replacement)


def hook_call(s, func, before, after):
    # Keep the original HAP call, error handling, timeout and SDK types.
    matches = list(re.finditer(r"(?m)^([ \t]*)([^\n;]*\b" + func + r"\s*\([^;]+;[^\n]*)$", s))
    if len(matches) != 1:
        raise ValueError(f"expected one call to {func}, found {len(matches)}")
    match = matches[0]
    lines = [line for line in (before, match[2], after) if line]
    return s[:match.start()] + "\n".join(match[1] + line for line in lines) + s[match.end():]


def dsp_main(s):
    s = once(s, "PHONE_HTP_VTCM_V2 session", "PHONE_HTP_CONTENTION_V3 session")
    s = once(s, "ctx->session_id  = sess_id;",
             "ctx->session_id  = sess_id;\n    memset(&ctx->phone, 0, sizeof(ctx->phone));")
    s = once(s, "const unsigned int requested_vtcm_size = vtcm_size;",
             """const unsigned int requested_vtcm_size = vtcm_size;
    ctx->phone.pending.requested = requested_vtcm_size;""")
    s = hook_call(s, "HAP_compute_res_acquire",
        "const uint64_t alloc_start = HAP_perf_get_qtimer_count();",
        "const unsigned int alloc_us = (unsigned int) HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - alloc_start);")
    s = once(s, "requested=%u acquire_failed", "requested=%u initial_us=%u acquire_failed")
    s = once(s, "ctx->session_id, requested_vtcm_size);\n        return AEE_ENOMEMORY;\n    }\n\n    void * vtcm_ptr;",
             "ctx->session_id, requested_vtcm_size, alloc_us);\n        return AEE_ENOMEMORY;\n    }\n\n    void * vtcm_ptr;")
    s = once(s, "requested=%u granted=%zu rctx=%u", "requested=%u granted=%zu rctx=%u initial_us=%u")
    s = once(s, "ctx->session_id, requested_vtcm_size, ctx->vtcm_size, ctx->vtcm_rctx);",
             "ctx->session_id, requested_vtcm_size, ctx->vtcm_size, ctx->vtcm_rctx, alloc_us);")
    s = hook_call(s, "HAP_compute_res_acquire_cached",
        "const uint64_t phone_begin = HAP_perf_get_qtimer_count();",
        "phone_vtcm_acquired(&ctx->phone, (uint32_t) HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - phone_begin));")
    s = hook_call(s, "HAP_compute_res_release_cached", "", "++ctx->phone.pending.releases;")
    # Scope the match to the release callback, not the allocation/unlock path.
    start = s.index("static int vtcm_release_callback(")
    end = s.index("static int vtcm_alloc(", start)
    callback, n = re.subn(r"(ctx->vtcm_needs_release\s*=\s*true;)",
                           r"phone_vtcm_requested(&ctx->phone);\n    \1", s[start:end])
    if n != 1:
        raise ValueError("VTCM callback hook missing")
    s = s[:start] + callback + s[end:]
    return once(s, "rsp.pad       = failed_op;",
                "rsp.pad       = failed_op;\n        rsp.phone     = phone_vtcm_take(&ctx->phone, (uint32_t) ctx->vtcm_size);")


def dsp_matmul(s):
    s = once(s, "            worker_pool_run_func(octx->ctx->worker_pool, matmul_job_func, mmctx, octx->n_threads);\n            return HTP_STATUS_OK;",
             """            ++octx->ctx->phone.pending.ddr_ops;
            worker_pool_run_func(octx->ctx->worker_pool, matmul_job_func, mmctx, octx->n_threads);
            return HTP_STATUS_OK;""")
    return once(s, '    if (octx->ctx->vtcm_size < spad_size) {\n        FARF(ERROR, "HTP_MATMUL_VTCM path=hvx',
                '''    if (!(octx->flags & HTP_OPFLAGS_SKIP_COMPUTE))
        phone_vtcm_hvx(&octx->ctx->phone, (uint32_t) spad_size);
    if (octx->ctx->vtcm_size < spad_size) {
        FARF(ERROR, "HTP_MATMUL_VTCM path=hvx''')


def host_backend(s):
    s = '#include "ggml.h"\n#include "phone_contention.hpp"\n' + s
    s = once(s, "check matching V2 host/DSP build", "check matching V3 host/DSP build")
    s = once(s, "            op_queue->report_error(rsp);", '''            op_queue->report_error(rsp);
            GGML_LOG_ERROR("PHONE_HTP_VTCM_FAIL device=%s requested=%u granted=%u hvx_peak=%u acquire_us=%u callbacks=%u\\n",
                this->c_name(), rsp.phone.requested, rsp.phone.granted, rsp.phone.hvx_peak,
                rsp.phone.acquire_us, rsp.phone.callbacks);''')
    anchor = "            const htp_prof_desc * pd = (const htp_prof_desc *) p_ptr;"
    s = once(s, anchor, anchor + '''
            const bool phone_trace = phone_resource::registry().enabled.load(std::memory_order_acquire);
            phone_resource::Dsp phone_batch;''')
    anchor = "                if (completed_matmul && dev >= 0 && dev < duplex_profile_devices) {"
    s = once(s, anchor, anchor + '''
                    if (phone_trace && ops[i].src0() && ops[i].src1()) {
                        const auto * w = ops[i].src0();
                        const bool q4 = w->type == GGML_TYPE_Q4_0 && strncmp(w->name, "blk.", 4) == 0;
                        phone_batch.matmul(phone_resource::matmul_bytes(w, ops[i].src1()), pd[i].usecs, q4);
                    }''')
    anchor = '            GGML_LOG_DEBUG("ggml-hex: %s profile-batch n-ops %u batch-dur-usec %lld htp-ops-usec %u'
    return once(s, anchor, '''            if (phone_trace) phone_resource::completed(shm_buf->sess->dev_id, phone_batch, rsp.phone);
''' + anchor)


def omni(s):
    s = '#include "ggml.h"\n#include "phone_contention.hpp"\n' + s
    for timer, phase in (("pre_start","prefill"),("dec_start","decode")):
        anchor = f"const auto {timer} = std::chrono::steady_clock::now();"
        indent = " " * (16 if phase == "prefill" else 12)
        next_line = "if (!duplex_do_prefill_one_fused(" if phase == "prefill" else "bool ok = duplex_do_decode("
        anchor += "\n" + indent + next_line
        label = f'phone_resource::FrameStep phone_step("{phase}", (long long) decode_req->round_idx);'
        s = once(s, anchor, label + "\n" + indent + anchor)
    s = once(s, """            if (!has_aud) return 0.0;
            auto t0 = std::chrono::steady_clock::now();
            auto * audio_embeds""", """            if (!has_aud) return 0.0;
            auto t0 = std::chrono::steady_clock::now();
            phone_resource::FrameStep phone_step("encode", (long long) req->index);
            phone_resource::Span phone_apm(phone_resource::APM);
            auto * audio_embeds""")
    s = once(s, '''                GGML_ABORT("duplex: APM failed to encode the input frame");
            }''', '''                GGML_ABORT("duplex: APM failed to encode the input frame");
            }
            phone_apm.finish(true);''')
    return once(s, """            if (ctx_omni->token2wav_session->feed_window(window, is_last_window, chunk_wav)) {
                auto t2w_end = std::chrono::steady_clock::now();""",
                """            phone_resource::Span phone_voc(phone_resource::VOC);
            const bool phone_window_ok = ctx_omni->token2wav_session->feed_window(window, is_last_window, chunk_wav);
            phone_voc.finish(phone_window_ok);
            if (phone_window_ok) {
                auto t2w_end = std::chrono::steady_clock::now();""")


def instrument(path, s):
    if path == HTP + "htp-ops.h":
        anchor = "    uint32_t pad;        // PHONE_HTP_VTCM_V2: failed op index + 1, or 0 on success"
        return '#include "phone_vtcm.h"\n' + once(s, anchor, anchor + "\n    struct phone_vtcm_batch phone;")
    if path == HTP + "htp-ctx.h":
        anchor = "    uint32_t               session_id;"
        return '#include "phone_vtcm.h"\n' + once(s, anchor, anchor + "\n    struct phone_vtcm_state phone;")
    transform = {HTP+"main.c": dsp_main, HTP+"matmul-ops.c": dsp_matmul,
                 HEX+"ggml-hexagon.cpp": host_backend, OMNI: omni}.get(path)
    return transform(s) if transform else s


def prepare(src):
    with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp).resolve()/"index"))

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=src, env=env)

        git("read-tree", "HEAD")
        git("apply", "--cached", str(ROOT/"native/android.patch"))
        changes = {}
        for path in git("diff", "--cached", "--name-only", "HEAD").decode().splitlines():
            v2 = git("show", ":" + path)
            v3 = instrument(path, v2.decode()).encode()
            file = src/path
            current = file.read_bytes()
            if current == v3:
                continue
            if file.is_symlink() or current not in (v2, git("show", "HEAD:" + path)):
                raise ValueError(f"unexpected local changes in {path}, keeping your files")
            changes[file] = v3
        for file, data in changes.items():
            file.write_bytes(data)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
