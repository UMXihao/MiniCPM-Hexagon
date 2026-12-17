"""Host regression for the real HTP F16 DDR dispatch and 4-D indexing code.

No Hexagon SDK or device is required. The test compiles unchanged function
bodies extracted from matmul-ops.c, with scalar dot products and synchronous
worker/HMX test doubles. It validates dispatch, scratch/cache handling and
4-D addressing; it does NOT validate the HVX instructions, HMX kernels, DSP
firmware, asynchronous execution, latency or audio quality.
"""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HTP = ROOT / "build/omni/ggml/src/ggml-hexagon/htp"


def braced(text, start, trailing_semicolon=False):
    """Extract one definition; the selected C definitions have balanced braces."""
    begin = text.index(start)
    opening = text.index("{", begin)
    depth = 1
    end = opening + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    if trailing_semicolon:
        end = text.index(";", end) + 1
    return text[begin:end]


def function(text, name):
    match = re.search(r"^(?:static )?(?:inline )?[^\n;{}]+\b" + name + r"\(", text, re.M)
    if match is None:
        raise AssertionError(f"Function not found: {name}")
    return braced(text, match.group(0))


def host_source():
    matmul = Path(os.environ.get("HTP_MATMUL_SOURCE", HTP / "matmul-ops.c")).read_text()
    ops = (HTP / "htp-ops.h").read_text()
    ctx = (HTP / "htp-ctx.h").read_text()
    hmx = (HTP / "hmx-ops.h").read_text()
    tensor = braced(ops, "struct htp_tensor {", True)
    # The DSP stores pointers in 32 bits. The host adapter alone uses uintptr_t;
    # all production tensor strides, shapes, sizes and function bodies stay intact.
    assert "uint32_t data;" in tensor
    tensor = tensor.replace("uint32_t data;", "uintptr_t data;", 1)
    pieces = [
        HOST_PREAMBLE,
        (ROOT / "native/phone_vtcm.h").read_text(),
        braced(ops, "enum htp_status", True),
        braced(ops, "enum htp_data_type", True),
        braced(ops, "enum htp_op_code", True),
        braced(ops, "enum htp_op_flags", True),
        tensor,
        braced(ctx, "struct htp_spad {", True),
        braced(ctx, "struct htp_ops_context {", True),
        HOST_CONTEXT,
        (HTP / "hex-fastdiv.h").read_text(),
        function((HTP / "hex-utils.h").read_text(), "hex_round_up"),
        braced(matmul, "struct htp_matmul_context {", True),
        braced(hmx, "typedef struct {", True),
        HOST_DOUBLES,
    ]
    for prefix in ("q4x4x2", "q4_1x4x2", "q8x4x2", "iq4nlx4x2", "mxfp4x4x2"):
        for tile in ("1x1", "2x1", "2x2", "4x1"):
            pieces.append(f"#define vec_dot_{prefix}_q8x4x2_{tile} unused_dot_{tile}")
    for name in ("q8x4x2_row_size", "q8_1x4x2_row_size"):
        pieces.append(function(matmul, name))
    pieces.append(matmul[matmul.index("#define htp_matmul_tensors_preamble"):matmul.index("// *** matmul with support for 4d")])
    for name in ("matmul_4d", "htp_is_permuted", "htp_mminit_vec_dot", "htp_mminit_spad", "op_matmul_hvx", "op_matmul"):
        pieces.append(function(matmul, name))
    pieces.append(HOST_CASES)
    return "\n\n".join(pieces)


HOST_PREAMBLE = r"""
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define __fp16 _Float16
#define HTP_HAS_HMX 1
#define HTP_OP_MAX_DIMS 4
#define HTP_OP_MAX_INPUTS 6
#define HTP_OP_MAX_PARAMS 16
#define QK_Q8_0x4x2 256
#define MM_SPAD_SRC0_NROWS 16
#define MM_SPAD_SRC1_NROWS 16
#define MM_SPAD_DST_NROWS 2
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define HIGH 0
#define ERROR 1

static unsigned worker_calls, hmx_calls;
static char errors[8192];
static size_t error_len;
static void host_log(int level, const char *format, ...) {
    if (level != ERROR) return;
    va_list args;
    va_start(args, format);
    int count = vsnprintf(errors + error_len, sizeof(errors) - error_len, format, args);
    va_end(args);
    assert(count >= 0 && (size_t) count < sizeof(errors) - error_len);
    error_len += (size_t) count;
}
#define FARF(level, ...) host_log(level, __VA_ARGS__)
static uint64_t HAP_perf_get_qtimer_count(void) { return 0; }
static uint64_t HAP_perf_qtimer_count_to_us(uint64_t value) { return value; }
typedef void dma_queue;
typedef void (*worker_callback_t)(unsigned int, unsigned int, void *);
"""


HOST_CONTEXT = r"""
struct htp_context {
    struct phone_vtcm_state phone;
    dma_queue *dma[10];
    void *worker_pool;
    uint8_t *vtcm_base;
    size_t vtcm_size;
    bool hmx_enabled;
};
"""


HOST_DOUBLES = r"""
static int worker_pool_run_func(void *pool, worker_callback_t callback, void *data, unsigned int count) {
    (void) pool;
    ++worker_calls;
    for (unsigned i = 0; i < count; ++i) callback(count, i, data);
    return 0;
}

/* Scalar substitutes for the two DDR dot products. Test inputs are small exact
 * integers; this is an addressing/dispatch test, not SIMD precision validation. */
static void vec_dot_f16_f32_uu_1x1(int n, float *s, const void *x, const void *y) {
    const __fp16 *a = x;
    const float *b = y;
    *s = 0;
    for (int k = 0; k < n; ++k) *s += (float) a[k] * (float) (__fp16) b[k];
}
static void vec_dot_f16_f16_uu_1x1(int n, float *s, const void *x, const void *y) {
    const __fp16 *a = x, *b = y;
    *s = 0;
    for (int k = 0; k < n; ++k) *s += (float) a[k] * (float) b[k];
}

static void unused_dot_1x1(int n, float *s, const void *a, const void *b) { abort(); }
static void unused_dot_2x1(int n, float *s, const void *a, const void *b, const void *c) { abort(); }
static void unused_dot_2x2(int n, float *s, float *t, const void *a, const void *b, const void *c, const void *d) { abort(); }
static void unused_dot_4x1(int n, float *s, const void *a, const void *b, const void *c, const void *d, const void *e) { abort(); }
#define vec_dot_f16_f16_aa_1x1 unused_dot_1x1
#define vec_dot_f16_f16_aa_2x1 unused_dot_2x1
#define vec_dot_f16_f16_aa_2x2 unused_dot_2x2
static void unused_worker(unsigned int n, unsigned int i, void *data) { abort(); }
#define quantize_f32_f16 unused_worker
#define quantize_f16_f16 unused_worker
#define quantize_f32_q8_1x4x2 unused_worker
#define quantize_f32_q8x4x2 unused_worker
#define matmul_2d unused_worker
#define matvec_2d unused_worker

/* Fail HMX deliberately so its actual dispatch fallback can be exercised. */
static int hmx_matmul_f16_f32_batched(struct htp_context *ctx, const hmx_matmul_f16_f32_batched_params_t *params) {
    ++hmx_calls;
    return -1;
}
static int hmx_matmul_f16_f32(struct htp_context *ctx, float *dst, const float *a, const __fp16 *w,
                            int m, int k, int n, int as, int ws) {
    ++hmx_calls;
    return -1;
}
static int hmx_matmul_q_f32(struct htp_context *ctx, float *dst, const float *a, const uint8_t *w,
                          int m, int k, int n, int type) {
    ++hmx_calls;
    return -1;
}
"""


HOST_CASES = r"""
static struct htp_tensor make_tensor(unsigned type, unsigned d0, unsigned d1, unsigned d2, unsigned d3, unsigned gap) {
    unsigned size = type == HTP_TYPE_F16 ? 2 : 4;
    struct htp_tensor t = { .type = type, .ne = { d0, d1, d2, d3 } };
    t.nb[0] = size;
    t.nb[1] = d0 * size + gap;
    t.nb[2] = t.nb[1] * d1;
    t.nb[3] = t.nb[2] * d2;
    t.size = t.nb[3] * d3;
    t.data = (uintptr_t) calloc(1, t.size);
    assert(t.data);
    return t;
}
static uint8_t *element(const struct htp_tensor *t, unsigned k, unsigned r, unsigned b, unsigned c) {
    return (uint8_t *) t->data + k*t->nb[0] + r*t->nb[1] + b*t->nb[2] + c*t->nb[3];
}
static float read_value(const struct htp_tensor *t, unsigned k, unsigned r, unsigned b, unsigned c) {
    const void *p = element(t, k, r, b, c);
    return t->type == HTP_TYPE_F16 ? (float) *(const __fp16 *) p : *(const float *) p;
}
static void fill(struct htp_tensor *t, unsigned seed) {
    for (unsigned c = 0; c < t->ne[3]; ++c)
    for (unsigned b = 0; b < t->ne[2]; ++b)
    for (unsigned r = 0; r < t->ne[1]; ++r)
    for (unsigned k = 0; k < t->ne[0]; ++k) {
        float v = (int) ((3*k + 2*r + b + 3*c + seed) % 7) - 3;
        void *p = element(t, k, r, b, c);
        if (t->type == HTP_TYPE_F16) *(__fp16 *) p = (__fp16) v;
        else *(float *) p = v;
    }
}
static void check_result(const struct htp_tensor *w, const struct htp_tensor *a, const struct htp_tensor *d) {
    for (unsigned c = 0; c < a->ne[3]; ++c)
    for (unsigned b = 0; b < a->ne[2]; ++b)
    for (unsigned m = 0; m < a->ne[1]; ++m)
    for (unsigned n = 0; n < w->ne[1]; ++n) {
        float expected = 0;
        unsigned wb = b / (a->ne[2] / w->ne[2]);
        unsigned wc = c / (a->ne[3] / w->ne[3]);
        for (unsigned k = 0; k < w->ne[0]; ++k)
            expected += read_value(w, k, n, wb, wc) * read_value(a, k, m, b, c);
        assert(read_value(d, n, m, b, c) == expected);
    }
}

static void ddr_case(unsigned input_type, unsigned m, unsigned threads, bool broadcast, bool permuted, bool skip) {
    struct htp_tensor w = make_tensor(HTP_TYPE_F16, 32, 32, broadcast ? 2 : 1, 1, 65536);
    struct htp_tensor a = make_tensor(input_type, 32, m, broadcast ? 4 : 1, broadcast ? 2 : 1, 65536);
    struct htp_tensor d = make_tensor(HTP_TYPE_F32, 32, m, a.ne[2], a.ne[3], 256);
    /* A valid singleton-dimension view with non-monotonic strides. */
    if (permuted) { assert(w.ne[2] == 1); w.nb[2] = w.ne[0] * w.nb[0]; }
    fill(&w, 1);
    fill(&a, 2);
    memset((void *) d.data, 0x5a, d.size);
    struct htp_context ctx = { .vtcm_base = NULL, .vtcm_size = 0, .hmx_enabled = true };
    /* Production descriptors resolve unused src slots to a tensor descriptor,
     * not NULL; the shared matmul preamble also reads the unused src2 shapes. */
    struct htp_ops_context op = { .ctx = &ctx, .src = { &w, &a, &w }, .dst = &d, .n_threads = threads };
    uint8_t *poison = (uint8_t *) (uintptr_t) 0x12345;
    op.src0_spad.data = op.src1_spad.data = op.dst_spad.data = poison;
    op.src1_spad.src = &a;
    op.src0_spad.size = op.src1_spad.size = op.dst_spad.size = 777;
    op.flags = skip ? HTP_OPFLAGS_SKIP_COMPUTE : 0;
    worker_calls = hmx_calls = 0;
    assert(op_matmul(&op) == HTP_STATUS_OK);
    assert(op.src1_spad.src == NULL);
    assert(op.src0_spad.data == poison && op.src1_spad.data == poison && op.dst_spad.data == poison);
    assert(op.src0_spad.size == 777 && op.src1_spad.size == 777 && op.dst_spad.size == 777);
    assert(op.n_threads == threads);
    assert(worker_calls == (skip ? 0 : 1));
    assert(ctx.phone.pending.ddr_ops == (skip ? 0 : 1));
    assert(ctx.phone.pending.hvx_ops == 0);
    assert(hmx_calls == (m >= 32 && !skip && input_type == HTP_TYPE_F32 ? 1 : 0));
    if (skip) {
        const uint8_t *p = (const uint8_t *) d.data;
        for (unsigned i = 0; i < d.size; ++i) assert(p[i] == 0x5a);
    } else {
        check_result(&w, &a, &d);
    }
    free((void *) w.data); free((void *) a.data); free((void *) d.data);
}

static void optimized_f16_skip_case(unsigned input_type) {
    struct htp_tensor w = make_tensor(HTP_TYPE_F16, 32, 32, 1, 1, 0);
    struct htp_tensor a = make_tensor(input_type, 32, 8, 1, 1, 0);
    struct htp_tensor d = make_tensor(HTP_TYPE_F32, 32, 8, 1, 1, 0);
    struct htp_context ctx = { .vtcm_size = 65536, .hmx_enabled = true };
    ctx.vtcm_base = malloc(ctx.vtcm_size);
    assert(ctx.vtcm_base);
    struct htp_ops_context op = { .ctx = &ctx, .src = { &w, &a, &w }, .dst = &d,
                                  .n_threads = 4, .flags = HTP_OPFLAGS_SKIP_COMPUTE };
    worker_calls = hmx_calls = 0;
    assert(op_matmul(&op) == HTP_STATUS_OK);
    assert(op.src1_spad.data == ctx.vtcm_base && op.src1_spad.size > 0);
    assert(op.dst_spad.data + op.dst_spad.size <= ctx.vtcm_base + ctx.vtcm_size);
    assert(worker_calls == 0 && hmx_calls == 0 && op.n_threads == 4);
    free(ctx.vtcm_base);
    free((void *) w.data); free((void *) a.data); free((void *) d.data);
}

static void invalid_f16_layout_case(unsigned which) {
    struct htp_tensor w = make_tensor(HTP_TYPE_F16, 32, 32, 1, 1, 0);
    struct htp_tensor a = make_tensor(HTP_TYPE_F32, 32, 32, 1, 1, 0);
    struct htp_tensor d = make_tensor(HTP_TYPE_F32, 32, 32, 1, 1, 0);
    switch (which) {
        case 0: w.nb[0] = 4; break;
        case 1: a.nb[0] = 2; break;
        case 2: d.nb[0] = 8; break;
        case 3: a.type = HTP_TYPE_I32; break;
        case 4: d.type = HTP_TYPE_F16; break;
        case 5: a.type = HTP_TYPE_F16; break; /* nb[0] still 4 */
        default: abort();
    }
    struct htp_context ctx = { .vtcm_size = 0, .hmx_enabled = true };
    struct htp_ops_context op = { .ctx = &ctx, .src = { &w, &a, &w }, .dst = &d, .n_threads = 4 };
    error_len = worker_calls = hmx_calls = 0;
    errors[0] = 0;
    assert(op_matmul(&op) == HTP_STATUS_NO_SUPPORT);
    assert(worker_calls == 0 && hmx_calls == 0);
    assert(strstr(errors, "HTP_MATMUL_LAYOUT"));
    free((void *) w.data); free((void *) a.data); free((void *) d.data);
}

static void real_vtcm_budget_case(unsigned type) {
    struct htp_tensor w = make_tensor(type, 256, 32, 1, 1, 0);
    struct htp_tensor a = make_tensor(HTP_TYPE_F32, 256, 8, 1, 1, 0);
    struct htp_tensor d = make_tensor(HTP_TYPE_F32, 32, 8, 1, 1, 0);
    /* Only the dispatcher/scratch budget is exercised for quantized weights. */
    w.nb[1] = 144;
    struct htp_context ctx = { .vtcm_size = 0, .hmx_enabled = true };
    struct htp_ops_context op = { .ctx = &ctx, .src = { &w, &a, &w }, .dst = &d, .n_threads = 4 };
    error_len = worker_calls = hmx_calls = 0;
    errors[0] = 0;
    assert(op_matmul(&op) == HTP_STATUS_VTCM_TOO_SMALL);
    assert(worker_calls == 0 && hmx_calls == 0 && op.n_threads == 4);
    assert(strstr(errors, "HTP_MATMUL_VTCM path=hvx") && strstr(errors, "needed=") && strstr(errors, "have=0 threads=4"));
    assert(strstr(errors, "tensor=src0 type=") && strstr(errors, "tensor=src1 type=") && strstr(errors, "tensor=dst type="));
    assert(strstr(errors, "ne=[") && strstr(errors, "nb=["));
    size_t needed = (size_t) op.src0_spad.size + op.src1_spad.size + op.dst_spad.size;
    assert(needed > 0);
    assert(ctx.phone.pending.hvx_ops == 1 && ctx.phone.pending.hvx_peak == needed);
    ctx.vtcm_size = needed - 1;
    assert(op_matmul(&op) == HTP_STATUS_VTCM_TOO_SMALL);
    ctx.vtcm_size = needed;
    ctx.vtcm_base = malloc(needed);
    assert(ctx.vtcm_base);
    op.flags = HTP_OPFLAGS_SKIP_COMPUTE;
    assert(op_matmul(&op) == HTP_STATUS_OK);
    assert(op.dst_spad.data + op.dst_spad.size == ctx.vtcm_base + needed);
    assert(worker_calls == 0 && hmx_calls == 0);
    free(ctx.vtcm_base);
    free((void *) w.data); free((void *) a.data); free((void *) d.data);
}

int main(void) {
    const unsigned types[] = { HTP_TYPE_F32, HTP_TYPE_F16 };
    for (unsigned i = 0; i < 2; ++i) {
        for (unsigned threads = 1; threads <= 10; threads += 3) {
            ddr_case(types[i], 8, threads, true, false, false);
            ddr_case(types[i], 8, threads, false, true, false);
            ddr_case(types[i], 8, threads, false, false, false);
            ddr_case(types[i], 8, threads, true, false, true);
        }
        ddr_case(types[i], 32, 4, true, false, false);
        optimized_f16_skip_case(types[i]);
    }
    for (unsigned i = 0; i < 6; ++i) invalid_f16_layout_case(i);
    const unsigned quant_types[] = { HTP_TYPE_Q4_0, HTP_TYPE_Q4_1, HTP_TYPE_Q8_0, HTP_TYPE_IQ4_NL, HTP_TYPE_MXFP4 };
    for (unsigned i = 0; i < 5; ++i) real_vtcm_budget_case(quant_types[i]);
    puts("PASS: 34 zero-VTCM DDR cases; 2 optimized-path skip cases; 6 invalid layouts; 5 real scratch-budget cases; extracted production dispatcher/4-D loops");
    return 0;
}
"""


class HtpDdrDispatchTest(unittest.TestCase):
    @unittest.skipUnless(
        (HTP / "matmul-ops.c").is_file(),
        "Prepared pinned upstream is required; run bash scripts/build.sh prepare, then rerun this test.",
    )
    def test_extracted_dispatch_and_strided_matmul(self):
        compiler = shlex.split(os.environ.get("CC", "cc"))
        with tempfile.TemporaryDirectory(prefix="htp-ddr-test-", dir=ROOT / "build") as directory:
            directory = Path(directory)
            source = directory / "dispatch.c"
            executable = directory / "dispatch"
            source.write_text(host_source())
            command = compiler + [
                "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror=format",
                "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-unknown-pragmas",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(source), "-o", str(executable),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            sanitizer_env = os.environ.copy()
            # LeakSanitizer cannot run under ptrace in the managed executor;
            # address/undefined-behavior instrumentation remains enabled.
            sanitizer_env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
            sanitizer_env["UBSAN_OPTIONS"] = "halt_on_error=1"
            result = subprocess.run([str(executable)], capture_output=True, text=True, env=sanitizer_env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS: 34 zero-VTCM DDR cases", result.stdout)
            print(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
