#pragma once
#include "phone_vtcm.h"
#include "phone_ddr.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>

// One Android process, static libraries, one live conversation. Keep this
// header independent of ggml so the same scheduler can be exercised on a host.
namespace phone_resource {
static_assert(sizeof(phone_vtcm_batch) == 40, "V3 host/DSP profile layout");
enum Module { LLM, TTS, APM, VOC, COUNT };
enum Mode { OFF, TRACE, GATE_TTS, GATE_APM, GATE_VOC, GATE_ALL };

inline const char * name(Module m) {
    static const char * const names[] = {"llm", "tts", "apm", "voc"};
    return names[m];
}
inline const char * mode_name(Mode m) {
    static const char * const names[] = {"off", "trace", "tts", "apm", "voc", "all"};
    return names[m];
}
inline Mode parse_mode(const char * s) {
    if (!s) return OFF;
    for (int i = OFF; i <= GATE_ALL; ++i)
        if (!std::strcmp(s, mode_name(Mode(i)))) return Mode(i);
    throw std::runtime_error("invalid OMNI_CONTENTION");
}
inline uint64_t clock_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// FIFO admission only for the selected peers. Peers on the same side are
// allowed to run together. Never wait while holding a model/PCM queue lock.
class Gate {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t issued = 0, turn = 0;
    unsigned running[2] = {};
public:
    static bool selected(Mode mode, Module m) {
        return mode >= GATE_TTS && (m == LLM || mode == GATE_ALL ||
            (m == TTS && mode == GATE_TTS) || (m == APM && mode == GATE_APM) ||
            (m == VOC && mode == GATE_VOC));
    }
    void enter(Module m) {
        const unsigned side = m != LLM;
        std::unique_lock<std::mutex> lock(mu);
        const auto ticket = issued++;
        cv.wait(lock, [&]{return ticket == turn && !running[1-side];});
        ++running[side];
        ++turn;
        lock.unlock();
        cv.notify_all();
    }
    void leave(Module m) {
        {
            std::lock_guard<std::mutex> lock(mu);
            --running[m != LLM];
        }
        cv.notify_all();
    }
};

// Logical MUL_MAT traffic, single traversal of each operand and output.
// GGML MUL_MAT outputs F32, including broadcasted heads/batches.
template<class Tensor> inline uint64_t payload(const Tensor * t) {
    return uint64_t(ggml_row_size(t->type, t->ne[0])) * t->ne[1] * t->ne[2] * t->ne[3];
}
template<class Tensor> inline uint64_t matmul_bytes(const Tensor * w, const Tensor * x) {
    return payload(w) + payload(x) + sizeof(float)*uint64_t(w->ne[1])*x->ne[1]*x->ne[2]*x->ne[3];
}

struct Dsp {
    uint64_t batches = 0, ops = 0, bytes = 0, us = 0;
    uint64_t qops = 0, qbytes = 0, qus = 0;
    uint64_t requested = 0, granted = 0, acquires = 0, acquire_us = 0, longest_us = 0;
    uint64_t callbacks = 0, releases = 0, hvx_ops = 0, hvx_peak = 0, ddr_ops = 0;
    void matmul(uint64_t size, uint32_t duration, bool block_q4) {
        ++ops; bytes += size; us += duration;
        if (block_q4) { ++qops; qbytes += size; qus += duration; }
    }
    void batch(const Dsp & b, const phone_vtcm_batch & v) {
        ++batches;
        ops += b.ops; bytes += b.bytes; us += b.us;
        qops += b.qops; qbytes += b.qbytes; qus += b.qus;
        requested = v.requested;
        granted = v.granted;
        acquires += v.acquires;
        acquire_us += v.acquire_us;
        longest_us = std::max<uint64_t>(longest_us, v.longest_us);
        callbacks += v.callbacks; releases += v.releases;
        hvx_ops += v.hvx_ops; ddr_ops += v.ddr_ops;
        hvx_peak = std::max<uint64_t>(hvx_peak, v.hvx_peak);
    }
    void log(uint64_t id, int dev) const {
        if (!batches) return;
        using U = unsigned long long;
        std::fprintf(stderr,
            "PHONE_DSP id=%llu dev=%d batches=%llu mm_ops=%llu mm_bytes=%llu mm_us=%llu"
            " q_ops=%llu q_bytes=%llu q_us=%llu requested=%llu granted=%llu acquires=%llu"
            " acquire_us=%llu longest_us=%llu callbacks=%llu releases=%llu"
            " hvx_ops=%llu hvx_peak=%llu ddr_ops=%llu\n",
            U(id),dev,U(batches),U(ops),U(bytes),U(us),U(qops),U(qbytes),U(qus),
            U(requested),U(granted),U(acquires),U(acquire_us),U(longest_us),U(callbacks),
            U(releases),U(hvx_ops),U(hvx_peak),U(ddr_ops));
    }
};

struct Span;
struct Step {
    const char * phase;
    long long frame;
};
inline Step & current_step() {
    static thread_local Step tag{"other",-1};
    return tag;
}
struct FrameStep {
    Step previous;
    FrameStep(const char * phase, long long frame) : previous(current_step()) {
        current_step() = {phase,frame};
    }
    ~FrameStep() { current_step() = previous; }
};
struct Registry {
    std::atomic<bool> enabled{false};
    Mode mode = OFF;
    const void * llm = nullptr;
    const void * tts = nullptr;
    int sessions = 0, tts_session = -1;
    Gate gate;
    DdrCounters ddr;
    std::mutex mu;
    uint64_t next_id = 0, unassigned = 0;
    std::array<uint64_t,COUNT> finished{};
    std::array<Dsp,3> devices{};
    Span * active[COUNT] = {};
};

inline Registry & registry() {
    static Registry value;
    return value;
}
inline Span *& local_span() {
    static thread_local Span * span = nullptr;
    return span;
}
inline void start(Mode mode, const void * llm, const void * tts, int sessions, int tts_session) {
    Registry & r = registry();
    r.llm = llm; r.tts = tts; r.mode = mode;
    r.sessions = sessions; r.tts_session = tts_session;
    std::fprintf(stderr, "PHONE_RESOURCE_CONFIG mode=%s llm_sessions=%d tts_session=%d ddr_counters=%d\n",
                 mode_name(mode), sessions, tts_session, r.ddr.count);
    r.enabled.store(mode != OFF, std::memory_order_release);
}
inline Module decoder(const void * context) {
    Registry & r = registry();
    if (!r.enabled.load(std::memory_order_acquire) || !context) return COUNT;
    return context == r.llm ? LLM : context == r.tts ? TTS : COUNT;
}

// V2 has one producer per module. DSP responses can be drained by another
// thread, so route them by session under mu, never by host thread identity.
struct Span {
    Module mod;
    uint64_t id = 0, begin = 0, wait = 0, cpu_bytes = 0, cpu_ops = 0;
    int tokens;
    bool gated = false;
    DdrCounters::Reading first;
    uint64_t first_at = 0;
    std::array<Dsp,3> devices{};
    explicit Span(Module m, int n = 0) : mod(m), tokens(n) {
        Registry & r = registry();
        if (m == COUNT || !r.enabled.load(std::memory_order_acquire) || local_span()) return;
        const auto at = clock_us();
        gated = Gate::selected(r.mode,m);
        if (gated) r.gate.enter(m);
        if (gated) wait = clock_us() - at;
        if (r.ddr.count) {
            const auto before_read = clock_us();
            first = r.ddr.read();
            first_at = before_read + (clock_us()-before_read)/2;
        }
        begin = clock_us();
        std::lock_guard<std::mutex> lock(r.mu);
        if (r.active[m]) {
            if (gated) r.gate.leave(m);
            // A new producer would make attribution ambiguous. Keep the
            // inference running and mark this trace incomplete.
            ++r.unassigned;
            return;
        }
        id = ++r.next_id;
        local_span() = r.active[m] = this;
    }
    Span(const Span &) = delete;
    Span & operator=(const Span &) = delete;
    void finish(bool ok) {
        if (!id) return;
        const auto end = clock_us();
        Registry & r = registry();
        uint64_t ddr_bytes = 0, ddr_us = 0;
        if (r.ddr.count && r.ddr.delta(first, r.ddr.read(), ddr_bytes)) {
            // Approximate the endpoints by the midpoint of each read.
            ddr_us = end + (clock_us()-end)/2 - first_at;
        }
        {
            std::lock_guard<std::mutex> lock(r.mu);
            r.active[mod] = nullptr;
            ++r.finished[mod];
        }
        local_span() = nullptr;
        if (gated) r.gate.leave(mod);
        using U = unsigned long long;
        std::fprintf(stderr,
            "PHONE_SPAN id=%llu mod=%s start_us=%llu end_us=%llu wait_us=%llu tokens=%d"
            " ok=%d cpu_ops=%llu cpu_bytes=%llu ddr_ok=%d ddr_bytes=%llu ddr_us=%llu phase=%s seq=%lld\n",
            U(id),name(mod),U(begin),U(end),U(wait),tokens,int(ok),U(cpu_ops),U(cpu_bytes),
            int(ddr_us>0),U(ddr_bytes),U(ddr_us),current_step().phase,current_step().frame);
        for (int i = 0; i < 3; ++i) devices[i].log(id,i);
        id = 0;
    }
    ~Span() { finish(false); }
};

inline void completed(int dev, const Dsp & b, const phone_vtcm_batch & v) {
    Registry & r = registry();
    if (!r.enabled.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(r.mu);
    if (dev < 0 || dev >= 3) { ++r.unassigned; return; }
    r.devices[dev].batch(b,v);
    Span * s = dev < r.sessions ? r.active[LLM] : dev == r.tts_session ? r.active[TTS] : nullptr;
    if (s) s->devices[dev].batch(b,v);
    else ++r.unassigned;
}
} // namespace phone_resource
