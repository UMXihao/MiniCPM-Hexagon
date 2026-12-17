// One local duplex conversation per process. No remote paths or model URLs.
#include "common.h"
#include "omni.h"
#include "phone_contention.hpp"
#ifdef PHONE_HTP
#include "ggml-cpu.h"
#include "phone_hooks.hpp"
#endif
#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
static volatile sig_atomic_t stopping = 0;
static void on_signal(int) { stopping = 1; }

#ifdef PHONE_HTP
extern "C" uint64_t duplex_htp_count(int);
extern "C" uint64_t duplex_htp_usec();
extern "C" uint64_t duplex_htp_short();
extern "C" uint64_t duplex_htp_matmul_count(int);
extern "C" uint64_t duplex_htp_matmul_usec(int);
#else
static uint64_t duplex_htp_count(int) { return 0; }
static uint64_t duplex_htp_usec() { return 0; }
static uint64_t duplex_htp_short() { return 0; }
static uint64_t duplex_htp_matmul_count(int) { return 0; }
static uint64_t duplex_htp_matmul_usec(int) { return 0; }
#endif

// Embedded in /state and the ELF so phone.py cannot deploy the old CPU-only build.
static constexpr const char * phone_build = "PHONE_TTS_NPU_V3_CONTENTION";

struct PhoneBackends {
    int llm_sessions = 0;
    int npu_sessions = 0;
    int tts_session = -1;
    int tts_layers = 0;
    std::string tts_device = "cpu";
    phone_resource::Mode mode = phone_resource::OFF;
};

#ifdef PHONE_HTP
static int env_int(const char * name, int fallback, int low, int high) {
    const char * value = std::getenv(name);
    if (!value) return fallback;
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(value, &end, 10);
    if (errno || end == value || *end || parsed < low || parsed > high)
        throw std::runtime_error(std::string("invalid ") + name);
    return int(parsed);
}

static PhoneBackends phone_backends() {
    PhoneBackends config;
    config.mode = phone_resource::parse_mode(std::getenv("OMNI_CONTENTION"));
    config.npu_sessions = env_int("GGML_HEXAGON_NDEV", 2, 1, 3);
    config.llm_sessions = env_int("OMNI_LLM_NDEV", config.npu_sessions == 1 ? 1 : 2, 1, 2);
    const char * requested = std::getenv("OMNI_TTS_DEVICE");
    config.tts_device = requested ? requested : "cpu";
    if (config.tts_device == "cpu") {
        config.tts_layers = env_int("OMNI_TTS_GPU_LAYERS", 0, 0, 0);
    } else {
        // The fixed Hexagon backend shares its mutable opqueue per device.
        // Reserve the first unused session, never a device running the LLM.
        config.tts_session = config.llm_sessions;
        const std::string expected = "HTP" + std::to_string(config.tts_session);
        if (config.tts_device != expected)
            throw std::runtime_error("TTS needs its own session: set OMNI_TTS_DEVICE=" + expected);
        config.tts_layers = env_int("OMNI_TTS_GPU_LAYERS", 99, 1, INT_MAX);
    }
    const int needed = config.llm_sessions + (config.tts_session >= 0 ? 1 : 0);
    if (config.npu_sessions != needed)
        throw std::runtime_error("GGML_HEXAGON_NDEV must equal LLM sessions plus the dedicated TTS session");
    return config;
}
#endif

static std::string read_small(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::string(std::istreambuf_iterator<char>(f), {});
}
static void put_le(std::string & dst, uint32_t x, int bytes) {
    for (int i = 0; i < bytes; ++i) dst.push_back(char((x >> (8*i)) & 255));
}
static std::string wav16(const std::string & pcm) {
    std::string s = "RIFF";
    put_le(s, 36 + pcm.size(), 4); s += "WAVEfmt ";
    put_le(s, 16, 4); put_le(s, 1, 2); put_le(s, 1, 2);
    put_le(s, 16000, 4); put_le(s, 32000, 4); put_le(s, 2, 2); put_le(s, 16, 2);
    s += "data"; put_le(s, pcm.size(), 4); s += pcm;
    return s;
}
// Upstream accepts a filename and opens it asynchronously in the encoder.
// Hold an anonymous RAM file until the matching result is consumed.
struct Input {
    int fd;
    std::string path;
    Clock::time_point start = Clock::now();
    explicit Input(const std::string & pcm) : fd(-1) {
        auto data = wav16(pcm);
        fd = memfd_create("omni-frame", MFD_CLOEXEC);
        if (fd < 0) {
            char temp[] = "work/input-XXXXXX";
            fd = mkstemp(temp);
            if (fd >= 0) unlink(temp);
        }
        if (fd < 0) throw std::runtime_error("cannot allocate audio fd");
        path = "/proc/self/fd/" + std::to_string(fd);
        size_t off = 0;
        while (off < data.size()) {
            auto n = write(fd, data.data()+off, data.size()-off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { close(fd); throw std::runtime_error("audio write failed"); }
            off += size_t(n);
        }
        if (access(path.c_str(), R_OK) != 0) {
            close(fd); throw std::runtime_error("cannot reopen /proc/self/fd");
        }
    }
    Input(const Input &) = delete;
    ~Input() { if (fd >= 0) close(fd); }
};

struct Call {
    std::mutex mu;
    std::condition_variable cv;
    std::map<int64_t, std::unique_ptr<Input>> pending;
    std::deque<std::string> pcm;
    std::deque<double> times;
    std::string text, error, backend = "加载中";
    bool ready = false, speak = false, muted = false, heard_listen = false;
    int64_t submitted = 0, frame = 0, audio = 0, epoch = 0, dropped = 0, out_drops = 0;
    int64_t speaks = 0, samples = 0;
    int sessions = 0;
    PhoneBackends execution;
    double last_ms = 0;
    const Clock::time_point origin = Clock::now();
    double now_ms() const {
        return std::chrono::duration<double,std::milli>(Clock::now()-origin).count();
    }
    void cost_counters(int64_t seq, double before, double worker, int kv) {
        fprintf(stderr,"PHONE_COST seq=%lld at=%.3f before=%.3f worker=%.3f kv=%d mm_us=%llu small=%llu\n",
                (long long) seq, now_ms(), before, worker, kv,
                (unsigned long long)duplex_htp_usec(), (unsigned long long)duplex_htp_short());
    }
    common_params params;
    omni_context * ctx = nullptr;

    void fail(const std::string & why) {
        std::lock_guard<std::mutex> g(mu);
        ready = false;
        error = why;
        fprintf(stderr,"PHONE_ERROR %s\n", why.c_str());
        cv.notify_all();
    }
    std::string snapshot() {
        std::lock_guard<std::mutex> g(mu);
        auto sorted = times;
        std::sort(sorted.begin(), sorted.end());
        const double p95 = sorted.empty() ? 0 : sorted[(sorted.size()*95+99)/100-1];
        json state = {{"ready",ready},{"error",error},{"backend",backend},
            {"frame",frame},{"speak",speak},{"text",text},{"pending",pending.size()},
            {"ms",last_ms},{"p95_ms",p95},{"audio",audio},{"samples",samples},
            {"dropped",dropped},{"output_drops",out_drops},{"epoch",epoch},
            {"speaks",speaks},{"htp0",duplex_htp_count(0)},{"htp1",duplex_htp_count(1)},
            {"sessions",sessions},{"build",phone_build},
            {"npu_sessions",execution.npu_sessions},{"tts_backend",execution.tts_device},
            {"tts_gpu_layers",execution.tts_layers},
            {"tts_htp_ops",duplex_htp_matmul_count(execution.tts_session)},
            {"tts_htp_us",duplex_htp_matmul_usec(execution.tts_session)},
            {"tts_npu_verified",execution.tts_session >= 0 &&
                duplex_htp_matmul_count(execution.tts_session) > 0}};
        state["contention_mode"] = phone_resource::mode_name(execution.mode);
        if (execution.mode != phone_resource::OFF) {
            auto & resources = phone_resource::registry();
            std::lock_guard<std::mutex> guard(resources.mu);
            state["ddr_counters"] = resources.ddr.count;
            state["unassigned_batches"] = resources.unassigned;
            state["measured_in_flight"] = std::count_if(resources.active,
                resources.active+phone_resource::COUNT, [](const auto * s) { return s != nullptr; });
            for (int i = 0; i < phone_resource::COUNT; ++i)
                state["measured_calls"][phone_resource::name(phone_resource::Module(i))] = resources.finished[i];
            for (int i = 0; i < execution.npu_sessions; ++i) {
                const auto & d = resources.devices[i];
                state["measured_htp"]["HTP"+std::to_string(i)] = {
                    {"batches",d.batches},{"mm_bytes",d.bytes},{"mm_us",d.us},
                    {"q4_bytes",d.qbytes},{"q4_us",d.qus},{"requested",d.requested},
                    {"granted",d.granted},{"acquires",d.acquires},{"acquire_us",d.acquire_us},
                    {"longest_us",d.longest_us},{"callbacks",d.callbacks},{"releases",d.releases},
                    {"hvx_peak",d.hvx_peak},{"hvx_ops",d.hvx_ops},{"ddr_ops",d.ddr_ops}};
            }
        }
        return state.dump(-1,' ',false,json::error_handler_t::replace);
    }
    void output(const float * data, int n, int rate, bool /*final*/) {
        if (!data || n <= 0) return;
        if (rate != 24000 || n > 240000) { fail("Token2Wav 输出格式异常"); return; }
        std::string bytes;
        bytes.reserve(2*n);
        for (int i=0; i<n; ++i) {
            float f = std::isfinite(data[i]) ? std::clamp(data[i],-1.f,1.f) : 0.f;
            put_le(bytes, uint16_t(int16_t(std::lround(f*32767))), 2);
        }
        std::lock_guard<std::mutex> g(mu);
        if (!ready || muted) return;
        if (pcm.size() >= 6) { pcm.pop_front(); ++out_drops; }
        pcm.push_back(std::move(bytes));
        ++audio; samples += n; cv.notify_all();
    }
    int push(const std::string & body) {
        if (body.size() != 32000) return 400;
        std::lock_guard<std::mutex> g(mu);
        if (!ready || stopping) return 503;
        if (pending.size() >= 3) {
            ++dropped;
            fprintf(stderr,"PHONE_REJECT at=%.3f dropped=%lld\n",now_ms(),(long long)dropped);
            return 429;
        }
        auto input = std::make_unique<Input>(body);
        OmniDuplexFrame f;
        f.user_seq = ++submitted;
        f.aud_fname = input->path;
        pending.emplace(f.user_seq,std::move(input));
#ifdef TRANSPORT_TEST
        cv.notify_all();
#else
        if (omni_duplex_push_frame(ctx, f) < 0) {
            pending.erase(f.user_seq);
            ready = false;
            error = "模型未接受音频帧，请重启服务";
            return 503;
        }
#endif
        return 202;
    }
    void finish(const OmniDuplexFrameResult & r) {
        std::lock_guard<std::mutex> g(mu);
        if (pending.empty() || pending.begin()->first != r.user_seq || !r.ok)
            throw std::runtime_error("双工帧解码失败，请检查手机日志");
        last_ms = std::chrono::duration<double,std::milli>(Clock::now()-pending.begin()->second->start).count();
        // before can overlap audio encoding. worker includes waiting for the encoder.
        cost_counters(r.user_seq, r.ms_total-r.ms_decode, r.ms_decode, r.n_past_after);
        pending.erase(pending.begin());
        if (times.size() >= 120) times.pop_front();
        times.push_back(last_ms);
        frame = r.user_seq;
        if (!r.is_speak) heard_listen = true;
        if (r.is_speak && heard_listen) muted = false;
        if (r.is_speak && !speak && !text.empty()) text += "\n";
        speak = r.is_speak;
        if (speak) ++speaks;
        text += r.text;
        if (text.size() > 6144) {
            size_t pos = text.size() - 4096;
            while (pos < text.size() && (text[pos] & 0xc0) == 0x80) ++pos;
            text.erase(0,pos);
        }
        fprintf(stderr, "PHONE_FRAME seq=%lld speak=%d ms=%.1f queued=%zu pcm=%lld htp=%llu,%llu\n",
            (long long)frame,int(speak),last_ms,pending.size(),(long long)audio,
            (unsigned long long)duplex_htp_count(0),(unsigned long long)duplex_htp_count(1));
    }
    void cut(httplib::Response & res) {
        std::lock_guard<std::mutex> g(mu);
        pcm.clear(); ++epoch;
        // Drop late audio for the interrupted utterance. Do not set break_event:
        // upstream can drop prefill packets, losing input while the user speaks.
        muted = true; heard_listen = !speak;
        cv.notify_all();
        res.set_content(json({{"epoch",epoch}}).dump(),"application/json");
    }
    void pull(httplib::Response & res) {
        std::unique_lock<std::mutex> g(mu);
        const auto start_epoch = epoch;
        cv.wait_for(g,600ms,[&]{return !pcm.empty() || epoch!=start_epoch || stopping;});
        res.set_header("X-Epoch", std::to_string(epoch));
        if (pcm.empty() || epoch!=start_epoch) { res.status = 204; return; }
        res.set_content(std::move(pcm.front()), "application/octet-stream");
        pcm.pop_front();
    }
    void load() {
#ifdef TRANSPORT_TEST
        std::lock_guard<std::mutex> g(mu);
        backend = "TEST · PCM"; ready = true;
#else
#ifdef PHONE_HTP
        const auto config = phone_backends();
        const int count = config.llm_sessions;
        if (config.mode != phone_resource::OFF)
            phone_resource::registry().ddr.configure(std::getenv("OMNI_DDR_COUNTERS"));
#else
        const PhoneBackends config;
        const int count = 0;
#endif
        common_init();
#ifdef PHONE_HTP
        for (int d=0; d<count; ++d) {
            std::string name = "HTP" + std::to_string(d);
            auto dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev || std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "HTP"))
                throw std::runtime_error(name + " 不可用，请检查 V81 库和 FastRPC 日志");
            params.devices.push_back(dev);
            params.tensor_split[d] = 1.f;
        }
        params.devices.push_back(nullptr);
        params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        params.n_gpu_layers = count==2 ? 99 : 14;
        params.use_mmap = false;
        if (config.tts_session >= 0) {
            auto dev = ggml_backend_dev_by_name(config.tts_device.c_str());
            if (!dev || std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "HTP"))
                throw std::runtime_error(config.tts_device + " TTS 会话不可用；检查 FastRPC，或显式使用 --tts-backend cpu");
        }
#else
        params.n_gpu_layers = 0;
        params.devices = {nullptr};
#endif
        params.model.path = "models/MiniCPM-o-4_5-Q4_0.gguf";
        params.apm_model = "models/audio/MiniCPM-o-4_5-audio-F16.gguf";
        params.tts_model = "models/tts/MiniCPM-o-4_5-tts-F16.gguf";
        params.n_ctx = 4096;
        params.n_batch = params.n_ubatch = 256;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 4;
        params.sampling.seed = 42;
        const std::string ref = "assets/ref.wav";
        for (const auto & path : {params.model.path,params.apm_model,params.tts_model,ref})
            if (access(path.c_str(),R_OK)) throw std::runtime_error("缺少文件 " + path);
        fprintf(stderr,"PHONE_TTS_CONFIG build=%s device=%s gpu_layers=%d llm_sessions=%d total_sessions=%d token2wav=cpu\n",
                phone_build,config.tts_device.c_str(),config.tts_layers,count,config.npu_sessions);
        // Argument 5 controls the TTS Transformer; argument 6 is Token2Wav.
        // llama_init_tts uses OMNI_TTS_DEVICE to isolate TTS from LLM sessions.
        ctx = omni_init(&params, 1, true, "models/tts", config.tts_layers, "cpu", true, nullptr, nullptr, "work");
        if (!ctx || !ctx->ctx_tts_llama || !ctx->token2wav_initialized || !ctx->token2wav_session
                || !ctx->projector.initialized || ctx->use_python_token2wav)
            throw std::runtime_error("模型、投影层或 Token2Wav 初始化失败");
        ctx->async = true;
        ctx->ref_audio_path = ref;
        ctx->audio_output_cb = [this](const float *f,int n,int sr,bool end) {output(f,n,sr,end);};
        if (!omni_duplex_session_begin(ctx,ref,"work") || ctx->n_keep <= 0)
            throw std::runtime_error("无法初始化双工语音会话");
        for (int i=0; i<count; i++)
            if (!duplex_htp_count(i))
                throw std::runtime_error("HTP" + std::to_string(i) + " 未检测到主模型 Q4_0 矩阵计算，请检查 DSP 日志");
        std::lock_guard<std::mutex> g(mu);
        sessions=count;
        execution=config;
        phone_resource::start(config.mode, ctx->ctx_llama, ctx->ctx_tts_llama, count, config.tts_session);
        backend=count==2 ? "Hexagon · HTP0 + HTP1" : count==1 ? "Hexagon · HTP0" : "CPU · 开发测试";
        backend += " · TTS " + config.tts_device;
        ready=true;
        cost_counters(0,0,0,0);
        fprintf(stderr,"PHONE_READY ndev=%d htp=%llu,%llu\n",count,
            (unsigned long long)duplex_htp_count(0),(unsigned long long)duplex_htp_count(1));
#endif
    }
    void run() {
        try {
            load();
            while (!stopping) {
                OmniDuplexFrameResult r;
#ifdef TRANSPORT_TEST
                std::string data;
                {
                    std::unique_lock<std::mutex> g(mu);
                    if (!cv.wait_for(g,150ms,[&]{return !pending.empty() || stopping;})) continue;
                    if (stopping) break;
                    auto & item = *pending.begin();
                    data = read_small(item.second->path);
                    r.user_seq=item.first;
                }
                if (data.size()!=32044 || data.substr(0,4)!="RIFF") throw std::runtime_error("bad WAV");
                r.ok = true; r.is_speak = data[44]!=0; r.text = r.is_speak ? "test" : "";
                std::this_thread::sleep_for(150ms);
                finish(r);
                if (r.is_speak) {
                    std::vector<float> test(24000,0.25f);
                    output(test.data(),int(test.size()),24000,true);
                }
#else
                if (omni_duplex_wait_next_frame(ctx,&r,200)) finish(r);
                else {
                    std::lock_guard<std::mutex> g(mu);
                    if (!pending.empty() && Clock::now()-pending.begin()->second->start > 60s)
                        throw std::runtime_error("双工帧处理超时，请检查日志后重启");
                }
#endif
            }
        } catch (const std::exception & e) { fail(e.what()); }
    }
};

#include "probe.hpp"

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--probe") return phone_probe();
    if (argc != 2 || std::string(argv[1]) != "--serve") {
        fprintf(stderr,"Run from the deployment directory with --serve and a session.key\n");
        return 2;
    }
    std::signal(SIGINT,on_signal);
    std::signal(SIGTERM,on_signal);
    std::signal(SIGPIPE,SIG_IGN);
    umask(0077);
    mkdir("work",0700);
    try {
        auto key = read_small("session.key");
        if (key.size()!=48 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("bad session.key");
        Call call;
        httplib::Server server;
        server.new_task_queue = []{ return new httplib::ThreadPool(5); };
        server.set_payload_max_length(32000);
        server.set_read_timeout(5,0);
        server.set_write_timeout(5,0);
        server.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
            using R = httplib::Server::HandlerResponse;
            res.set_header("Cache-Control","no-store");
            res.set_header("X-Frame-Options","DENY");
            res.set_header("X-Content-Type-Options","nosniff");
            res.set_header("Content-Security-Policy","default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'");
            const auto origin = req.get_header_value("Origin");
            if (req.get_header_value("Host")!="127.0.0.1:8765" ||
                    (!origin.empty() && origin!="http://127.0.0.1:8765")) {
                res.status=403;
                return R::Handled;
            }
            const bool asset = req.method=="GET" && (req.path=="/" || req.path=="/app.js" ||
                req.path=="/mic.js" || req.path=="/style.css");
            if (!asset && req.get_header_value("X-Session")!=key) {
                res.status=401;
                return R::Handled;
            }
            return R::Unhandled;
        });
        auto asset = [&](std::string path, std::string file, std::string type) {
            server.Get(path,[bytes=read_small("web/"+file),type](const auto &,auto & res){
                res.set_content(bytes,type);
            });
        };
        asset("/","index.html","text/html; charset=utf-8");
        asset("/app[.]js","app.js","application/javascript; charset=utf-8");
        asset("/mic[.]js","mic.js","application/javascript; charset=utf-8");
        asset("/style[.]css","style.css","text/css; charset=utf-8");
        server.Get("/state",[&](const auto &, auto & res){res.set_content(call.snapshot(),"application/json");});
        server.Get("/audio",[&](const auto &, auto & res){call.pull(res);});
        server.Post("/interrupt",[&](const auto &, auto & res){call.cut(res);});
        server.Post("/frame",[&](const httplib::Request & req, httplib::Response & res){
            try { res.status = call.push(req.body); }
            catch (const std::exception & e) { call.fail(e.what()); res.status=500; }
        });
        if (!server.bind_to_port("127.0.0.1",8765)) throw std::runtime_error("127.0.0.1:8765 is busy");
        std::atomic<bool> done{false};
        std::thread http([&]{server.listen_after_bind(); done=true;});
        std::thread model([&]{call.run();});
        while (!done && !stopping) std::this_thread::sleep_for(100ms);
        stopping=1;
        server.stop(); http.join(); model.join();
#ifndef TRANSPORT_TEST
        if (call.ctx) omni_free(call.ctx);
#endif
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr,"PHONE_ERROR %s\n",e.what()); return 1;
    }
}
