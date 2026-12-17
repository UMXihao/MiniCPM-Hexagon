// A host-only link test, exercising the production wrappers with stub kernels.
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <thread>
#include <vector>

struct llama_context { int dev; };
struct llama_batch { int n_tokens; };
struct ggml_tensor { int type; int ne[4]; int op; ggml_tensor *src[2]; };
struct ggml_cgraph { ggml_tensor * op; };
struct ggml_cplan {};
enum ggml_status { GGML_STATUS_SUCCESS, FAIL };
enum { GGML_OP_MUL_MAT = 1 };
int ggml_graph_n_nodes(ggml_cgraph *) { return 1; }
ggml_tensor * ggml_graph_node(ggml_cgraph * g, int) { return g->op; }
size_t ggml_row_size(int type, int n) { return type == 0 ? (n/32)*18 : n*4; }
extern "C" int32_t llama_decode(llama_context *, llama_batch);
extern "C" ggml_status ggml_graph_compute(ggml_cgraph *, ggml_cplan *);
static unsigned syncs = 0;
void llama_synchronize(llama_context *) { ++syncs; }

#include "phone_contention.hpp"
#include "phone_hooks.hpp"
using namespace phone_resource;
using namespace std::chrono_literals;

extern "C" void simulate_dsp(int dev) {
    Dsp b;
    b.matmul(123456,15,dev==0);
    phone_vtcm_state state{};
    state.pending.requested = 8192;
    phone_vtcm_acquired(&state,5);
    phone_vtcm_acquired(&state,11);
    phone_vtcm_requested(&state);
    phone_vtcm_hvx(&state,2048);
    phone_vtcm_hvx(&state,1024);
    auto v = phone_vtcm_take(&state,4096);
    assert(v.acquires==2 && v.acquire_us==16 && v.longest_us==11 && v.callbacks==1);
    assert(v.hvx_peak==2048 && v.hvx_ops==2);
    auto next = phone_vtcm_take(&state,4096);
    assert(!next.acquires && !next.callbacks && !next.hvx_peak && next.requested==8192);
    completed(dev,b,v);
}

static void ddr_test(const char * file) {
    DdrCounters c;
    uint64_t bytes = 0;
    assert(DdrCounters::parse("123\n",bytes) && bytes==123);
    for (const char * bad : {"","-1", "1MB","3 7", "18446744073709551616"})
        assert(!DdrCounters::parse(bad,bytes));
    c.count = 1;
    c.paths[0] = file;
    std::ofstream(file) << "100\n";
    auto a = c.read();
    std::ofstream(file) << "350\n";
    auto b = c.read();
    assert(c.delta(a,b,bytes) && bytes==250);
    assert(!c.delta(b,a,bytes));
    c.count = 2;
    a.values[1] = 999;
    b.values[1] = 998;
    assert(!c.delta(a,b,bytes));
    b.values[1] = 1020;
    assert(c.delta(a,b,bytes) && bytes==271);
    a.values[1] = 0;
    b.values[1] = UINT64_MAX;
    assert(!c.delta(a,b,bytes));
    std::ofstream(file) << "oops\n";
    assert(!c.read().ok);
}

static void gate_test() {
    for (int i=OFF; i<=GATE_ALL; ++i) {
        Mode mode=Mode(i);
        assert(parse_mode(mode_name(mode)) == mode);
        assert(Gate::selected(mode,LLM) == (i>=GATE_TTS));
        assert(Gate::selected(mode,TTS) == (mode==GATE_ALL || mode==GATE_TTS));
        assert(Gate::selected(mode,APM) == (mode==GATE_ALL || mode==GATE_APM));
        assert(Gate::selected(mode,VOC) == (mode==GATE_ALL || mode==GATE_VOC));
    }
    bool invalid = false;
    try { parse_mode("bad"); } catch (const std::exception &) { invalid=true; }
    assert(invalid);
    Gate gate;
    // Joining a second peer must not block behind a running peer.
    gate.enter(APM);
    std::thread peer([&]{gate.enter(VOC);gate.leave(VOC);});
    peer.join();
    gate.leave(APM);
    std::atomic<int> alive[2]{};
    std::vector<std::thread> threads;
    for (int i=0;i<4;++i) threads.emplace_back([&,i]{
        const int side = i!=0;
        for (int j=0;j<200;++j) {
            gate.enter(Module(i));
            ++alive[side];
            assert(!alive[1-side]);
            std::this_thread::yield();
            --alive[side];
            gate.leave(Module(i));
        }
    });
    for (auto & t:threads) t.join();
}

int main(int argc,char **argv) {
    assert(argc==2);
    ddr_test(argv[1]);
    gate_test();
    llama_context a{0}, b{1}, other{-1};
    assert(llama_decode(&a,{1})==0 && syncs==0);
    start(GATE_TTS,&a,&b,1,1);
    assert(llama_decode(&other,{1})==0 && syncs==0);
    {
        FrameStep step("decode",7);
        assert(llama_decode(&a,{1})==0 && syncs==1);
    }
    assert(current_step().frame==-1);
    assert(llama_decode(&b,{2})==0 && syncs==2);
    assert(llama_decode(&b,{0})==-2 && syncs==3);
    assert(!local_span());
    ggml_tensor w{0,{32,128,1,1},0,{}};
    ggml_tensor x{1,{32,2,4,2},0,{}};
    ggml_tensor dst{1,{128,2,4,2},GGML_OP_MUL_MAT,{&w,&x}};
    ggml_cgraph g{&dst};
    {
        Span scope(APM);
        assert(ggml_graph_compute(&g,nullptr)==GGML_STATUS_SUCCESS);
        assert(scope.cpu_ops==1 && scope.cpu_bytes==128*18+32*2*4*2*4+128*2*4*2*4);
        ggml_cplan fail;
        assert(ggml_graph_compute(&g,&fail)==FAIL && scope.cpu_ops==1);
        std::this_thread::sleep_for(1ms);
        scope.finish(true);
    }
    {
        Span scope(VOC);
        std::this_thread::sleep_for(1ms);
        scope.finish(true);
    }
    auto & r = registry();
    assert(r.finished[LLM]==1 && r.finished[TTS]==2 && r.unassigned==0);
    assert(r.devices[0].qbytes==123456 && r.devices[1].bytes==123456 && !r.devices[1].qbytes);
    simulate_dsp(0);
    assert(r.unassigned==1);
    return 0;
}
