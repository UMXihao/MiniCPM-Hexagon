// Separate translation unit to verify ld --wrap behavior.
#include <cstdint>
#include <thread>
struct llama_context { int dev; };
struct llama_batch { int n_tokens; };
struct ggml_cgraph;
struct ggml_cplan;
enum ggml_status { GGML_STATUS_SUCCESS, FAIL };
extern "C" void simulate_dsp(int);
extern "C" int32_t llama_decode(llama_context * ctx, llama_batch batch) {
    if (!batch.n_tokens) return -2;
    if (ctx->dev >= 0) std::thread(simulate_dsp,ctx->dev).join();
    return 0;
}
extern "C" ggml_status ggml_graph_compute(ggml_cgraph *, ggml_cplan * plan) {
    return plan ? FAIL : GGML_STATUS_SUCCESS;
}
