#pragma once
// Android static link wrappers. Other executables keep the upstream symbols.
// A decode can enqueue asynchronous work. Drain it in every measured mode,
// before releasing the gate, so both sides use the same completion boundary.
extern "C" int32_t __real_llama_decode(llama_context *, llama_batch);
extern "C" int32_t __wrap_llama_decode(llama_context * ctx, llama_batch batch) {
    const auto mod = phone_resource::decoder(ctx);
    if (mod == phone_resource::COUNT) return __real_llama_decode(ctx,batch);
    phone_resource::Span span(mod, batch.n_tokens);
    const int32_t rc = __real_llama_decode(ctx,batch);
    llama_synchronize(ctx);
    span.finish(rc == 0);
    return rc;
}

extern "C" enum ggml_status __real_ggml_graph_compute(ggml_cgraph *, ggml_cplan *);
extern "C" enum ggml_status __wrap_ggml_graph_compute(ggml_cgraph * graph, ggml_cplan * plan) {
    const auto rc = __real_ggml_graph_compute(graph,plan);
    auto * span = phone_resource::local_span();
    if (span && rc == GGML_STATUS_SUCCESS) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto * op = ggml_graph_node(graph,i);
            if (op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) continue;
            ++span->cpu_ops;
            span->cpu_bytes += phone_resource::matmul_bytes(op->src[0],op->src[1]);
        }
    }
    return rc;
}
