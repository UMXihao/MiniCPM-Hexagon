#pragma once
#include "ggml-cpp.h"

// Separate process, no model or microphone. Exercise Q4_0 and F16 matmuls on the
// requested backend without a scheduler (which could retry an op on the CPU).
static void probe_device(const char * name, ggml_type weight_type = GGML_TYPE_Q4_0, int columns = 1) {
    const char * label = weight_type == GGML_TYPE_F16 ? "F16" : "Q4_0";
    const auto dev = ggml_backend_dev_by_name(name);
    if (!dev) throw std::runtime_error(std::string("missing device ") + name);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev,nullptr));
    if (!backend) throw std::runtime_error("cannot initialize backend");
    auto buft = ggml_backend_dev_buffer_type(dev);
#ifdef PHONE_HTP
    auto reg = ggml_backend_dev_backend_reg(dev);
    if (std::strcmp(ggml_backend_reg_name(reg),"HTP")) throw std::runtime_error("unexpected backend");
    if (weight_type == GGML_TYPE_Q4_0) {
    auto extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts"));
    if (!extra) throw std::runtime_error("HTP extra buffers unavailable");
    auto types = extra(dev);
    if (!types || !types[0] || !std::strstr(ggml_backend_buft_name(types[0]),"REPACK"))
        throw std::runtime_error("HTP repacking unavailable");
    buft = types[0];
    }
#endif
    const int K = weight_type == GGML_TYPE_F16 ? 768 : 4096;
    constexpr int N=128;
    ggml_context_ptr wc(ggml_init({1024*1024,nullptr,true}));
    ggml_context_ptr ac(ggml_init({1024*1024,nullptr,true}));
    if (!wc || !ac) throw std::runtime_error("ggml_init");
    auto w = ggml_new_tensor_2d(wc.get(),weight_type,K,N);
    auto x = ggml_new_tensor_2d(ac.get(),GGML_TYPE_F32,K,columns);
    auto y = ggml_mul_mat(ac.get(),w,x);
    ggml_set_name(w,"probe.weight");
    ggml_set_name(x,"probe.input");
    ggml_set_name(y,"probe.output");
    ggml_set_input(x);
    ggml_set_output(y);
    auto graph = ggml_new_graph_custom(ac.get(),16,false);
    ggml_build_forward_expand(graph,y);
    ggml_backend_buffer_ptr wb(ggml_backend_alloc_ctx_tensors_from_buft(wc.get(),buft));
    ggml_backend_buffer_ptr ab(ggml_backend_alloc_ctx_tensors(ac.get(),backend.get()));
    if (!wb || !ab) throw std::runtime_error("probe allocation failed");
    ggml_backend_buffer_set_usage(wb.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(ab.get(),GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (!ggml_backend_dev_supports_op(dev,y)) throw std::runtime_error(std::string(label) + " matmul unsupported");
    std::vector<float> input(K*columns), rows(K*N), result(N*columns), expected(N*columns);
    for (int j=0;j<columns;j++)
        std::fill_n(input.data()+j*K,K,float(j+1)/columns);
    for (int i=0;i<N;i++) {
        const float value = (i&1 ? -1.f : 1.f) * (1+i%8)/8.f;
        std::fill_n(rows.data()+i*K,K,value);
        for (int j=0;j<columns;j++) expected[j*N+i] = value*K*float(j+1)/columns;
    }
    if (weight_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(rows.size());
        ggml_fp32_to_fp16_row(rows.data(),half.data(),int64_t(rows.size()));
        ggml_backend_tensor_set(w,half.data(),0,ggml_nbytes(w));
    } else {
        std::vector<uint8_t> quant(ggml_nbytes(w));
        if (ggml_quantize_chunk(weight_type,rows.data(),quant.data(),0,N,K,nullptr)!=quant.size())
            throw std::runtime_error("quantization failed");
        ggml_backend_tensor_set(w,quant.data(),0,quant.size());
    }
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    ggml_backend_tensor_set(y,result.data(),0,ggml_nbytes(y));
    if (ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("backend computation failed");
    ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
    float err=0;
    for (int i=0;i<N*columns;i++) {
        if (!std::isfinite(result[i])) throw std::runtime_error("nonfinite result");
        err=std::max(err,std::abs(result[i]/expected[i]-1.f));
    }
    if (err>.03f) throw std::runtime_error("GEMV relative error exceeds 3%");
    printf("PROBE_OK %s %s %dx%d M=%d max_relative_error=%.6f\n",name,label,K,N,columns,double(err));
    fflush(stdout);
}

static int phone_probe() {
    try {
#ifdef PHONE_HTP
        const auto config = phone_backends();
        for (int i=0;i<config.llm_sessions;i++) {
            const std::string name = "HTP" + std::to_string(i);
            probe_device(name.c_str());
        }
        if (config.tts_session >= 0) {
            probe_device(config.tts_device.c_str(),GGML_TYPE_F16,1);
            probe_device(config.tts_device.c_str(),GGML_TYPE_F16,8);
        }
#else
        probe_device("CPU");
        probe_device("CPU",GGML_TYPE_F16,1);
        probe_device("CPU",GGML_TYPE_F16,8);
#endif
        return 0;
    } catch(const std::exception & e) {
        fprintf(stderr, "PROBE_FAILED %s\n",e.what());
        return 1;
    }
}
