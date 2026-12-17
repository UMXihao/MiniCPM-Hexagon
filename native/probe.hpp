#pragma once
#include "ggml-cpp.h"
#include <limits>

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

// Attention-like F16 matmul: both operands have real padded row/batch strides,
// and src0 has two heads broadcast over four src1 heads and two outer batches.
// M=2 and N=5 force HVX; batched src0 forces its DDR matmul_4d path. The tensor
// buffers span about 1 MiB, but the old 16*src1->nb[1] scratch reservation was
// already 16 MiB per worker. A compact F16 GEMV probe cannot catch that defect.
static void probe_f16_ddr_strided(const char * name) {
    const auto dev = ggml_backend_dev_by_name(name);
    if (!dev) throw std::runtime_error(std::string("missing device ") + name);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev,nullptr));
    if (!backend) throw std::runtime_error("cannot initialize backend");
#ifdef PHONE_HTP
    const auto reg = ggml_backend_dev_backend_reg(dev);
    if (!reg || std::strcmp(ggml_backend_reg_name(reg),"HTP"))
        throw std::runtime_error("unexpected backend");
#endif
    constexpr int K=64, N=5, M=2, W2=2, W3=1, X2=4, X3=2;
    constexpr size_t wnb1=(K+8)*sizeof(ggml_fp16_t);
    constexpr size_t wnb2=N*wnb1+64;
    constexpr size_t wnb3=W2*wnb2+128;
    constexpr size_t xnb1=1024*1024;
    constexpr size_t xnb2=(K+4)*sizeof(float);
    constexpr size_t xnb3=X2*xnb2+64;
    constexpr size_t wbytes=K*sizeof(ggml_fp16_t)+(N-1)*wnb1+(W2-1)*wnb2+(W3-1)*wnb3;
    constexpr size_t xbytes=K*sizeof(float)+(M-1)*xnb1+(X2-1)*xnb2+(X3-1)*xnb3;
    constexpr size_t outputs=N*M*X2*X3;

    ggml_context_ptr wc(ggml_init({1024*1024,nullptr,true}));
    ggml_context_ptr ac(ggml_init({1024*1024,nullptr,true}));
    if (!wc || !ac) throw std::runtime_error("ggml_init");
    auto ws = ggml_new_tensor_1d(wc.get(),GGML_TYPE_F16,wbytes/sizeof(ggml_fp16_t));
    auto xs = ggml_new_tensor_1d(ac.get(),GGML_TYPE_F32,xbytes/sizeof(float));
    auto w = ggml_view_4d(wc.get(),ws,K,N,W2,W3,wnb1,wnb2,wnb3,0);
    auto x = ggml_view_4d(ac.get(),xs,K,M,X2,X3,xnb1,xnb2,xnb3,0);
    auto y = ggml_mul_mat(ac.get(),w,x);
    ggml_set_name(w,"probe.ddr.weight");
    ggml_set_name(x,"probe.ddr.input");
    ggml_set_name(y,"probe.ddr.output");
    ggml_set_input(x);
    ggml_set_output(y);
    auto graph = ggml_new_graph_custom(ac.get(),16,false);
    ggml_build_forward_expand(graph,y);
    // Ordinary F16 device buffer, never the quantized REPACK buffer.
    ggml_backend_buffer_ptr wb(ggml_backend_alloc_ctx_tensors_from_buft(wc.get(),ggml_backend_dev_buffer_type(dev)));
    ggml_backend_buffer_ptr ab(ggml_backend_alloc_ctx_tensors(ac.get(),backend.get()));
    if (!wb || !ab) throw std::runtime_error("F16 DDR probe allocation failed");
    ggml_backend_buffer_set_usage(wb.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(ab.get(),GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (!ggml_backend_dev_supports_op(dev,y)) throw std::runtime_error("F16 DDR strided matmul unsupported");

    // Binary fractions are exactly representable in F16. Distinct row/head/
    // batch values and nonzero padding expose accidental compact indexing.
    const auto weight_value = [](int k,int n,int h,int b) {
        return float((17*k+13*n+7*h+19*b)%37-18)/64.f;
    };
    const auto input_value = [](int k,int m,int h,int b) {
        return float((11*k+5*m+23*h+3*b)%41-20)/32.f;
    };
    std::vector<ggml_fp16_t> weights(wbytes/sizeof(ggml_fp16_t),ggml_fp32_to_fp16(-7.f));
    std::vector<float> input(xbytes/sizeof(float),13.f);
    std::vector<float> result(outputs,std::numeric_limits<float>::quiet_NaN()), expected(outputs);
    for (int b=0;b<W3;b++) for (int h=0;h<W2;h++) for (int n=0;n<N;n++) for (int k=0;k<K;k++) {
        const size_t offset=b*wnb3+h*wnb2+n*wnb1+k*sizeof(ggml_fp16_t);
        weights[offset/sizeof(ggml_fp16_t)]=ggml_fp32_to_fp16(weight_value(k,n,h,b));
    }
    for (int b=0;b<X3;b++) for (int h=0;h<X2;h++) for (int m=0;m<M;m++) {
        for (int k=0;k<K;k++) {
            const size_t offset=b*xnb3+h*xnb2+m*xnb1+k*sizeof(float);
            input[offset/sizeof(float)]=input_value(k,m,h,b);
        }
        for (int n=0;n<N;n++) {
            float sum=0;
            for (int k=0;k<K;k++)
                sum+=weight_value(k,n,h/(X2/W2),b/(X3/W3))*input_value(k,m,h,b);
            expected[n+N*(m+M*(h+X2*b))]=sum;
        }
    }
    ggml_backend_tensor_set(ws,weights.data(),0,wbytes);
    ggml_backend_tensor_set(xs,input.data(),0,xbytes);
    ggml_backend_tensor_set(y,result.data(),0,ggml_nbytes(y));
    if (ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("F16 DDR strided computation failed");
    ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
    float max_error=0;
    for (size_t i=0;i<outputs;i++) {
        if (!std::isfinite(result[i])) throw std::runtime_error("F16 DDR strided nonfinite result");
        const float error=std::abs(result[i]-expected[i]);
        max_error=std::max(max_error,error);
        if (error>0.003f+0.03f*std::abs(expected[i]))
            throw std::runtime_error("F16 DDR strided numerical mismatch at output "+std::to_string(i));
    }
    printf("PROBE_OK %s F16_DDR_STRIDED K=%d N=%d M=%d heads=%d:%d batches=%d "
           "src1_nb1=%zu max_absolute_error=%.6f\n",name,K,N,M,W2,X2,X3,xnb1,double(max_error));
    fflush(stdout);
}

static int phone_probe() {
    try {
#ifdef PHONE_HTP
        const auto config = phone_backends();
        phone_resource::start(phone_resource::TRACE,nullptr,nullptr,config.llm_sessions,config.tts_session);
        for (int i=0;i<config.llm_sessions;i++) {
            const std::string name = "HTP" + std::to_string(i);
            phone_resource::Span span(phone_resource::LLM);
            probe_device(name.c_str());
            probe_f16_ddr_strided(name.c_str());
            span.finish(true);
        }
        if (config.tts_session >= 0) {
            phone_resource::Span span(phone_resource::TTS);
            probe_device(config.tts_device.c_str(),GGML_TYPE_F16,1);
            probe_device(config.tts_device.c_str(),GGML_TYPE_F16,8);
            probe_f16_ddr_strided(config.tts_device.c_str());
            span.finish(true);
        }
        auto & resources = phone_resource::registry();
        std::lock_guard<std::mutex> guard(resources.mu);
        for (int i=0;i<config.npu_sessions;++i) {
            const auto & d = resources.devices[i];
            if (!d.batches || !d.ops || !d.requested || !d.granted || !d.ddr_ops ||
                    d.hvx_peak > d.granted || resources.unassigned)
                throw std::runtime_error("missing/invalid V3 VTCM telemetry for HTP"+std::to_string(i));
            using U = unsigned long long;
            printf("PROBE_OK HTP%d VTCM_V3 requested=%llu granted=%llu hvx_peak=%llu ddr_ops=%llu\n",
                   i,U(d.requested),U(d.granted),U(d.hvx_peak),U(d.ddr_ops));
        }
        fflush(stdout);
#else
        probe_device("CPU");
        probe_device("CPU",GGML_TYPE_F16,1);
        probe_device("CPU",GGML_TYPE_F16,8);
        probe_f16_ddr_strided("CPU");
#endif
        return 0;
    } catch(const std::exception & e) {
        fprintf(stderr, "PROBE_FAILED %s\n",e.what());
        return 1;
    }
}
