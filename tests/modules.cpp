#include "common.h"
#include "omni.h"
#include "audition.h"
#include "token2wav/token2wav-impl.h"
#include <cmath>
#include <cstdio>
// Small component checks. No LLM inference, no speech quality assessment.
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    common_init();
    std::string base = argv[1];
    std::string apm = base + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    auto * a = audition_init(apm.c_str(),{false,GGML_LOG_LEVEL_INFO});
    if (!a) return 3;
    auto * e = omni_audio_embed_make_with_filename(a,4,argv[2]);
    if (!e || e->n_pos!=10 || audition_n_mmproj_embd(a)!=4096) return 4;
    for (int i=0; i<40960; ++i) if (!std::isfinite(e->embed[i])) return 5;
    fprintf(stderr,"APM OK dims=%dx%d\n", e->n_pos,audition_n_mmproj_embd(a));
    omni_embed_free(e);
    audition_free(a);
    std::string t = base + "/token2wav-gguf/";
    omni::flow::Token2WavSession s;
    if (!s.init_from_prompt_cache_gguf(t+"encoder.gguf",t+"flow_matching.gguf",
            t+"flow_extra.gguf",t+"prompt_cache.gguf",t+"hifigan2.gguf","cpu","cpu",5)) return 6;
    std::vector<int32_t> codes(28,4218);
    std::vector<float> wave;
    if (!s.feed_window(codes,true,wave) || wave.empty()) return 7;
    for (float v:wave) if (!std::isfinite(v)) return 8;
    fprintf(stderr,"Token2Wav OK samples=%zu\n", wave.size());
    return 0;
}
