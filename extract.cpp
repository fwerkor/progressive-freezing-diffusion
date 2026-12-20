// llama.cpp b13269. Each row is the pre-output representation of a causal prefix.
#include <llama.h>
#include <ggml-backend.h>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <vector>
#include <string>
#include <cstring>
#include <cmath>

struct Capture {
    std::vector<float> h;
    static bool read(ggml_tensor* t, bool ask, void* data) {
        if (std::string(t->name)!="result_output") return false;
        if (ask) return true;
        auto* x=t->src[1];
        if (!x || x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x)) return false;
        auto& h=static_cast<Capture*>(data)->h;
        h.resize(ggml_nelements(x));
        ggml_backend_tensor_get(x,h.data(),0,h.size()*sizeof(float));
        return true;
    }
};

int main(int argc,char** argv) {
    if(argc!=6) return 1;
    ggml_backend_load_all_from_path(argv[5]);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    auto* m=llama_model_load_from_file(argv[1],mp);
    if(!m) return 2;
    auto* v=llama_model_get_vocab(m);
    std::ifstream in(argv[2]);
    std::string s((std::istreambuf_iterator<char>(in)),{});
    std::vector<llama_token> ids(s.size()+8);
    int n=llama_tokenize(v,s.data(),s.size(),ids.data(),ids.size(),false,true);
    if(n<=0) return 3;
    n=std::min(n,atoi(argv[4]));
    std::string path=argv[3];
    std::ofstream(path+".ids",std::ios::binary).write((char*)ids.data(),4*n);
    std::ofstream out(path+".f32",std::ios::binary);
    std::ofstream top(path+".top",std::ios::binary);
    Capture cap;
    auto cp=llama_context_default_params();
    const int B=256;
    cp.n_ctx=B; cp.n_batch=B; cp.n_ubatch=B;
    cp.n_threads=cp.n_threads_batch=12;
    cp.cb_eval=Capture::read; cp.cb_eval_user_data=&cap;
    auto* ctx=llama_init_from_model(m,cp);
    if(!ctx) return 4;
    std::vector<int8_t> flags(B,1);
    for(int i=0;i+B<=n;i+=B){
        llama_memory_clear(llama_get_memory(ctx),true);
        auto b=llama_batch_get_one(ids.data()+i,B);
        b.logits=flags.data();
        cap.h.clear();
        if(llama_decode(ctx,b)) return 5;
        llama_synchronize(ctx);
        std::cerr<<"rows "<<i+B<<" width "<<cap.h.size()/B<<"\n";
        if(cap.h.size()!=B*2048) return 6;
        out.write((char*)cap.h.data(),4*cap.h.size()).flush();
        for(int j=0;j<B;j++){
            float* p=llama_get_logits_ith(ctx,j);
            int best=std::max_element(p,p+llama_vocab_n_tokens(v))-p;
            top.write((char*)&best,4);
        }
        top.flush();
    }
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
}
