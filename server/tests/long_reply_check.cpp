// decodes one fixed token sequence one token at a time, with a fusion off, off again and on, and compares the logits
#include "llama.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    const char * path = argv[1]; const char * flag = argv[3]; const int N = atoi(argv[4]);
    std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf(); std::string text = ss.str();
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mp); if (!model) return 1;
    const llama_vocab * v = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(v);
    std::vector<llama_token> tok(text.size() + 8);
    int nt = llama_tokenize(v, text.c_str(), text.size(), tok.data(), tok.size(), true, false);
    if (nt < N) { printf("only %d tokens\n", nt); return 1; }
    int * g = (int *) dlsym(RTLD_DEFAULT, flag); if (!g) { printf("no flag %s\n", flag); return 1; }
    std::vector<float> ref; ref.reserve((size_t) N * nv);
    const int vals[3] = {0, 0, 1};
    for (int run = 0; run < 3; ++run) {
        *g = vals[run];
        auto cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = 64; cp.n_ubatch = 64; cp.no_perf = true;
        llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
        double worst = 0, t = 0; int agree = 0, ba = 0; double bs = 0, bk = 0; int bad = 0;
        printf("run %d %s=%d\n", run, flag, vals[run]);
        for (int i = 0; i < N; ++i) {
            auto a = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(&tok[i], 1))) { printf("decode failed\n"); return 1; }
            const float * l = llama_get_logits_ith(ctx, -1);
            if (i >= 20) t += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            if (run == 0) { ref.insert(ref.end(), l, l + nv); continue; }
            const float * r = ref.data() + (size_t) i * nv; int x = 0, y = 0; double d = 0, zl = 0, zr = 0, kl = 0;
            for (int k = 0; k < nv; ++k) { if (!std::isfinite(l[k])) bad++; if (l[k] > l[x]) x = k; if (r[k] > r[y]) y = k; }
            for (int k = 0; k < nv; ++k) { d += (l[k]-r[k])*(double)(l[k]-r[k]); zl += exp(l[k]-l[x]); zr += exp(r[k]-r[y]); }
            for (int k = 0; k < nv; ++k) { double p = exp(r[k]-r[y])/zr; if (p > 1e-9) kl += p*(log(p) - (l[k]-l[x]-log(zl))); }
            agree += x == y; ba += x == y; bs += sqrt(d/nv); bk += kl; worst = std::max(worst, kl);
            if ((i + 1) % 100 == 0) { printf("  tokens %4d-%4d  same top word %3d/100  logit diff %.4f  KL %.6f\n", i-98, i+1, ba, bs/100, bk/100); ba = 0; bs = bk = 0; fflush(stdout); }
        }
        printf("  %.1f tok/s", (N - 20)/t); if (run) printf(", same top word %d/%d, worst KL %.5f, non-finite %d", agree, N, worst, bad); printf("\n"); fflush(stdout);
        llama_free(ctx);
    }
    llama_model_free(model);
}
