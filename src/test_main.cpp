#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_top5(const char* label, const ink2::Inkling2Engine& eng, uint32_t row = 0) {
    uint32_t ids[5]; float vals[5];
    eng.get_top5(row, ids, vals);
    printf("[%s] top5:", label);
    for (int i = 0; i < 5; ++i) printf(" (%u, %.4f)", ids[i], vals[i]);
    printf("\n");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char* home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("INKLING_MINI_MODEL_DIR");
    std::string model_dir = env_model ? env_model : (std::string(home) + "/models/thinking-machines/Inkling-2-Mini");
    std::string metallib  = "metal/kernels_inkling2.metal";
    bool run_parity = false, run_bench = false, run_prefill = false, run_c4 = false, run_profile = false, run_profile_r10 = false, run_sweep = false;
    int draft_k = 7;
    int use_q4 = 1;
    int use_q4_layers = 1;
    int max_tokens = 128;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--metallib") && i + 1 < argc) metallib = argv[++i];
        else if (!std::strcmp(argv[i], "--parity")) run_parity = true;
        else if (!std::strcmp(argv[i], "--bench")) run_bench = true;
        else if (!std::strcmp(argv[i], "--prefill")) run_prefill = true;
        else if (!std::strcmp(argv[i], "--c4")) run_c4 = true;
        else if (!std::strcmp(argv[i], "--profile")) run_profile = true;
        else if (!std::strcmp(argv[i], "--profile-r10")) run_profile_r10 = true;
        else if (!std::strcmp(argv[i], "--sweep-k")) run_sweep = true;
        else if (!std::strcmp(argv[i], "--draft-k") && i + 1 < argc) draft_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bf16-head")) use_q4 = 0;
        else if (!std::strcmp(argv[i], "--bf16-dspark")) use_q4_layers = 0;
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    }
    if (!run_parity && !run_bench && !run_prefill && !run_c4 && !run_profile && !run_profile_r10 && !run_sweep) {
        run_parity = true;
        run_bench = true;
    }

    ink2::Inkling2Engine eng;
    if (!eng.init(model_dir, metallib, true)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }
    eng.draft_k = draft_k;
    eng.use_q4_draft_head = (use_q4 != 0);
    eng.use_q4_dspark_layers = (use_q4_layers != 0);

    if (run_profile) {
        eng.profile_breakdown();
    }
    if (run_profile_r10) {
        eng.profile_r10();
    }

    // 1. Exact golden logit parity check vs mtplx 3.1.0 Control 0
    if (run_parity) {
        const uint32_t dbg_ids[27] = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010,
            200000, 200004, 1775, 149884, 220, 68107, 196987, 220, 68169, 30,
            164896, 149899, 150239, 149876, 150107, 13, 200010
        };
        eng.reset_slot(0);
        ink2::LayerDiag diag0{};
        uint32_t t0 = eng.prefill(0, dbg_ids, 27, 0.0f, 1.0f, 0, true, &diag0);
        printf("[parity] visit L2 norms:");
        for (int i = 0; i < 8; ++i) printf(" v%u=%.3f", diag0.layer_ids[i], diag0.l2[i]);
        printf("\n");
        print_top5("parity debug", eng, 0);
        printf("[parity] golden top5: (200001, 23.4444) (200006, -6.5683) (123176, -7.4334) (193754, -7.8798) (9850, -8.1158)\n");
        (void)t0;
    }

    // 2. AR vs DSpark greedy parity + golden code_fib match + throughput benchmark
    if (run_bench) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };

        eng.reset_slot(0);
        eng.stats.reset();
        uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, false);
        std::vector<uint32_t> ar_ids = {tok};
        eng.stats.reset();
        auto ta0 = std::chrono::steady_clock::now();
        for (int i = 1; i < max_tokens && tok != 200006; ++i) {
            tok = eng.decode_step_ar(0, tok, 0.0f, 1.0f, 0, false);
            ar_ids.push_back(tok);
        }
        double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
        printf("[AR] %zu tok in %.3fs = %.2f tok/s (%.2f ms/tok)\n",
               ar_ids.size() - 1, ar_s, (ar_ids.size() - 1) / ar_s,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.calls));

        eng.reset_slot(0);
        eng.stats.reset();
        tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
        std::vector<uint32_t> ds_ids = {tok};
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        while ((int)ds_ids.size() < max_tokens && tok != 200006) {
            auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
            for (uint32_t t : em) {
                ds_ids.push_back(t);
                tok = t;
                if (t == 200006 || (int)ds_ids.size() >= max_tokens) break;
            }
        }
        double ds_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        size_t cmp_n = std::min(ar_ids.size(), ds_ids.size());
        size_t first_diff = cmp_n;
        for (size_t i = 0; i < cmp_n; ++i) {
            if (ar_ids[i] != ds_ids[i]) { first_diff = i; break; }
        }
        double acc_rate = eng.stats.draft_proposed > 0
            ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        double mean_emit = eng.stats.spec_cycles > 0
            ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
        printf("[DSpark k=%d q4=%d] %zu tok in %.3fs = %.2f tok/s | acc=%.1f%% mean_emit=%.2f | "
               "verify=%.2fms prop=%.2fms obs=%.2fms | AR_match=%zu/%zu\n",
               draft_k, use_q4, ds_ids.size() - 1, ds_s, (ds_ids.size() - 1) / ds_s,
               acc_rate, mean_emit,
               eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
               first_diff, cmp_n);
        printf("[bench] AR first16:");
        for (size_t i = 0; i < std::min<size_t>(16, ar_ids.size()); ++i) printf(" %u", ar_ids[i]);
        printf("\n");
    }

    if (run_prefill) {
        std::vector<uint32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000u + (i * 37u) % 50000u;
        eng.reset_slot(0);
        auto tp0 = std::chrono::steady_clock::now();
        (void)eng.prefill(0, p4k.data(), 4096, 0.0f, 1.0f, 0, true);
        double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        uint32_t p4ids[5]; float p4vals[5]; eng.get_top5(0, p4ids, p4vals);
        printf("[Prefill 4096] %.3fs = %.1f tok/s | top3=(%u,%.2f) (%u,%.2f) (%u,%.2f)\n",
               tp, 4096.0 / tp, p4ids[0], p4vals[0], p4ids[1], p4vals[1], p4ids[2], p4vals[2]);
        for (uint32_t plen : {8192u, 16384u}) {
            std::vector<uint32_t> px(plen);
            for (uint32_t i = 0; i < plen; ++i) px[i] = 1000u + (i * 37u) % 50000u;
            eng.reset_slot(0);
            auto tpx0 = std::chrono::steady_clock::now();
            (void)eng.prefill(0, px.data(), plen, 0.0f, 1.0f, 0, true);
            double tpx = std::chrono::duration<double>(std::chrono::steady_clock::now() - tpx0).count();
            printf("[Prefill %u] %.3fs = %.1f tok/s (barriers=%u)\n", plen, tpx, (double)plen / tpx, eng.last_fwd_barriers);
        }
    }

    if (run_c4) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        uint32_t slots[4] = {0, 1, 2, 3};
        uint32_t toks[4] = {};
        float temps[4] = {0, 0, 0, 0}, topp[4] = {1, 1, 1, 1};
        int topk[4] = {0, 0, 0, 0};
        uint32_t out[4];
        std::vector<uint32_t> ar_seq[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            auto pr = code_prompt;
            pr[12] += s; // distinct prompt per stream!
            toks[s] = eng.prefill(s, pr.data(), (uint32_t)pr.size(), 0.0f, 1.0f, 0, false);
            ar_seq[s].push_back(toks[s]);
        }
        auto tc0 = std::chrono::steady_clock::now();
        int steps = 64;
        for (int i = 0; i < steps; ++i) {
            eng.decode_step_batch(slots, toks, 4, temps, topp, topk, out);
            for (uint32_t s = 0; s < 4; ++s) { toks[s] = out[s]; ar_seq[s].push_back(out[s]); }
        }
        double tc = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        printf("[c4 AR]     %d x 4 = %d tok in %.3fs = %.2f agg tok/s (%.2f/stream)\n",
               steps, steps * 4, tc, (steps * 4) / tc, steps / tc);

        // Now Batched c4 DSpark + Multi-Stream Bayes-Optimal R* Pruner + Exact Parity Check!
        std::vector<uint32_t> ds_seq[4];
        for (uint32_t s = 0; s < 4; ++s) {
            eng.reset_slot(s);
            auto pr = code_prompt;
            pr[12] += s;
            toks[s] = eng.prefill(s, pr.data(), (uint32_t)pr.size(), 0.0f, 1.0f, 0, true);
            ds_seq[s].push_back(toks[s]);
        }
        eng.stats.reset();
        auto td0 = std::chrono::steady_clock::now();
        uint32_t em[ink2::Inkling2Engine::MAX_SLOTS][8] = {}, cnt[ink2::Inkling2Engine::MAX_SLOTS] = {};
        while (true) {
            uint32_t act_s[4], act_t[4], n_act = 0;
            float act_tm[4], act_tp[4]; int act_tk[4];
            for (uint32_t s = 0; s < 4; ++s) {
                if ((int)ds_seq[s].size() < steps + 1) {
                    act_s[n_act] = s; act_t[n_act] = toks[s];
                    act_tm[n_act] = 0.0f; act_tp[n_act] = 1.0f; act_tk[n_act] = 0;
                    n_act++;
                }
            }
            if (n_act == 0) break;
            eng.decode_step_dspark_batch(act_s, act_t, n_act, act_tm, act_tp, act_tk, em, cnt);
            for (uint32_t r = 0; r < n_act; ++r) {
                uint32_t s = act_s[r];
                for (uint32_t j = 0; j < cnt[r]; ++j) {
                    toks[s] = em[r][j];
                    if ((int)ds_seq[s].size() < steps + 1) ds_seq[s].push_back(toks[s]);
                }
            }
        }
        double td = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        int match_tot = 0, cmp_tot = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            size_t m = std::min(ar_seq[s].size(), ds_seq[s].size());
            size_t fd = m;
            for (size_t i = 0; i < m; ++i) { if (ar_seq[s][i] != ds_seq[s][i]) { fd = i; break; } }
            match_tot += (int)fd; cmp_tot += (int)m;
        }
        double acc_r = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
        printf("[c4 DSpark] %d tok in %.3fs = %.2f agg tok/s (%.2f/stream) | acc=%.1f%% | cycles=%llu | parity=%d/%d\n",
               steps * 4, td, (steps * 4) / td, steps / td, acc_r,
               (unsigned long long)eng.stats.spec_cycles, match_tot, cmp_tot);
    }

    if (run_sweep) {
        const std::vector<uint32_t> code_prompt = {
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004,
            3711, 149878, 152743, 150131, 196997, 31417, 62, 97534, 7, 97534, 8, 63,
            149890, 159490, 82, 150053, 125617, 164999, 11, 149899, 150227, 167623, 82, 11,
            149878, 156469, 1485, 149880, 150396, 193509, 152408, 13, 151737, 150130, 13, 200010
        };
        printf("\n=== DSPARK SWEEP (128 tok) ===\n");
        for (int q4l : {1, 0}) {
            eng.use_q4_dspark_layers = (q4l != 0);
            for (int k : {2, 3, 4, 5, 6, 7}) {
                eng.draft_k = k;
                eng.reset_slot(0);
                eng.stats.reset();
                uint32_t tok = eng.prefill(0, code_prompt.data(), (uint32_t)code_prompt.size(), 0.0f, 1.0f, 0, true);
                int n_gen = 1;
                eng.stats.reset();
                auto td0 = std::chrono::steady_clock::now();
                while (n_gen < max_tokens && tok != 200006) {
                    auto em = eng.decode_step_dspark(0, tok, 0.0f, 1.0f, 0);
                    for (uint32_t t : em) {
                        n_gen++; tok = t;
                        if (t == 200006 || n_gen >= max_tokens) break;
                    }
                }
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
                double acc = eng.stats.draft_proposed > 0 ? 100.0 * eng.stats.draft_accepted / eng.stats.draft_proposed : 0.0;
                double me = eng.stats.spec_cycles > 0 ? (double)eng.stats.tokens_emitted / eng.stats.spec_cycles : 0.0;
                printf("  [q4L=%d k=%d] %.2f tok/s | acc=%.1f%% emit=%.2f | ver=%.2fms prop=%.2fms obs=%.2fms\n",
                       q4l, k, (n_gen - 1) / dt, acc, me,
                       eng.stats.total_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_prop_ms / std::max<uint64_t>(1, eng.stats.spec_cycles),
                       eng.stats.dspark_obs_ms / std::max<uint64_t>(1, eng.stats.spec_cycles));
            }
        }
    }

    return 0;
}
