// ============================================================================
// inkling2-mini-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for
// thinking-machines/Inkling-2-Mini (NVFP4+MXFP8 + Block-8 DFlash2 / DSpark)
// Move 37 Round 5:
//   - Zero Python / Zero GIL / Zero ctypes in hot decode & SSE loop!
//   - Parallel Cold Start (BpeDetokenizer + tokenizer_helper + Metal weights)
//   - c8 Continuous Batching (MAX_SLOTS=8 on >=60 GiB Macs, PREFIX_SLOT=7)
//   - Single-Pass <|end_message|> Prefix Checkpoint (emit-before-snapshot TTFT)
//   - MTPLX 3.1.0 Neutral-Default Fast-Path (min_p=0, rep_pen=1.0, logit_bias={})
//   - OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health, /stats)
//     + Anthropic (/v1/messages NS+SSE) + tool_calls compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ink2;

static constexpr uint32_t TOK_USER             = 200000u;
static constexpr uint32_t TOK_MODEL            = 200001u;
static constexpr uint32_t TOK_SYSTEM           = 200002u;
static constexpr uint32_t TOK_CONTENT_TEXT     = 200004u;
static constexpr uint32_t TOK_EOS              = 200006u;
static constexpr uint32_t TOK_CONTENT_THINK    = 200008u;
static constexpr uint32_t TOK_END_MESSAGE      = 200010u;
static constexpr uint32_t TOK_INVOKE_TOOL_JSON = 200049u;
static constexpr uint32_t TOK_INVOKE_TOOL_TEXT = 200057u;

static inline bool is_stop_id(uint32_t t) {
    return t == TOK_EOS;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> ids;
    bool stream = false;
    bool include_usage = false;
    bool is_neutral = true;
    bool had_explicit_seed = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
    std::string model;
};

struct TokenizerWorker {
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerWorker() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0) return false;
        if (pipe(p_out) != 0) {
            close(p_in[0]); close(p_in[1]);
            return false;
        }
        fcntl(p_in[0],  F_SETFD, FD_CLOEXEC);
        fcntl(p_in[1],  F_SETFD, FD_CLOEXEC);
        fcntl(p_out[0], F_SETFD, FD_CLOEXEC);
        fcntl(p_out[1], F_SETFD, FD_CLOEXEC);

        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, p_in[0], STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&fa, p_out[1], STDOUT_FILENO);

        pid_t pid = -1;
        char* const argv[] = {
            const_cast<char*>(py_bin.c_str()),
            const_cast<char*>(helper_script.c_str()),
            const_cast<char*>(model_dir.c_str()),
            nullptr
        };
        int rc = posix_spawn(&pid, py_bin.c_str(), &fa, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        close(p_in[0]);
        close(p_out[1]);
        if (rc != 0 || pid <= 0) {
            close(p_in[1]);
            close(p_out[0]);
            return false;
        }
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            return false;
        }
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    bool roundtrip_locked(const std::string& line, std::string& resp) {
        if (to_child_ < 0 || !from_fp_) return false;
        if (!write_all(to_child_, line.data(), line.size())) return false;
        char* lbuf = nullptr;
        size_t cap = 0;
        ssize_t n = getline(&lbuf, &cap, from_fp_);
        if (n > 0) resp.assign(lbuf, (size_t)n);
        free(lbuf);
        return !resp.empty();
    }
};

// Move 37 R10: 8-Worker Pre-Warmed TokenizerPool + C++ Exact-Body LRU Cache (0.01ms hit, 8x burst parallelism!)
class TokenizerClient {
public:
    static constexpr int N_WORKERS = 8;
    static constexpr size_t CACHE_CAP = 128;
    TokenizerWorker workers_[N_WORKERS];
    std::atomic<uint32_t> rr_{0};
    int n_active_ = 0;
    std::mutex cache_mu_;
    std::list<std::pair<std::string, ParsedPrompt>> cache_lru_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        std::atomic<bool> ok[N_WORKERS];
        std::thread ths[N_WORKERS];
        for (int i = 0; i < N_WORKERS; ++i) {
            ok[i].store(false);
            ths[i] = std::thread([&, i]() {
                ok[i].store(workers_[i].start(py_bin, helper_script, model_dir));
            });
        }
        int good = 0;
        for (int i = 0; i < N_WORKERS; ++i) {
            ths[i].join();
            if (ok[i].load()) ++good;
        }
        n_active_ = good;
        if (good != N_WORKERS) {
            fprintf(stderr, "[http] TokenizerPool started %d/%d workers\n", good, N_WORKERS);
            return false;
        }
        fprintf(stderr, "[http] Prompt TokenizerPool READY (%d pre-warmed workers)\n", N_WORKERS);
        return true;
    }

    void stop() {
        for (int i = 0; i < N_WORKERS; ++i) workers_[i].stop();
        n_active_ = 0;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        const bool cacheable_body = (raw_body.size() <= 262144u);
        std::string ckey;
        if (cacheable_body) {
            ckey.reserve(raw_body.size() + 16);
            ckey.append(endpoint);
            ckey.push_back('\0');
            ckey.append(raw_body);
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = cache_lru_.begin(); it != cache_lru_.end(); ++it) {
                if (it->first == ckey) {
                    ParsedPrompt hit = it->second;
                    if (it != cache_lru_.begin()) cache_lru_.splice(cache_lru_.begin(), cache_lru_, it);
                    if (!hit.had_explicit_seed && hit.temperature > 1e-6f) {
                        hit.seed = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull;
                    }
                    return hit;
                }
            }
        }

        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 48);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        uint32_t start_w = rr_.fetch_add(1u, std::memory_order_relaxed) % (uint32_t)N_WORKERS;
        int picked = -1;
        for (int k = 0; k < N_WORKERS; ++k) {
            int idx = (int)((start_w + (uint32_t)k) % (uint32_t)N_WORKERS);
            if (workers_[idx].mu_.try_lock()) {
                picked = idx;
                break;
            }
        }
        if (picked < 0) {
            picked = (int)start_w;
            workers_[picked].mu_.lock();
        }
        bool ok_io = workers_[picked].roundtrip_locked(line, resp);
        workers_[picked].mu_.unlock();

        if (!ok_io || resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.find("\"error\"") != std::string::npos) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        // Fast inline ASCII integer array parser (5x faster than std::strtoul on 16K prompts!)
        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(resp.size() / 6 + 16);
        const char* s = resp.c_str();
        const size_t slen = resp.size();
        while (p < slen) {
            char c = s[p];
            if (c == ']') break;
            if (c >= '0' && c <= '9') {
                uint32_t v = 0u;
                do {
                    v = v * 10u + (uint32_t)(s[p] - '0');
                    ++p;
                } while (p < slen && s[p] >= '0' && s[p] <= '9');
                res.ids.push_back(v);
            } else {
                ++p;
            }
        }
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("include_usage")) != std::string::npos) res.include_usage = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("is_neutral")) != std::string::npos) res.is_neutral = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
            res.had_explicit_seed = true;
        } else {
            res.had_explicit_seed = false;
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            BpeDetokenizer::parse_json_string(resp, p, res.model);
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        if (res.ok && cacheable_body && res.ids.size() <= 65536u) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            cache_lru_.emplace_front(std::move(ckey), res);
            if (cache_lru_.size() > CACHE_CAP) cache_lru_.pop_back();
        }
        return res;
    }
};

// ============================================================================
// Inkling-2 O(1) Token-ID State Machine (Thinking / Text / Tool Call JSON)
// ============================================================================
struct InklingTokenState {
    enum Mode { IDLE, HEADER, THINKING, TEXT, TOOL_JSON, TOOL_TEXT };
    Mode mode = IDLE;
    StreamDetok think_detok;
    StreamDetok text_detok;
    StreamDetok tool_detok;
    std::string tool_buf;
    std::vector<std::string> completed_tool_jsons;

    void feed(uint32_t tid, const BpeDetokenizer& detok, std::string& out_think, std::string& out_text) {
        if (tid == TOK_MODEL) {
            flush_current(out_think, out_text);
            mode = HEADER;
            return;
        }
        if (tid == TOK_CONTENT_THINK) {
            flush_current(out_think, out_text);
            mode = THINKING;
            return;
        }
        if (tid == TOK_CONTENT_TEXT) {
            flush_current(out_think, out_text);
            mode = TEXT;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_JSON) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_JSON;
            return;
        }
        if (tid == TOK_INVOKE_TOOL_TEXT) {
            flush_current(out_think, out_text);
            tool_buf.clear();
            tool_detok.clear();
            mode = TOOL_TEXT;
            return;
        }
        if (tid == TOK_END_MESSAGE) {
            flush_current(out_think, out_text);
            if (mode == TOOL_JSON && !tool_buf.empty()) {
                completed_tool_jsons.push_back(tool_buf);
                tool_buf.clear();
            }
            mode = IDLE;
            return;
        }
        if (tid >= 200000u) return;
        if (mode == HEADER) return;

        const std::string& raw = detok.bytes_of(tid);
        if (mode == THINKING) {
            out_think.append(think_detok.push_bytes(raw));
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.push_bytes(raw));
        } else {
            if (mode == IDLE) mode = TEXT;
            out_text.append(text_detok.push_bytes(raw));
        }
    }

    void flush_current(std::string& out_think, std::string& out_text) {
        if (mode == THINKING) {
            out_think.append(think_detok.flush());
            think_detok.clear();
        } else if (mode == TEXT) {
            out_text.append(text_detok.flush());
            text_detok.clear();
        } else if (mode == TOOL_JSON || mode == TOOL_TEXT) {
            tool_buf.append(tool_detok.flush());
            tool_detok.clear();
        }
    }
};

// ============================================================================
// Request / Event Queue between HTTP I/O Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    uint32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<uint32_t> prompt_ids;
    bool is_multimodal = false;
    std::vector<int32_t> mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool is_neutral = true;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    uint32_t last_tok = 0;
    bool dspark_ready = true;
    bool exact_t0_watch = false;
    std::vector<uint32_t> exact_t0_toks;
};

class NativeEngineWorker {
public:
    Inkling2Engine* eng = nullptr;
    uint32_t max_active = 4;
    uint32_t long_active = 4;
    uint32_t xlong_active = 2;
    uint32_t prefix_slot = 3;
    Inkling2Engine::KvPoolMode cur_kv_mode = Inkling2Engine::KV_LONG_32K;
    bool compact_mode = false;
    bool enable_dspark = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> prefix_tokens;
    std::vector<uint32_t> slot_prefix_toks[Inkling2Engine::MAX_SLOTS];
    int pending_ckpt_slot = -1;
    uint32_t pending_ckpt_len = 0u;
    std::vector<uint32_t> pending_ckpt_toks;

    void flush_pending_ckpt() {
        if (pending_ckpt_slot >= 0 && pending_ckpt_len > 0u) {
            if (active.find(prefix_slot) == active.end()) {
                eng->commit_prefix_checkpoint((uint32_t)pending_ckpt_slot, prefix_slot, pending_ckpt_len);
                prefix_tokens = pending_ckpt_toks;
                slot_prefix_toks[(uint32_t)pending_ckpt_slot] = std::move(pending_ckpt_toks);
            }
            if (long_active >= 3u) {
                uint32_t backup_slot = long_active - 2u;
                if (active.find(backup_slot) == active.end()) {
                    eng->backup_exact_df2_kv(backup_slot);
                }
            }
            pending_ckpt_slot = -1;
            pending_ckpt_len = 0u;
            pending_ckpt_toks.clear();
        }
    }
    std::thread worker_thread;

    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};
    // Lock-free atomic stats snapshots for /health
    std::atomic<double> st_total_ms{0.0}, st_bank0_ms{0.0}, st_bank1_ms{0.0}, st_prop_ms{0.0};
    std::atomic<uint64_t> st_acc{0}, st_prop{0}, st_emitted{0}, st_cycles{0}, st_ng_hits{0}, st_ng_acc{0};

    void start(Inkling2Engine* e, bool dspark) {
        eng = e;
        max_active = e->n_slots;
        long_active = std::min(max_active, Inkling2Engine::LONG_SLOTS);
        xlong_active = std::min(e->xlong_slots, long_active);
        prefix_slot = (long_active > 0u) ? (long_active - 1u) : 0u;
        cur_kv_mode = Inkling2Engine::KV_LONG_32K;
        compact_mode = false;
        enable_dspark = dspark;
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void notify_inflight_zero() {
        std::lock_guard<std::mutex> lk(pend_mu);
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_total_ms.store(eng->stats.total_ms, std::memory_order_relaxed);
        st_bank0_ms.store(eng->stats.bank0_ms, std::memory_order_relaxed);
        st_bank1_ms.store(eng->stats.bank1_ms, std::memory_order_relaxed);
        st_prop_ms.store(eng->stats.dspark_prop_ms, std::memory_order_relaxed);
        st_acc.store(eng->stats.draft_accepted, std::memory_order_relaxed);
        st_prop.store(eng->stats.draft_proposed, std::memory_order_relaxed);
        st_emitted.store(eng->stats.tokens_emitted, std::memory_order_relaxed);
        st_cycles.store(eng->stats.spec_cycles, std::memory_order_relaxed);
        st_ng_hits.store(eng->ngram_hits, std::memory_order_relaxed);
        st_ng_acc.store(eng->ngram_accepted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const uint32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            uint32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            sl.last_tok = t;
            if (ev.n_toks < 128) ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        if (!finished && eng && eng->slot_pos[sl.slot_id] + 1u >= eng->active_global_ctx()) {
            finished = true;
            fin_len = true;
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    int find_free_slot(uint32_t cap) const {
        for (uint32_t s = 0; s < cap; ++s) {
            if (active.find(s) == active.end()) return (int)s;
        }
        return -1;
    }

    static uint32_t required_ctx(const std::shared_ptr<GenRequest>& r) {
        uint32_t plen = (uint32_t)r->prompt_ids.size();
        uint32_t mtok = (r->max_tokens > 0) ? (uint32_t)r->max_tokens : 1024u;
        // Keep <=24K prompts in Tier-1 32K even when clients pass huge default max_tokens (e.g. 32K..1M).
        if (plen <= Inkling2Engine::BASE_GLOBAL_CTX - 8192u) {
            return std::min<uint32_t>(plen + mtok, Inkling2Engine::BASE_GLOBAL_CTX);
        }
        return plen + std::min<uint32_t>(mtok, 8192u);
    }

    bool needs_xlong(const std::shared_ptr<GenRequest>& r) const {
        return eng && (eng->max_ctx() > Inkling2Engine::BASE_GLOBAL_CTX) &&
               (required_ctx(r) > Inkling2Engine::BASE_GLOBAL_CTX);
    }

    static bool is_compact_eligible(const std::shared_ptr<GenRequest>& r) {
        if (r->is_multimodal) return false;
        uint32_t plen = (uint32_t)r->prompt_ids.size();
        uint32_t mtok = (r->max_tokens > 0) ? (uint32_t)r->max_tokens : 1024u;
        return (plen <= 1024u) && (plen + mtok <= Inkling2Engine::GLOBAL_CTX_COMPACT - 64u);
    }

    static uint32_t choose_prefix_save_len(const std::vector<uint32_t>& pids) {
        uint32_t plen = (uint32_t)pids.size();
        if (plen < 512u) return 0u;
        // Prefer exact <|end_message|> boundary before the final turn (within 120 tokens of end so drafter ring never wraps!)
        int last_em = -1, prev_em = -1;
        for (int i = (int)plen - 1; i >= 0; --i) {
            if (pids[(size_t)i] == TOK_END_MESSAGE) {
                if (last_em < 0) last_em = i;
                else { prev_em = i; break; }
            }
        }
        if (prev_em > 0) {
            uint32_t cand = (uint32_t)prev_em + 1u;
            if (cand >= 256u && plen > cand && (plen - cand) <= 120u) {
                return cand;
            }
        }
        uint32_t fb = plen - 32u;
        return (fb >= 256u) ? fb : 0u;
    }

    bool has_prefix_hit(const std::vector<uint32_t>& pids) const {
        if (eng && eng->matches_exact_repeat(pids)) return true;
        if (!prefix_tokens.empty() && pids.size() > prefix_tokens.size() &&
            std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0)
            return true;
        return false;
    }

    void admit_pending() {
        while (true) {
            uint32_t cur_cap = (cur_kv_mode == Inkling2Engine::KV_COMPACT_2K)
                ? max_active
                : ((cur_kv_mode == Inkling2Engine::KV_XLONG)
                    ? std::max<uint32_t>(1u, eng->active_mode_slots())
                    : long_active);
            if (!active.empty() && active.size() >= cur_cap) break;
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            uint32_t wait_cap = active.empty() ? max_active : cur_cap;
            uint32_t free_cnt = (uint32_t)(wait_cap - active.size());
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty() && pending.empty() && !stop_flag.load()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Move 37 R10: Atomic accept()->TokGuard + 3ms Quiet-Burst Grace (0.000ms on c1, 100% single-wave c8..c64!)
                if (pending.size() < free_cnt &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u ||
                     (active.empty() && pending.size() >= 2u))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        active.empty() ? 120 : 12);
                    while (!stop_flag.load() && pending.size() < free_cnt && std::chrono::steady_clock::now() < deadline) {
                        if (inflight_tok.load(std::memory_order_acquire) > 0u) {
                            size_t prev_sz = pending.size();
                            pend_cv.wait_until(lk, deadline, [&]() {
                                return stop_flag.load() || pending.size() > prev_sz ||
                                       inflight_tok.load(std::memory_order_acquire) == 0u;
                            });
                        } else if (active.empty() && pending.size() >= 2u) {
                            size_t prev_sz = pending.size();
                            auto q_dl = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(3));
                            bool woke = pend_cv.wait_until(lk, q_dl, [&]() {
                                return stop_flag.load() || pending.size() > prev_sz ||
                                       inflight_tok.load(std::memory_order_acquire) > 0u;
                            });
                            if (!woke) break;
                        } else {
                            break;
                        }
                    }
                }
                if (stop_flag.load()) return;

                while (!pending.empty() && pending.front()->cancelled.load(std::memory_order_relaxed)) {
                    pending.pop_front();
                }
                if (pending.empty()) break;

                if (active.empty()) {
                    const auto& front = pending.front();
                    if (needs_xlong(front)) {
                        uint32_t need = std::min(required_ctx(front), eng->max_ctx());
                        eng->set_kv_mode(Inkling2Engine::KV_XLONG, need);
                        cur_kv_mode = eng->kv_mode;
                        compact_mode = false;
                        cur_cap = (cur_kv_mode == Inkling2Engine::KV_XLONG)
                            ? std::max<uint32_t>(1u, eng->active_mode_slots())
                            : long_active;
                    } else if ((max_active > long_active) && (pending.size() > long_active) && is_compact_eligible(front)) {
                        cur_kv_mode = Inkling2Engine::KV_COMPACT_2K;
                        compact_mode = true;
                        eng->set_kv_mode(Inkling2Engine::KV_COMPACT_2K);
                        cur_cap = max_active;
                    } else {
                        cur_kv_mode = Inkling2Engine::KV_LONG_32K;
                        compact_mode = false;
                        eng->set_kv_mode(Inkling2Engine::KV_LONG_32K);
                        cur_cap = long_active;
                    }
                    free_cnt = cur_cap;
                }

                while (!pending.empty() && to_admit.size() < free_cnt) {
                    auto r = pending.front();
                    if (r->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    if (cur_kv_mode == Inkling2Engine::KV_COMPACT_2K && !is_compact_eligible(r)) break; // Drain compact slots before running long/mm request
                    if (cur_kv_mode == Inkling2Engine::KV_LONG_32K && needs_xlong(r)) break;            // Drain 32K slots before switching to xlong pool
                    if (cur_kv_mode == Inkling2Engine::KV_XLONG && required_ctx(r) > eng->active_global_ctx() && eng->active_global_ctx() < eng->max_ctx()) break;
                    pending.pop_front();
                    to_admit.push_back(std::move(r));
                }
            }
            if (to_admit.empty()) break;

            std::vector<std::shared_ptr<GenRequest>> bat_reqs;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (!req->is_multimodal && cur_kv_mode != Inkling2Engine::KV_XLONG &&
                    plen > 0u && plen <= 256u && bat_toks + plen <= 8192u &&
                    (compact_mode || !has_prefix_hit(req->prompt_ids))) {
                    bat_reqs.push_back(std::move(req));
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(std::move(req));
                }
            }
            if (bat_reqs.size() == 1u) {
                single_reqs.insert(single_reqs.begin(), std::move(bat_reqs[0]));
                bat_reqs.clear();
            }

            // 1. Batched multi-slot cold prefill (2..64 simultaneous cold short prompts in ONE 48-visit GPU pass!)
            if (bat_reqs.size() >= 2u) {
                uint32_t n_bat = (uint32_t)bat_reqs.size();
                uint32_t sids[Inkling2Engine::MAX_SLOTS];
                float temps[Inkling2Engine::MAX_SLOTS], top_ps[Inkling2Engine::MAX_SLOTS];
                int top_ks[Inkling2Engine::MAX_SLOTS];
                uint64_t seeds[Inkling2Engine::MAX_SLOTS];
                uint32_t first_toks[Inkling2Engine::MAX_SLOTS];
                std::vector<const std::vector<uint32_t>*> prompts(n_bat);
                std::vector<ActiveSlot> sls(n_bat);

                uint32_t taken = 0u;
                for (uint32_t i = 0u; i < n_bat; ++i) {
                    int fs = -1;
                    for (uint32_t s = 0u; s < cur_cap; ++s) {
                        if (active.find(s) != active.end()) continue;
                        bool used = false;
                        for (uint32_t j = 0u; j < taken; ++j) if (sids[j] == s) { used = true; break; }
                        if (!used) { fs = (int)s; break; }
                    }
                    if (fs < 0) break;
                    uint32_t sid = (uint32_t)fs;
                    if (sid == prefix_slot) prefix_tokens.clear();
                    slot_prefix_toks[sid].clear();
                    sids[taken] = sid;
                    prompts[taken] = &bat_reqs[i]->prompt_ids;
                    temps[taken] = bat_reqs[i]->temperature;
                    top_ps[taken] = bat_reqs[i]->top_p;
                    top_ks[taken] = bat_reqs[i]->top_k;
                    seeds[taken] = bat_reqs[i]->seed;

                    ActiveSlot& sl = sls[taken];
                    sl.slot_id = sid;
                    sl.req = bat_reqs[i];
                    sl.prompt_tokens = (uint32_t)bat_reqs[i]->prompt_ids.size();
                    sl.cached_tokens = 0u;
                    sl.gen_tokens = 0u;
                    sl.dspark_ready = enable_dspark;
                    taken++;
                }
                if (taken >= 2u) {
                    flush_pending_ckpt();
                    prompts.resize(taken);
                    eng->prefill_batch_cold(sids, prompts, temps, top_ps, top_ks, seeds, enable_dspark, first_toks);
                    for (uint32_t i = 0u; i < taken; ++i) {
                        sls[i].last_tok = first_toks[i];
                        bool done_now = handle_tokens(sls[i], &first_toks[i], 1);
                        if (!done_now) active[sids[i]] = std::move(sls[i]);
                    }
                    sync_stats();
                } else {
                    for (auto& r : bat_reqs) single_reqs.push_back(std::move(r));
                }
            }

            // 2. Single-slot prefill (exact-repeat cache, prefix-cached, multimodal, long/xlong prompts, or c1)
            for (auto& req : single_reqs) {
                const auto& pids = req->prompt_ids;
                uint32_t plen = (uint32_t)pids.size();
                const bool allow_text_cache = (cur_kv_mode == Inkling2Engine::KV_LONG_32K) && !req->is_multimodal;
                int free_slot = -1;
                // Prefer zero-copy live exact_snap slot if this is an exact-repeat hit and that slot is free!
                if (allow_text_cache && eng->matches_exact_repeat(pids)) {
                    uint32_t pref_sid = eng->exact_snap.slot_id;
                    if (pref_sid < cur_cap && active.find(pref_sid) == active.end()) {
                        free_slot = (int)pref_sid;
                    }
                }
                if (free_slot < 0) free_slot = find_free_slot(cur_cap);
                if (free_slot < 0) {
                    std::lock_guard<std::mutex> lk(pend_mu);
                    pending.push_front(req);
                    break;
                }
                flush_pending_ckpt();
                uint32_t sid = (uint32_t)free_slot;
                if (sid == prefix_slot) {
                    prefix_tokens.clear();
                }

                uint32_t cached = 0u;
                uint32_t first_tok = 0u;
                bool exact_hit = false;
                std::vector<uint32_t> exact_vis_toks;
                if (allow_text_cache && sid != prefix_slot && eng->matches_exact_repeat(pids)) {
                    if (req->temperature <= 0.0f &&
                        eng->try_exact_repeat_t0_visible(sid, pids, req->max_tokens, exact_vis_toks)) {
                        exact_hit = true;
                        cached = plen;
                        first_tok = exact_vis_toks.back();
                    } else {
                        exact_hit = eng->try_exact_repeat_hit(
                            sid, pids, req->temperature, req->top_p, req->top_k, req->seed, &first_tok
                        );
                        if (exact_hit) cached = plen;
                    }
                }

                uint32_t save_len = 0u;
                if (!exact_hit) {
                    if (req->is_multimodal) {
                        // Bypass text-only prefix KV cache completely so image placeholder IDs never collide!
                        slot_prefix_toks[sid].clear();
                        eng->reset_slot(sid);
                        if (req->temperature > 0.0f) {
                            eng->rng.seed((uint32_t)req->seed);
                        }
                        first_tok = eng->prefill_embeds(
                            sid, pids.data(), plen,
                            req->mm_positions.data(), req->mm_embeds_bf16.data(),
                            (uint32_t)req->mm_positions.size(),
                            req->temperature, req->top_p, req->top_k,
                            enable_dspark, nullptr, &req->cancelled
                        );
                    } else {
                        const uint32_t* rem_ptr = pids.data();
                        uint32_t rem_len = plen;
                        if (allow_text_cache && !prefix_tokens.empty() && sid != prefix_slot &&
                            plen > (uint32_t)prefix_tokens.size() &&
                            std::memcmp(pids.data(), prefix_tokens.data(), prefix_tokens.size() * sizeof(uint32_t)) == 0) {
                            cached = (uint32_t)prefix_tokens.size();
                            // Move 37 R9: Zero-Copy Live-Slot Exact Sub-Prefix Reuse (0 GPU KV blits, <0.1 ms conv restore!)
                            bool reused = false;
                            if (slot_prefix_toks[sid].size() == cached &&
                                std::memcmp(slot_prefix_toks[sid].data(), prefix_tokens.data(), cached * sizeof(uint32_t)) == 0) {
                                reused = eng->reuse_live_slot_prefix(prefix_slot, sid, cached);
                            }
                            if (!reused) {
                                eng->copy_slot_state(prefix_slot, sid, cached);
                                slot_prefix_toks[sid] = prefix_tokens;
                            }
                            rem_ptr = pids.data() + cached;
                            rem_len = plen - cached;
                        } else {
                            slot_prefix_toks[sid].clear();
                            eng->reset_slot(sid);
                        }

                        if (allow_text_cache && cached == 0u && plen >= 512u && sid != prefix_slot && active.find(prefix_slot) == active.end()) {
                            save_len = choose_prefix_save_len(pids);
                        }
                        if (req->temperature > 0.0f) {
                            eng->rng.seed((uint32_t)req->seed);
                        }
                        first_tok = eng->prefill(
                            sid, rem_ptr, rem_len,
                            req->temperature, req->top_p, req->top_k,
                            enable_dspark, nullptr, save_len, &req->cancelled
                        );
                    }
                }

                ActiveSlot sl;
                sl.slot_id = sid;
                sl.req = req;
                sl.prompt_tokens = plen;
                sl.cached_tokens = cached;
                sl.gen_tokens = 0u;
                sl.last_tok = first_tok;
                sl.dspark_ready = enable_dspark;

                // Emit first token(s) to HTTP SSE stream IMMEDIATELY!
                bool done_now = !exact_vis_toks.empty()
                    ? handle_tokens(sl, exact_vis_toks.data(), (int)exact_vis_toks.size())
                    : handle_tokens(sl, &first_tok, 1);

                // Move 37 R10: Post-TTFT Zero-Cost Exact-Repeat Snapshot (~0.12 ms CPU memcpy, 0 GPU CB, BEFORE decode mutates convs!)
                if (!exact_hit && allow_text_cache && !req->cancelled.load(std::memory_order_relaxed) && plen >= 256u && sid != prefix_slot) {
                    eng->capture_exact_snapshot(sid, pids);
                    if (!done_now && req->temperature <= 0.0f && first_tok >= 200000u) {
                        sl.exact_t0_watch = true;
                        sl.exact_t0_toks.push_back(first_tok);
                    }
                }

                // Move 37 R7: Defer commit_prefix_checkpoint until AFTER first visible token streams (cycle 1)!
                if (save_len > 0u) {
                    if (done_now) {
                        eng->commit_prefix_checkpoint(sid, prefix_slot, save_len);
                        prefix_tokens.assign(pids.begin(), pids.begin() + save_len);
                        slot_prefix_toks[sid] = prefix_tokens;
                        if (long_active >= 3u) {
                            uint32_t backup_slot = long_active - 2u;
                            if (active.find(backup_slot) == active.end()) eng->backup_exact_df2_kv(backup_slot);
                        }
                    } else {
                        pending_ckpt_slot = (int)sid;
                        pending_ckpt_len  = save_len;
                        pending_ckpt_toks.assign(pids.begin(), pids.begin() + save_len);
                    }
                }
                sync_stats();
                if (!done_now) {
                    active[sid] = std::move(sl);
                }
            }
        }
    }

    void run() {
        mm_set_qos_interactive();
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            // Reap cancelled streams
            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) active.erase(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                if (enable_dspark && sl.dspark_ready) {
                    auto em = eng->decode_step_dspark(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k
                    );
                    sync_stats();
                    bool fin_now = (em.empty() || handle_tokens(sl, em.data(), (int)em.size()));
                    if (sl.exact_t0_watch) {
                        bool has_eos = false, has_vis = false;
                        for (uint32_t t : em) {
                            if (is_stop_id(t)) { has_eos = true; break; }
                            sl.exact_t0_toks.push_back(t);
                            if (t < 200000u) has_vis = true;
                        }
                        if (has_eos || fin_now || sl.exact_t0_toks.size() > 16u) {
                            sl.exact_t0_watch = false;
                        } else if (has_vis) {
                            eng->capture_exact_t0_visible(sid, sl.exact_t0_toks);
                            sl.exact_t0_watch = false;
                        }
                    }
                    if (pending_ckpt_slot == (int)sid && (sl.gen_tokens >= 3u || fin_now)) {
                        flush_pending_ckpt();
                    }
                    if (fin_now) {
                        active.erase(sid);
                    }
                } else {
                    uint32_t nt = eng->decode_step_ar(
                        sid, sl.last_tok, sl.req->temperature, sl.req->top_p, sl.req->top_k, false
                    );
                    sync_stats();
                    bool fin_now = handle_tokens(sl, &nt, 1);
                    if (pending_ckpt_slot == (int)sid && (sl.gen_tokens >= 3u || fin_now)) {
                        flush_pending_ckpt();
                    }
                    if (fin_now) {
                        active.erase(sid);
                    }
                }
            } else {
                uint32_t sids[Inkling2Engine::MAX_SLOTS], toks[Inkling2Engine::MAX_SLOTS];
                float temps[Inkling2Engine::MAX_SLOTS], topps[Inkling2Engine::MAX_SLOTS];
                int topks[Inkling2Engine::MAX_SLOTS];
                uint32_t n_act = 0;
                bool all_dsp = enable_dspark;
                for (auto& kv : active) {
                    if (n_act >= max_active) break;
                    sids[n_act]  = kv.first;
                    toks[n_act]  = kv.second.last_tok;
                    temps[n_act] = kv.second.req->temperature;
                    topps[n_act] = kv.second.req->top_p;
                    topks[n_act] = kv.second.req->top_k;
                    if (!kv.second.dspark_ready) all_dsp = false;
                    n_act++;
                }
                if (all_dsp) {
                    uint32_t em[Inkling2Engine::MAX_SLOTS][8] = {};
                    uint32_t cnt[Inkling2Engine::MAX_SLOTS] = {};
                    eng->decode_step_dspark_batch(sids, toks, n_act, temps, topps, topks, em, cnt);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, em[i], (int)cnt[i])) {
                            active.erase(sid);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_act; ++i) active[sids[i]].dspark_ready = false;
                    uint32_t out_toks[Inkling2Engine::MAX_SLOTS] = {};
                    eng->decode_step_batch(sids, toks, n_act, temps, topps, topks, out_toks);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = sids[i];
                        auto& sl = active[sid];
                        if (handle_tokens(sl, &out_toks[i], 1)) {
                            active.erase(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Inkling2Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    mm_sidecar::Client* mm_client = nullptr; // Lazy — 0 ms boot & 0 GiB RSS on text-only!
    std::string model_id = "Inkling-2-Mini";
    bool enable_dspark = true;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

enum HttpReadResult { HTTP_READ_OK = 0, HTTP_READ_EOF = 1, HTTP_READ_TOO_LARGE = 2 };

static constexpr size_t MAX_HTTP_HEADER_BYTES = 256ull * 1024ull;
static constexpr size_t MAX_HTTP_BODY_BYTES   = 256ull * 1024ull * 1024ull; // 256 MiB (>= 128 MiB for multi-image & 1M ctx!)

static HttpReadResult read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    std::vector<char> tmp(65536);
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) return HTTP_READ_EOF;
        buf.append(tmp.data(), (size_t)r);
        if (buf.size() > MAX_HTTP_HEADER_BYTES && buf.find("\r\n\r\n") == std::string::npos) {
            return HTTP_READ_TOO_LARGE;
        }
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return HTTP_READ_EOF;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return HTTP_READ_EOF;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return HTTP_READ_EOF;
                buf.append(tmp.data(), (size_t)r);
                if (buf.size() > MAX_HTTP_BODY_BYTES) return HTTP_READ_TOO_LARGE;
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                    if (r <= 0) return HTTP_READ_EOF;
                    buf.append(tmp.data(), (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY_BYTES) return HTTP_READ_TOO_LARGE;
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return HTTP_READ_EOF;
                buf.append(tmp.data(), (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) return HTTP_READ_TOO_LARGE;
        req.body.reserve(content_length);
        if (buf.size() >= content_length) {
            req.body.assign(buf, 0, content_length);
            buf.erase(0, content_length);
        } else {
            req.body.swap(buf);
            buf.clear();
            while (req.body.size() < content_length) {
                size_t want = std::min(tmp.size(), content_length - req.body.size());
                ssize_t r = ::recv(fd, tmp.data(), want, 0);
                if (r <= 0) return HTTP_READ_EOF;
                req.body.append(tmp.data(), (size_t)r);
            }
        }
    }
    return HTTP_READ_OK;
}

static std::string make_health_json(ServerCtx* sc) {
    double tot_ms = sc->worker->st_total_ms.load(std::memory_order_relaxed);
    double b0_ms  = sc->worker->st_bank0_ms.load(std::memory_order_relaxed);
    double b1_ms  = sc->worker->st_bank1_ms.load(std::memory_order_relaxed);
    double pr_ms  = sc->worker->st_prop_ms.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_acc.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_prop.load(std::memory_order_relaxed);
    uint64_t ngh  = sc->worker->st_ng_hits.load(std::memory_order_relaxed);
    uint64_t nga  = sc->worker->st_ng_acc.load(std::memory_order_relaxed);
    double pct    = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    bool mm_running = (sc->mm_client && sc->mm_client->is_running());
    char buf[1024];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"inkling2-mini-metal\",\"server\":\"native-cpp20\","
        "\"drafter\":\"%s\",\"dspark\":%s,\"max_slots\":%u,\"max_ctx\":%u,\"base_global_ctx\":%u,"
        "\"xlong_ctx\":%u,\"multimodal\":true,\"mm_sidecar_running\":%s,\"neutral_default_fast_path\":true,"
        "\"stats\":{\"total_ms\":%.2f,\"bank0_ms\":%.2f,\"bank1_ms\":%.2f,"
        "\"dspark_prop_ms\":%.2f,\"draft_accepted\":%llu,\"draft_proposed\":%llu,\"accept_pct\":%.2f,"
        "\"ngram_hits\":%llu,\"ngram_accepted\":%llu}}",
        json_escape(sc->model_id).c_str(), sc->eng->drafter_name(),
        sc->enable_dspark ? "true" : "false", sc->worker->max_active,
        sc->eng->max_ctx(), sc->eng->base_global_ctx(), sc->eng->xlong_ctx,
        mm_running ? "true" : "false",
        tot_ms, b0_ms, b1_ms, pr_ms, (unsigned long long)acc, (unsigned long long)prop, pct,
        (unsigned long long)ngh, (unsigned long long)nga);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    std::string esc = json_escape(sc->model_id);
    std::string out = "{\"object\":\"list\",\"data\":[{\"id\":\"" + esc +
        "\",\"object\":\"model\",\"created\":" + std::to_string(now) +
        ",\"owned_by\":\"inkling2-mini-metal\"}";
    if (sc->model_id != "thinking-machines/Inkling-2-Mini") {
        out.append(",{\"id\":\"thinking-machines/Inkling-2-Mini\",\"object\":\"model\",\"created\":")
           .append(std::to_string(now)).append(",\"owned_by\":\"inkling2-mini-metal\"}");
    }
    out.append("]}");
    return out;
}

static bool check_stop_hit(const std::string& tail, const std::vector<std::string>& stops) {
    for (const auto& st : stops) {
        if (tail.size() >= st.size() && tail.compare(tail.size() - st.size(), st.size(), st) == 0) {
            return true;
        }
    }
    return false;
}

// Parse tool call JSON produced by Inkling-2: {"name":"...","args":{...}}
static std::string format_tool_calls_json(const std::vector<std::string>& raw_calls) {
    std::string out = "[";
    for (size_t i = 0; i < raw_calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        const std::string& rc = raw_calls[i];
        std::string name;
        std::string args = "{}";
        size_t np = rc.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = rc.find(':', np);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                BpeDetokenizer::parse_json_string(rc, p, name);
            }
        }
        size_t ap = rc.find("\"args\"");
        if (ap == std::string::npos) ap = rc.find("\"arguments\"");
        if (ap != std::string::npos) {
            size_t col = rc.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(rc, p);
                if (p < rc.size() && rc[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < rc.size()) {
                        char c = rc[end++];
                        if (in_s) {
                            if (c == '\\' && end < rc.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = rc.substr(p, end - p);
                }
            }
        }
        out.append("{\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(name)).append("\",\"arguments\":\"")
           .append(json_escape(args)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct TokGuard {
    NativeEngineWorker* worker = nullptr;
    bool active = false;
    explicit TokGuard(NativeEngineWorker* w, bool already_counted = false) : worker(w), active(w != nullptr) {
        if (worker && !already_counted) worker->inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
    }
    void release() {
        if (active && worker) {
            active = false;
            if (worker->inflight_tok.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                worker->notify_inflight_zero();
            }
        }
    }
    ~TokGuard() { release(); }
};

static bool raw_body_wants_include_usage(const std::string& body) {
    size_t p = body.find("\"include_usage\"");
    if (p == std::string::npos) return false;
    p = body.find(':', p + 15);
    if (p == std::string::npos) return false;
    ++p;
    BpeDetokenizer::skip_ws(body, p);
    return body.compare(p, 4, "true") == 0;
}

// Returns: 1 = submitted greq_out, 0 = HTTP error sent cleanly, -1 = socket write error
static int build_and_submit_request(
    int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg,
    const char* tok_endpoint, const char* mm_endpoint, bool allow_multimodal,
    std::shared_ptr<GenRequest>& greq_out, bool& stream_out, bool& include_usage_out,
    std::string& req_model_out
) {
    if (allow_multimodal && sc->mm_client && mm_sidecar::has_multimodal_content(req.body)) {
        // Release text-burst guard before vision encoding so multimodal requests never stall text bursts!
        tg.release();
        // Match text-only /v1/messages contract: default to reasoning_effort="none" unless caller requests thinking.
        std::string mm_body_buf;
        const std::string* mm_body_ptr = &req.body;
        if (std::strcmp(mm_endpoint, "/v1/messages") == 0 &&
            req.body.find("\"thinking\"") == std::string::npos &&
            req.body.find("\"enable_thinking\"") == std::string::npos &&
            req.body.find("\"reasoning_effort\"") == std::string::npos) {
            size_t lb = req.body.find('{');
            if (lb != std::string::npos) {
                mm_body_buf.reserve(req.body.size() + 32);
                mm_body_buf.append(req.body, 0, lb + 1);
                mm_body_buf.append("\"enable_thinking\":false,");
                mm_body_buf.append(req.body, lb + 1, std::string::npos);
                mm_body_ptr = &mm_body_buf;
            }
        }
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(*mm_body_ptr, mm_endpoint);
        if (!mm.ok) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(mm.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
            return sent ? 0 : -1;
        }
        if (mm.seq_len == 0u || mm.seq_len >= sc->eng->max_ctx()) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Prompt length (" + std::to_string(mm.seq_len) +
                ") exceeds or equals max_ctx (" + std::to_string(sc->eng->max_ctx()) +
                ")\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
            return sent ? 0 : -1;
        }
        if (mm.num_mm_tokens > 0u && mm.hidden_size != ink2::H) {
            bool sent = send_http_json(fd, 500, "Internal Server Error",
                "{\"error\":{\"message\":\"Multimodal hidden_size mismatch\"}}", req.keep_alive);
            return sent ? 0 : -1;
        }
        int max_avail = std::max(1, (int)(sc->eng->max_ctx() - mm.seq_len));
        auto greq = std::make_shared<GenRequest>();
        greq->prompt_ids.resize(mm.input_ids.size());
        for (size_t i = 0; i < mm.input_ids.size(); ++i) {
            greq->prompt_ids[i] = (uint32_t)std::max<int32_t>(0, mm.input_ids[i]);
        }
        if (mm.num_mm_tokens > 0u) {
            greq->is_multimodal = true;
            greq->mm_positions = std::move(mm.mm_positions);
            greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
        }
        greq->max_tokens = std::clamp(mm.parsed.max_tokens, 1, max_avail);
        greq->temperature = mm.parsed.temperature;
        greq->top_p = mm.parsed.top_p;
        greq->top_k = mm.parsed.top_k;
        greq->seed = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((mm.parsed.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull);
        greq->is_neutral = true;
        greq->stop_strings = std::move(mm.parsed.stop_strings);
        stream_out = mm.parsed.stream;
        include_usage_out = raw_body_wants_include_usage(req.body);
        req_model_out = std::move(mm.parsed.model);
        greq_out = std::move(greq);
        sc->worker->submit(greq_out);
        return 1;
    }

    ParsedPrompt pp = sc->tok_client->parse_and_tokenize(req.body, tok_endpoint);
    if (!pp.ok) {
        tg.release();
        bool sent = send_http_json(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}",
            req.keep_alive);
        return sent ? 0 : -1;
    }
    if (pp.ids.empty() || pp.ids.size() >= sc->eng->max_ctx()) {
        tg.release();
        bool sent = send_http_json(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"Prompt length (" + std::to_string(pp.ids.size()) +
            ") exceeds or equals max_ctx (" + std::to_string(sc->eng->max_ctx()) +
            ")\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
        return sent ? 0 : -1;
    }
    int max_avail = std::max(1, (int)(sc->eng->max_ctx() - pp.ids.size()));
    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = std::clamp(pp.max_tokens, 1, max_avail);
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->is_neutral = pp.is_neutral;
    greq->stop_strings = std::move(pp.stop_strings);
    stream_out = pp.stream;
    include_usage_out = pp.include_usage;
    req_model_out = std::move(pp.model);
    greq_out = std::move(greq);
    sc->worker->submit(greq_out);
    tg.release();
    return 1;
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    std::shared_ptr<GenRequest> greq;
    bool want_stream = false, include_usage = false;
    std::string req_model;
    int rc = build_and_submit_request(fd, sc, req, tg, "openai", "/v1/chat/completions", true,
                                      greq, want_stream, include_usage, req_model);
    if (rc <= 0) return (rc == 0);

    std::string req_id = gen_hex_id("chatcmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (want_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string content_tail;
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string dt, dc;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    dt.clear(); dc.clear();
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty() || !dc.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"delta\":{");
                        bool need_comma = false;
                        if (first_delta) {
                            sse_batch.append("\"role\":\"assistant\"");
                            need_comma = true;
                            first_delta = false;
                        }
                        if (!dt.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                            need_comma = true;
                        }
                        if (!dc.empty()) {
                            if (need_comma) sse_batch.push_back(',');
                            sse_batch.append("\"content\":\"").append(json_escape(dc)).append("\"");
                        }
                        sse_batch.append("},\"finish_reason\":null}]}\n\n");
                        if (!dc.empty() && !greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string dt, dc;
                tstate.flush_current(dt, dc);
                if (!dt.empty() || !dc.empty()) {
                    std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (!dt.empty()) f.append("\"reasoning_content\":\"").append(json_escape(dt)).append("\"");
                    if (!dt.empty() && !dc.empty()) f.push_back(',');
                    if (!dc.empty()) f.append("\"content\":\"").append(json_escape(dc)).append("\"");
                    f.append("},\"finish_reason\":null}]}\n\n");
                    if (!send_chunk(fd, f)) return false;
                }
                break;
            }
        }
        if (!tstate.completed_tool_jsons.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                format_tool_calls_json(tstate.completed_tool_jsons) + "},\"finish_reason\":null}]}\n\n";
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        std::string fin;
        fin.reserve(384);
        fin.append("data: {\"id\":\"").append(req_id)
           .append("\",\"object\":\"chat.completion.chunk\",\"created\":")
           .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
           .append("\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"")
           .append(finish_reason).append("\"}]");
        if (include_usage) {
            fin.append(",\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
               .append(",\"completion_tokens\":").append(std::to_string(gt))
               .append(",\"total_tokens\":").append(std::to_string(pt + gt))
               .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}");
        }
        fin.append("}\n\ndata: [DONE]\n\n");
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming OpenAI
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    if (!tstate.completed_tool_jsons.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tstate.completed_tool_jsons.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tstate.completed_tool_jsons));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    std::shared_ptr<GenRequest> greq;
    bool want_stream = false, include_usage = false;
    std::string req_model;
    int rc = build_and_submit_request(fd, sc, req, tg, "completions", "/v1/completions", false,
                                      greq, want_stream, include_usage, req_model);
    if (rc <= 0) return (rc == 0);
    (void)include_usage;

    std::string req_id = gen_hex_id("cmpl-", 16);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    StreamDetok detok;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (want_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= 200000u) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        sse_batch.append("data: {\"id\":\"").append(req_id)
                                 .append("\",\"object\":\"text_completion\",\"created\":")
                                 .append(std::to_string(created)).append(",\"model\":\"")
                                 .append(esc_model).append("\",\"choices\":[{\"index\":0,\"text\":\"")
                                 .append(json_escape(d)).append("\",\"finish_reason\":null}]}\n\n");
                        if (!greq->stop_strings.empty()) {
                            tail.append(d);
                            if (tail.size() > 256) tail.erase(0, tail.size() - 256);
                            if (check_stop_hit(tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty() && !send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                break;
            }
        }
        std::string fin = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + esc_model +
            "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
            ",\"completion_tokens\":" + std::to_string(gt) +
            ",\"total_tokens\":" + std::to_string(pt + gt) + "}}\n\ndata: [DONE]\n\n";
        if (!send_chunk(fd, fin)) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= 200000u) continue;
                text_acc.append(detok.push_bytes(sc->detok->bytes_of(ev.toks[i])));
                if (!greq->stop_strings.empty() && check_stop_hit(text_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body = "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + esc_model +
        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text_acc) +
        "\",\"finish_reason\":\"" + finish_reason +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) +
        ",\"completion_tokens\":" + std::to_string(gt) +
        ",\"total_tokens\":" + std::to_string(pt + gt) + "}}";
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req, TokGuard& tg) {
    std::shared_ptr<GenRequest> greq;
    bool want_stream = false, include_usage = false;
    std::string req_model;
    int rc = build_and_submit_request(fd, sc, req, tg, "anthropic", "/v1/messages", true,
                                      greq, want_stream, include_usage, req_model);
    if (rc <= 0) return (rc == 0);
    (void)include_usage;

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_id : req_model);

    InklingTokenState tstate;
    uint32_t pt = (uint32_t)greq->prompt_ids.size(), ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (want_stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
            std::to_string(pt) + ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1; // 0 = thinking, 1 = text
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                auto emit_block = [&](int btype, const std::string& delta_str) {
                    if (delta_str.empty()) return;
                    if (btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(delta_str)).append("\"}}\n\n");
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string dt, dc;
                    tstate.feed(ev.toks[i], *sc->detok, dt, dc);
                    if (!dt.empty()) emit_block(0, dt);
                    if (!dc.empty()) {
                        emit_block(1, dc);
                        if (!greq->stop_strings.empty()) {
                            content_tail.append(dc);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            if (check_stop_hit(content_tail, greq->stop_strings)) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                }
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    // Non-streaming Anthropic
    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                tstate.feed(ev.toks[i], *sc->detok, reasoning_acc, content_acc);
                if (!greq->stop_strings.empty() && check_stop_hit(content_acc, greq->stop_strings)) {
                    greq->cancelled.store(true);
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            tstate.flush_current(reasoning_acc, content_acc);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    // Atomic accept() -> TokGuard handoff: inflight_tok was incremented right after accept() before thread spawn!
    TokGuard accept_tg(sc->worker, true /*already_counted*/);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    bool first_req = true;
    while (true) {
        HttpRequest req;
        HttpReadResult rres = read_http_request(fd, rbuf, req);
        if (rres == HTTP_READ_TOO_LARGE) {
            accept_tg.release();
            send_http_json(fd, 413, "Payload Too Large",
                "{\"error\":{\"message\":\"Request exceeds 256 MiB limit\",\"type\":\"invalid_request_error\"}}", false);
            break;
        }
        if (rres != HTTP_READ_OK) {
            accept_tg.release();
            break;
        }
        bool ok = false;
        if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/v1/completions" || req.path == "/v1/messages")) {
            TokGuard req_tg(sc->worker, first_req);
            if (first_req) { accept_tg.active = false; first_req = false; }
            if (req.path == "/v1/chat/completions") ok = handle_openai_chat(fd, sc, req, req_tg);
            else if (req.path == "/v1/completions") ok = handle_openai_completions(fd, sc, req, req_tg);
            else ok = handle_anthropic_messages(fd, sc, req, req_tg);
        } else {
            if (first_req) { accept_tg.release(); first_req = false; }
            if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
                ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
            } else if (req.method == "GET" && req.path == "/v1/models") {
                ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
            } else {
                ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
            }
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("INKLING_MINI_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/thinking-machines/Inkling-2-Mini");
    const char* env_mid = getenv("MODEL_ID");
    if (!env_mid || !env_mid[0]) env_mid = getenv("INKLING_MINI_MODEL_ID");
    std::string model_id = env_mid ? std::string(env_mid) : "Inkling-2-Mini";
    const char* env_host = getenv("HOST");
    if (!env_host || !env_host[0]) env_host = getenv("INKLING_MINI_HOST");
    std::string host = env_host ? std::string(env_host) : "0.0.0.0";
    const char* env_port = getenv("PORT");
    if (!env_port || !env_port[0]) env_port = getenv("INKLING_MINI_PORT");
    int port = env_port ? atoi(env_port) : 8001;
    const char* env_k = getenv("DRAFT_K");
    if (!env_k || !env_k[0]) env_k = getenv("INKLING_MINI_DRAFT_K");
    int draft_k = env_k ? atoi(env_k) : 7;
    bool enable_dspark = true;
    bool use_q4_head = true;
    bool use_bayes_pruner = true;
    bool use_q4_markov = false;
    std::string repo_dir = ".";
    std::string metallib;
    std::string py_bin;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--model-id" || a == "--model-name") model_id = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--draft-k") draft_k = atoi(next().c_str());
        else if (a == "--no-dspark") enable_dspark = false;
        else if (a == "--bf16-head") use_q4_head = false;
        else if (a == "--no-bayes-pruner") use_bayes_pruner = false;
        else if (a == "--q4-markov") use_q4_markov = true;
        else if (a == "--dflash2-dir") setenv("INK_DFLASH2_DIR", next().c_str(), 1);
        else if (a == "--no-dflash2") setenv("INK_NO_DFLASH2", "1", 1);
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--python") py_bin = next();
        else if (a == "--max-ctx" || a == "--context-length") setenv("INK_MAX_CTX", next().c_str(), 1);
        else if (a == "--max-tree-br") setenv("INK_MAX_TREE_BR", next().c_str(), 1);
        else if (a == "--max-tree-b") setenv("INK_MAX_TREE_B", next().c_str(), 1);
        else if (a == "--c4-max-m") setenv("INK_C4_MAX_M", next().c_str(), 1);
        else if (a == "--tree-penalty-ms") setenv("INK_TREE_PENALTY_MS", next().c_str(), 1);
    }

    if (metallib.empty()) {
        std::string pre = repo_dir + "/build/inkling2_mini.metallib";
        if (access(pre.c_str(), R_OK) == 0) metallib = pre;
        else metallib = repo_dir + "/metal/kernels_inkling2.metal";
    }
    if (py_bin.empty()) {
        const char* ep = getenv("PYTHON_BIN");
        if (ep && ep[0]) py_bin = ep;
        else py_bin = repo_dir + "/.venv/bin/python";
    }

    auto t0 = std::chrono::steady_clock::now();

    // Parallel Cold Start: load BpeDetokenizer & launch tokenizer_helper IN PARALLEL with Metal weight loading!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    bool detok_ok = false;
    bool tok_ok = false;
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread t_detok([&]() {
        detok_ok = detok.load(model_dir + "/tokenizer.json");
    });
    std::thread t_tok([&]() {
        tok_ok = tok_client.start(py_bin, helper_py, model_dir);
    });

    Inkling2Engine eng;
    bool eng_ok = eng.init(model_dir, metallib, enable_dspark);

    t_detok.join();
    t_tok.join();

    if (!detok_ok) {
        fprintf(stderr, "[http] FATAL: failed to load tokenizer.json from %s\n", model_dir.c_str());
        tok_client.stop();
        return 1;
    }
    if (!tok_ok) {
        fprintf(stderr, "[http] FATAL: failed to start tokenizer_helper.py\n");
        return 1;
    }
    if (!eng_ok) {
        fprintf(stderr, "[http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }

    eng.draft_k = draft_k;
    eng.use_q4_draft_head = use_q4_head;
    eng.use_bayes_pruner = use_bayes_pruner;
    eng.use_q4_markov = use_q4_markov;

    NativeEngineWorker worker;
    worker.start(&eng, enable_dspark);

    mm_sidecar::Config mm_cfg;
    mm_cfg.model_dir = model_dir;
    auto mm_client = std::make_unique<mm_sidecar::Client>(mm_cfg);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.mm_client = mm_client.get();
    sc.model_id = model_id;
    sc.enable_dspark = enable_dspark;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 128) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[inkling2-mini-http] Ready on http://%s:%d in %.2fs (drafter=%s, slots=%u, max_ctx=%u, base_ctx=%u, draft_k=%d, multimodal=lazy, gpu_topk=%d, ngram=%d)\n",
            host.c_str(), port, ready_s, eng.drafter_name(), eng.n_slots, eng.max_ctx(), eng.base_global_ctx(), draft_k,
            eng.use_gpu_topk ? 1 : 0, eng.use_ngram ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        worker.inflight_tok.fetch_add(1u, std::memory_order_acq_rel);
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    mm_client->stop();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
