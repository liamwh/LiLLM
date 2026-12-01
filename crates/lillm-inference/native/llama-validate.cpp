// Independent subprocess validator for the pinned llama.cpp build. Rust owns
// export, invocation, bounded input construction, parity and publication.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <csignal>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <ggml-backend.h>
#include <llama.h>

#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

namespace {
constexpr uint32_t max_text = 4096;
constexpr uint32_t max_context = 128;
constexpr uint32_t max_probes = 16;
constexpr uint32_t max_scores = 8 * 1024 * 1024;
constexpr std::array<char, 4> request_magic{'L', 'L', 'V', '1'};
constexpr std::array<char, 4> response_magic{'L', 'L', 'R', '1'};

uint32_t read_u32(std::istream & in) {
    std::array<unsigned char, 4> b{};
    if (!in.read(reinterpret_cast<char *>(b.data()), b.size())) {
        throw std::runtime_error("truncated request integer");
    }
    return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
}

void write_u32(std::ostream & out, uint32_t x) {
    for (unsigned i = 0; i < 32; i += 8) {
        out.put(static_cast<char>((x >> i) & 255));
    }
}

void write_u64(std::ostream & out, uint64_t x) {
    write_u32(out, static_cast<uint32_t>(x));
    write_u32(out, static_cast<uint32_t>(x >> 32));
}

void write_tokens(std::ostream & out, const std::vector<llama_token> & tokens) {
    write_u32(out, tokens.size());
    for (const auto token : tokens) {
        write_u32(out, token);
    }
}

std::vector<llama_token> tokenise(const llama_vocab * vocab, const std::string & text, bool special) {
    // Each ordinary token consumes at least one byte, and automatic BOS/EOS is off.
    std::vector<llama_token> tokens(text.size());
    const auto n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, special);
    if (n <= 0) {
        throw std::runtime_error("tokenisation returned empty or exceeded its byte bound");
    }
    tokens.resize(n);
    return tokens;
}

std::string detokenise(const llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text(max_text, '\0');
    const auto n = llama_detokenize(vocab, tokens.data(), tokens.size(), text.data(), text.size(), false, special);
    if (n < 0) {
        throw std::runtime_error("decoded text exceeds its bound");
    }
    text.resize(n);
    return text;
}

using Clock = std::chrono::steady_clock;
uint64_t decode(llama_context * ctx, llama_batch_ext * batch,
                const llama_token * tokens, uint32_t count, uint32_t offset) {
    llama_batch_ext_clear(batch);
    for (uint32_t i = 0; i < count; ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const auto pos = static_cast<llama_pos>(i + offset);
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &pos)
                      || !llama_batch_ext_set_output_logits(batch, index, true)) {
            throw std::runtime_error("cannot construct bounded CPU batch");
        }
    }
    const auto start = Clock::now();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("llama.cpp CPU decode failed");
    }
    llama_synchronize(ctx);
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

llama_token write_row(std::ostream & out, llama_context * ctx, uint32_t row, uint32_t vocab_len) {
    const auto * scores = llama_get_logits_ith(ctx, row);
    if (scores == nullptr) {
        throw std::runtime_error("llama.cpp did not return the requested logit row");
    }
    for (uint32_t i = 0; i < vocab_len; ++i) {
        if (!std::isfinite(scores[i])) {
            throw std::runtime_error("llama.cpp returned nonfinite logits");
        }
        write_u32(out, std::bit_cast<uint32_t>(scores[i]));
    }
    // max_element returns the lowest ID on a tie, as does the native oracle.
    return static_cast<llama_token>(std::max_element(scores, scores + vocab_len) - scores);
}

void run(const char * model_path, const char * request_path, const char * response_path) {
    std::ifstream in(request_path, std::ios::binary);
    std::array<char, 4> header{};
    if (!in.read(header.data(), header.size()) || header != request_magic) {
        throw std::runtime_error("unknown validation request format");
    }
    const uint32_t context = read_u32(in);
    const uint32_t vocab_len = read_u32(in);
    const uint32_t probes = read_u32(in);
    const uint32_t greedy_limit = read_u32(in);
    if (context == 0 || context > max_context || vocab_len < 263 || vocab_len > 65535
        || probes == 0 || probes > max_probes || greedy_limit > 3) {
        throw std::runtime_error("request exceeds validation bounds");
    }

    llama_backend_init();
    ggml_backend_load_all_from_path(LILLM_LLAMA_BACKENDS);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto type = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && type != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            throw std::runtime_error("validator must have only CPU backends");
        }
    }
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    model_params.devices = cpu_only;
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("llama.cpp could not load GGUF");
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    if (llama_vocab_n_tokens(vocab) != static_cast<int32_t>(vocab_len)) {
        throw std::runtime_error("model vocabulary differs from validation request");
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = context;
    cp.n_ubatch = context;
    cp.n_seq_max = 1;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = false;
    cp.op_offload = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("cannot initialise llama.cpp CPU context");
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("cannot initialise llama.cpp batch");
    }

    std::ofstream out(response_path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(response_magic.data(), response_magic.size());
    uint64_t total_scores = 0;
    uint64_t micros = 0;
    for (uint32_t i = 0; i < probes; ++i) {
        const uint32_t flags = read_u32(in);
        const uint32_t len = read_u32(in);
        if (flags > 3 || len == 0 || len > max_text) {
            throw std::runtime_error("invalid probe size or flags");
        }
        std::string text(len, '\0');
        if (!in.read(text.data(), text.size())) {
            throw std::runtime_error("truncated probe text");
        }
        const bool special = (flags & 1) != 0;
        const bool evaluate = (flags & 2) != 0;
        const auto tokens = tokenise(vocab, text, special);
        const auto decoded = detokenise(vocab, tokens, special);
        write_tokens(out, tokens);
        write_u32(out, decoded.size());
        out.write(decoded.data(), decoded.size());
        if (!evaluate) {
            continue;
        }
        total_scores += uint64_t(tokens.size() + greedy_limit) * vocab_len;
        if (total_scores > max_scores || tokens.size() > context) {
            throw std::runtime_error("evaluation exceeds decoder input/output limits");
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        micros += decode(ctx.get(), batch.get(), tokens.data(), tokens.size(), 0);
        llama_token best = LLAMA_TOKEN_NULL;
        for (uint32_t row = 0; row < tokens.size(); ++row) {
            best = write_row(out, ctx.get(), row, vocab_len);
        }
        for (uint32_t step = 0; step < greedy_limit && tokens.size() + step < context; ++step) {
            write_u32(out, best);
            if (best == llama_vocab_eos(vocab) || best == llama_vocab_eot(vocab)) {
                break;
            }
            // Greedy scores are written only for steps beyond the prompt's last
            // logit row; their count is separately encoded by the wrapper.
            if (step + 1 == greedy_limit || tokens.size() + step + 1 == context) {
                break;
            }
            micros += decode(ctx.get(), batch.get(), &best, 1, tokens.size() + step);
            best = write_row(out, ctx.get(), 0, vocab_len);
        }
    }
    if (in.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected trailing validation request data");
    }
    write_u64(out, micros);
    out.close();
}

void bind_parent(const char * value) {
    const std::string text(value);
    int parent = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), parent);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || parent <= 1) {
        throw std::runtime_error("invalid validator parent PID");
    }
#ifdef __linux__
    // Close the spawn/exec race: if the parent died before prctl, getppid
    // now differs. SIGKILL covers parent death after the registration.
    if (prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0) != 0) {
        throw std::runtime_error("cannot set validator parent-death signal");
    }
#endif
    if (getppid() != parent) {
        throw std::runtime_error("validator parent no longer exists");
    }
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 3) {
            throw std::runtime_error("missing validator parent PID or operation");
        }
        bind_parent(argv[1]);
        const std::string op(argv[2]);
        if (op == "evaluate" && argc == 6) {
            run(argv[3], argv[4], argv[5]);
        } else if (op == "quantise" && argc == 6) {
            const std::string quant(argv[5]);
            if (quant != "Q8_0" && quant != "Q4_K_M") {
                throw std::runtime_error("unsupported pinned llama quantiser");
            }
            execl(LILLM_LLAMA_BACKENDS "/llama-quantize", "llama-quantize",
                  "--max-buffer-size", "32", argv[3], argv[4], argv[5], "1", nullptr);
            throw std::runtime_error("cannot exec pinned llama-quantize");
        } else if (op == "version" && argc == 3) {
            execl(LILLM_LLAMA_BACKENDS "/llama-completion", "llama-completion", "--version", nullptr);
            throw std::runtime_error("cannot exec pinned llama-completion");
        } else {
            throw std::runtime_error("unknown validator operation or incorrect argument count");
        }
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
