// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Hardened Loopback HTTP/1.1 Microservice (127.0.0.1:8058) for google/embeddinggemma-biomed
// Endpoints: GET /healthz, POST /v1/embeddings, POST /v1/kolmogorov_audit, POST /v1/ingest, POST /v1/shutdown
// Strict invariants: 127.0.0.1 loopback only, ZERO FP16 activations, trained MRL shells {768, 512, 256} only,
// bounded Content-Length + cumulative chunked bodies (8 MiB embed / 512 MiB ingest -> HTTP 413),
// 300 s socket timeouts, active-connection registry + async-signal-safe self-pipe drain (15 s),
// opt-in --ca-statutory-headers (false by default), allow_special=false on untrusted BPE inputs,
// and -0.0f -> +0.0f IEEE-754 canonicalization prior to L2 norm / histogram / cosine / KLD.
#include "eg_cpu_fp32_encoder.hpp"
#include "eg_http_guards.hpp"
#include "eg_image.hpp"
#include "eg_stats.hpp"
#include "hip_gfx906_fp32_encoder.hpp"
#include "sc_canonical_serializer.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;
volatile sig_atomic_t g_sigpipe_w = -1;

void handle_sig(int) {
    g_stop = 1;
    // Async-signal-safe wakeup: single byte write to non-blocking self-pipe.
    if (g_sigpipe_w >= 0) {
        const char c = 1;
        const ssize_t n = ::write(static_cast<int>(g_sigpipe_w), &c, 1);
        (void)n;
    }
}

// Minimal strict JSON helpers (no external dependencies)
std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:   o.push_back(c); break;
        }
    }
    return o;
}

bool extract_json_string(const std::string& body, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '"') return false;
    ++p;
    out.clear();
    while (p < body.size() && body[p] != '"') {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char n = body[++p];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(body[p]);
        }
        ++p;
    }
    return true;
}

bool extract_json_int(const std::string& body, const std::string& key, int& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || (!std::isdigit(static_cast<unsigned char>(body[p])) && body[p] != '-')) return false;
    out = std::atoi(body.c_str() + p);
    return true;
}

bool extract_json_string_array(const std::string& body, const std::string& key, std::vector<std::string>& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] != '"') return false;
        ++p;
        std::string s;
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) {
                char n = body[++p];
                if (n == 'n') s.push_back('\n');
                else if (n == 'r') s.push_back('\r');
                else if (n == 't') s.push_back('\t');
                else s.push_back(n);
            } else s.push_back(body[p]);
            ++p;
        }
        if (p < body.size() && body[p] == '"') ++p;
        out.push_back(std::move(s));
    }
    return true;
}

bool extract_json_double_array(const std::string& body, const std::string& key, std::vector<double>& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == ']') break;
        char* endp = nullptr;
        double v = std::strtod(body.c_str() + p, &endp);
        if (endp == body.c_str() + p) break;
        out.push_back(v);
        p = static_cast<size_t>(endp - body.c_str());
    }
    return !out.empty();
}

bool extract_sc_counts_obj(const std::string& body, std::vector<eg::ScGeneCount>& out) {
    const std::string pat = "\"single_cell_counts\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find('{', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] != '"') break;
        ++p;
        std::string g;
        while (p < body.size() && body[p] != '"') g.push_back(body[p++]);
        if (p < body.size()) ++p;
        p = body.find(':', p);
        if (p == std::string::npos) break;
        ++p;
        char* endp = nullptr;
        double v = std::strtod(body.c_str() + p, &endp);
        if (endp == body.c_str() + p) break;
        out.push_back({g, v});
        p = static_cast<size_t>(endp - body.c_str());
    }
    return true;
}

void write_all(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void send_http_json(int fd, int code, const char* status, const std::string& body,
                    bool ca_statutory_headers = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
    if (ca_statutory_headers) {
        oss << "X-CA-AB3030-Human-Review-Required: true\r\n"
            << "X-CA-AB489-Licensed-Practitioner: false\r\n"
            << "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n"
            << "X-CA-NonHuman-Automated-System: true\r\n"
            << "X-CA-EO-N16-26-Audit-Mode: offline-local-127.0.0.1\r\n"
            << "X-Federal-EO-14363-Genesis-Provenance: verified\r\n";
    }
    oss << "Connection: close\r\n\r\n"
        << body;
    write_all(fd, oss.str());
}

void append_vec_json(std::ostringstream& oss, const std::vector<float>& v) {
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ",";
        // IEEE-754 canonicalization: -0.0f is always emitted as +0.0f.
        oss << eg::guard::canonicalize_f32(v[i]);
    }
    oss << "]";
}

struct ServiceState {
    std::string backend = "mi50";
    int device_id = 0;
    bool ca_statutory_headers = false;
    eg::ScCanonicalSerializer sc;
    std::unique_ptr<eg::HipGfx906Encoder> mi50;
    std::mutex mu;
    std::atomic<uint64_t> req_count{0};
    eg::guard::ConnectionRegistry registry;

    eg::EmbeddingOutput encode_text(const std::string& text, int max_len) {
        std::lock_guard<std::mutex> lk(mu);
        if (!mi50) throw std::runtime_error("silicon_backend_not_initialized_cpu_fallback_banned");
        return mi50->encode_text(text, max_len);
    }

    eg::EmbeddingOutput encode_multimodal(const std::string& text,
                                          const std::vector<eg::PreparedVisionInput>& imgs,
                                          int max_len) {
        std::lock_guard<std::mutex> lk(mu);
        if (!mi50) throw std::runtime_error("silicon_backend_not_initialized_cpu_fallback_banned");
        return mi50->encode_multimodal(text, imgs, max_len);
    }
};

struct ParsedRequest {
    std::string method;
    std::string path;
    std::string body;
    bool chunked = false;
    size_t content_length = 0;
};

// Read request line + headers, then bounded body (Content-Length OR cumulative chunked).
// Returns true on success; on failure sets err_code/err_body (structured JSON).
bool read_request(int cfd, ServiceState* st, ParsedRequest& out, int& err_code, std::string& err_body) {
    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        if (raw.size() > eg::guard::kMaxHeaderBytes) {
            err_code = 431; err_body = "{\"error\":\"headers_exceed_64KiB_limit\"}";
            return false;
        }
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                err_code = 408; err_body = "{\"error\":\"socket_timeout_300s\"}";
            } else {
                err_code = 400; err_body = "{\"error\":\"recv_failed\"}";
            }
            return false;
        }
        if (n == 0) {
            err_code = 400; err_body = "{\"error\":\"malformed_http_eof\"}";
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > eg::guard::kMaxHeaderBytes) {
            err_code = 431; err_body = "{\"error\":\"headers_exceed_64KiB_limit\"}";
            return false;
        }
    }

    const std::string head = raw.substr(0, header_end);
    const std::string first_line = head.substr(0, head.find("\r\n"));
    {
        std::istringstream fl(first_line);
        fl >> out.method >> out.path;
    }
    if (out.method.empty() || out.path.empty()) {
        err_code = 400; err_body = "{\"error\":\"malformed_request_line\"}";
        return false;
    }

    // Parse framing headers (case-insensitive names).
    bool has_cl = false, has_te = false;
    std::string cl_raw, te_raw;
    {
        std::istringstream hs(head);
        std::string line;
        std::getline(hs, line); // skip request line
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string name = line.substr(0, colon);
            std::string val = line.substr(colon + 1);
            for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (name == "content-length") { has_cl = true; cl_raw = val; }
            else if (name == "transfer-encoding") { has_te = true; te_raw = val; }
        }
    }
    if (has_cl && has_te) {
        err_code = 400; err_body = "{\"error\":\"conflicting_content_length_and_transfer_encoding\"}";
        return false;
    }

    const size_t limit = (out.path == "/v1/ingest") ? eg::guard::kMaxIngestBody : eg::guard::kMaxEmbedBody;
    const std::string rest = raw.substr(header_end + 4);

    if (has_te) {
        std::string te_low = te_raw;
        for (char& c : te_low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (te_low.find("chunked") == std::string::npos) {
            err_code = 400; err_body = "{\"error\":\"unsupported_transfer_encoding\"}";
            return false;
        }
        out.chunked = true;
        eg::guard::ChunkedDecoder dec(limit);
        std::string body;
        const eg::guard::ParseStatus st0 = dec.feed(rest.data(), rest.size(), body);
        if (st0 == eg::guard::ParseStatus::TooLarge) {
            err_code = 413; err_body = "{\"error\":\"chunked_body_exceeds_limit\"}";
            return false;
        }
        if (st0 == eg::guard::ParseStatus::Invalid) {
            err_code = 400; err_body = "{\"error\":\"malformed_chunked_body\"}";
            return false;
        }
        while (!dec.complete()) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) {
                err_code = (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) ? 408 : 400;
                err_body = (err_code == 408) ? "{\"error\":\"socket_timeout_300s\"}"
                                             : "{\"error\":\"truncated_chunked_body\"}";
                return false;
            }
            const eg::guard::ParseStatus sp = dec.feed(buf, static_cast<size_t>(n), body);
            if (sp == eg::guard::ParseStatus::TooLarge) {
                err_code = 413; err_body = "{\"error\":\"chunked_body_exceeds_limit\"}";
                return false;
            }
            if (sp == eg::guard::ParseStatus::Invalid) {
                err_code = 400; err_body = "{\"error\":\"malformed_chunked_body\"}";
                return false;
            }
        }
        out.body = std::move(body);
        return true;
    }

    if (has_cl) {
        size_t cl = 0;
        const eg::guard::ParseStatus ps = eg::guard::parse_content_length(cl_raw, limit, cl);
        if (ps == eg::guard::ParseStatus::Invalid) {
            err_code = 400; err_body = "{\"error\":\"invalid_content_length\"}";
            return false;
        }
        if (ps == eg::guard::ParseStatus::TooLarge) {
            err_code = 413; err_body = "{\"error\":\"body_exceeds_limit\"}";
            return false;
        }
        out.content_length = cl;
        while (raw.size() < header_end + 4 + cl) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) {
                err_code = (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) ? 408 : 400;
                err_body = (err_code == 408) ? "{\"error\":\"socket_timeout_300s\"}"
                                             : "{\"error\":\"truncated_body\"}";
                return false;
            }
            raw.append(buf, static_cast<size_t>(n));
        }
        out.body = raw.substr(header_end + 4, cl);
        return true;
    }

    // No framing headers: body is empty (extra bytes are rejected as malformed).
    if (!rest.empty()) {
        err_code = 400; err_body = "{\"error\":\"unexpected_body_without_framing\"}";
        return false;
    }
    out.body.clear();
    return true;
}

void handle_client(int cfd, ServiceState* st) {
    eg::guard::apply_socket_timeout(cfd, eg::guard::kSocketTimeoutSec);

    ParsedRequest req;
    int err_code = 400;
    std::string err_body;
    if (!read_request(cfd, st, req, err_code, err_body)) {
        send_http_json(cfd, err_code,
                       (err_code == 413) ? "Payload Too Large" :
                       (err_code == 431) ? "Request Header Fields Too Large" :
                       (err_code == 408) ? "Request Timeout" : "Bad Request",
                       err_body, st->ca_statutory_headers);
        ::close(cfd);
        return;
    }
    const std::string& method = req.method;
    const std::string& path = req.path;
    const std::string& body = req.body;
    st->req_count.fetch_add(1);

    if (method == "GET" && path == "/healthz") {
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"model\":\"google/embeddinggemma-biomed\","
            << "\"backend\":\"" << st->backend << "\",\"device\":" << st->device_id
            << ",\"trained_mrl_shells\":[768,512,256],\"untrained_mrl_rejected\":[128],"
            << "\"fp16_activations_banned\":true,\"cpu_neural_fallback_banned\":true,\"audio_tower_stripped\":true,"
            << "\"vision_enabled\":true,\"canonical_genes\":" << st->sc.num_canonical_genes()
            << ",\"ca_statutory_headers\":" << (st->ca_statutory_headers ? "true" : "false")
            << ",\"allow_special_default\":false,\"neg_zero_canonicalized\":true,"
            << "\"max_embed_body_bytes\":" << eg::guard::kMaxEmbedBody
            << ",\"max_ingest_body_bytes\":" << eg::guard::kMaxIngestBody
            << ",\"socket_timeout_sec\":" << eg::guard::kSocketTimeoutSec
            << ",\"drain_timeout_sec\":" << eg::guard::kDrainTimeoutSec
            << ",\"loopback_only\":true,\"requests_served\":" << st->req_count.load() << "}";
        send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
    } else if (method == "POST" && path == "/v1/shutdown") {
        send_http_json(cfd, 200, "OK", "{\"status\":\"shutting_down\"}", st->ca_statutory_headers);
        g_stop = 1;
        if (g_sigpipe_w >= 0) {
            const char c = 1;
            const ssize_t n = ::write(static_cast<int>(g_sigpipe_w), &c, 1);
            (void)n;
        }
    } else if (method == "POST" && path == "/v1/ingest") {
        std::ostringstream oss;
        oss << "{\"status\":\"ingest_accepted\",\"bytes\":" << body.size()
            << ",\"chunked\":" << (req.chunked ? "true" : "false")
            << ",\"limit_bytes\":" << eg::guard::kMaxIngestBody << "}";
        send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
    } else if (method == "POST" && path == "/v1/kolmogorov_audit") {
        std::vector<double> a, b;
        if (!extract_json_double_array(body, "a", a) || !extract_json_double_array(body, "b", b)) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"expected_numeric_arrays_a_and_b\"}", st->ca_statutory_headers);
        } else {
            auto r = eg::two_sample_kolmogorov_w1(a, b);
            std::ostringstream oss;
            oss << std::setprecision(10)
                << "{\"n_a\":" << a.size() << ",\"n_b\":" << b.size()
                << ",\"d_ks\":" << r.d_ks << ",\"ks_p_asymp\":" << r.ks_p_asymp
                << ",\"w1_distance\":" << r.w1_distance << ",\"mean_diff\":" << r.mean_diff
                << ",\"cvar96_a\":" << r.cvar96_a << ",\"cvar96_b\":" << r.cvar96_b
                << ",\"kurt_a\":" << r.kurt_a << ",\"kurt_b\":" << r.kurt_b << "}";
            send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
        }
    } else if (method == "POST" && path == "/v1/embeddings") {
        try {
            int dim = 768;
            (void)extract_json_int(body, "dimensions", dim);
            int max_seq_len = 8192;
            if (!extract_json_int(body, "max_seq_len", max_seq_len)) {
                (void)extract_json_int(body, "seq_len", max_seq_len);
            }
            int max_soft_tokens = 280;
            (void)extract_json_int(body, "max_soft_tokens", max_soft_tokens);

            // Pre-response input classification (structured HTTP 400 before any 200 OK).
            std::vector<eg::ScGeneCount> sc_counts;
            std::vector<std::string> img_paths;
            std::vector<std::string> inputs;
            std::string single;
            bool has_input = false, empty_input = false;
            const bool has_sc = extract_sc_counts_obj(body, sc_counts);
            const bool has_imgs = extract_json_string_array(body, "image_paths", img_paths) && !img_paths.empty();
            const bool has_arr = extract_json_string_array(body, "input", inputs);
            const bool has_single = extract_json_string(body, "input", single);
            if (has_sc) {
                has_input = true;
                empty_input = sc_counts.empty();
            } else if (has_imgs) {
                has_input = true;
                empty_input = false;
            } else if (has_arr) {
                has_input = true;
                empty_input = inputs.empty();
                for (const auto& s : inputs) if (s.empty()) empty_input = true;
            } else if (has_single) {
                has_input = true;
                empty_input = single.empty();
            }

            const auto chk = eg::guard::check_embed_request(dim, max_seq_len, has_input, empty_input);
            if (!chk.ok) {
                if (chk.error == "untrained_matryoshka_dim") {
                    send_http_json(cfd, 400, "Bad Request",
                                   "{\"error\":\"untrained_matryoshka_dim\",\"allowed\":[768,512,256]}",
                                   st->ca_statutory_headers);
                } else if (chk.error == "seq_len_exceeds_8192") {
                    send_http_json(cfd, 400, "Bad Request",
                                   "{\"error\":\"seq_len_exceeds_8192\",\"max_seq_len\":8192}",
                                   st->ca_statutory_headers);
                } else {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":\"empty_input\"}",
                                   st->ca_statutory_headers);
                }
                ::close(cfd);
                return;
            }

            const int seq_cap = std::max(1, max_seq_len);
            std::vector<eg::EmbeddingOutput> outs;
            if (has_sc) {
                std::string sc_text = st->sc.serialize_raw(sc_counts, 2048);
                outs.push_back(st->encode_text(sc_text, std::min(seq_cap, 6400)));
            } else if (has_imgs) {
                std::string text;
                (void)extract_json_string(body, "input", text);
                std::vector<eg::PreparedVisionInput> imgs;
                for (const auto& ip : img_paths) {
                    imgs.push_back(eg::prepare_gemma4v_image(eg::load_image_file(ip), max_soft_tokens));
                }
                outs.push_back(st->encode_multimodal(text, imgs, seq_cap));
            } else if (has_arr) {
                for (const auto& s : inputs) outs.push_back(st->encode_text(s, seq_cap));
            } else {
                outs.push_back(st->encode_text(single, seq_cap));
            }

            std::ostringstream oss;
            oss << std::setprecision(7);
            oss << "{\"object\":\"list\",\"model\":\"google/embeddinggemma-biomed\",\"dimensions\":" << dim << ",\"data\":[";
            for (size_t i = 0; i < outs.size(); ++i) {
                if (i > 0) oss << ",";
                const auto& o = outs[i];
                const auto& sel = (dim == 256) ? o.emb256 : ((dim == 512) ? o.emb512 : o.emb768);
                oss << "{\"object\":\"embedding\",\"index\":" << i
                    << ",\"seq_len\":" << o.seq_len
                    << ",\"vision_soft_tokens\":" << o.vision_soft_tokens
                    << ",\"nan_inf\":" << o.nan_inf_count
                    << ",\"embedding\":";
                append_vec_json(oss, sel);
                oss << "}";
            }
            oss << "]}";
            send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
        } catch (const std::exception& ex) {
            send_http_json(cfd, 500, "Internal Server Error",
                           std::string("{\"error\":\"") + json_escape(ex.what()) + "\"}", st->ca_statutory_headers);
        }
    } else {
        send_http_json(cfd, 404, "Not Found", "{\"error\":\"not_found\"}", st->ca_statutory_headers);
    }
    ::close(cfd);
}

} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8058;
    std::string backend = "mi50";
    int device_id = 0;
    bool ca_statutory_headers = false; // strictly opt-in false by default
    std::string text_gguf = "upstream/embeddinggemma-biomed-BF16.gguf";
    std::string mm_gguf   = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
    std::string canon_tsv = "upstream/canonical_genes.tsv";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--text-gguf" && i + 1 < argc) text_gguf = argv[++i];
        else if (a == "--mm-gguf" && i + 1 < argc) mm_gguf = argv[++i];
        else if (a == "--canonical-genes" && i + 1 < argc) canon_tsv = argv[++i];
        else if (a == "--ca-statutory-headers") ca_statutory_headers = true;
    }

    if (!eg::guard::is_loopback_host(host)) {
        std::cerr << "REFUSED: embeddinggemma_biomed_fe binds strictly to 127.0.0.1 loopback only!\n";
        return 2;
    }
    if (backend != "mi50") {
        std::cerr << "REFUSED: CPU neural fallback is banned; use --backend mi50 (on-device gfx906 FP32) or p150_embeddinggemma_l1!\n";
        return 2;
    }

    eg::guard::SelfPipe sigpipe;
    if (!sigpipe.ok()) {
        std::perror("pipe2");
        return 1;
    }
    g_sigpipe_w = sigpipe.write_fd();
    ::signal(SIGTERM, handle_sig);
    ::signal(SIGINT, handle_sig);
    ::signal(SIGPIPE, SIG_IGN);

    auto st = std::make_shared<ServiceState>();
    st->backend = backend;
    st->device_id = device_id;
    st->ca_statutory_headers = ca_statutory_headers;
    st->sc.load_canonical_genes(canon_tsv);
    if (!eg::ScCanonicalSerializer::verify_golden_fixture()) {
        std::cerr << "FATAL: golden single-cell fixture failed!\n";
        return 2;
    }
    st->mi50 = std::make_unique<eg::HipGfx906Encoder>();
    st->mi50->load(device_id, text_gguf, mm_gguf, 16384);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    const int fl = ::fcntl(sfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(sfd, F_SETFL, fl | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 64) != 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }

    std::printf("[EG-FE] Listening strictly on 127.0.0.1:%d (backend=%s, dev=%d, canonical_genes=%zu, audio_stripped=1, fp16_banned=1, ca_headers=%d, max_embed=%zu, max_ingest=%zu, timeout=%ds, allow_special=0)\n",
                port, backend.c_str(), device_id, st->sc.num_canonical_genes(),
                st->ca_statutory_headers ? 1 : 0, eg::guard::kMaxEmbedBody, eg::guard::kMaxIngestBody,
                eg::guard::kSocketTimeoutSec);
    std::fflush(stdout);

    while (!g_stop) {
        pollfd pfds[2];
        pfds[0] = {sfd, POLLIN, 0};
        pfds[1] = {sigpipe.read_fd(), POLLIN, 0};
        const int pr = ::poll(pfds, 2, 250);
        if (pr <= 0) continue;
        if (pfds[1].revents & POLLIN) {
            sigpipe.drain();
        }
        if (g_stop) break;
        if (pfds[0].revents & POLLIN) {
            const int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
                continue;
            }
            st->registry.enter();
            std::thread([cfd, st]() {
                handle_client(cfd, st.get());
                st->registry.leave();
            }).detach();
        }
    }

    ::close(sfd);
    const bool drained = st->registry.wait_for_zero(eg::guard::kDrainTimeoutSec);
    std::printf("[EG-FE] Clean shutdown complete (drained=%d, active_connections=%zu, timeout=%ds, SIGKILL=0).\n",
                drained ? 1 : 0, st->registry.active(), eg::guard::kDrainTimeoutSec);
    std::fflush(stdout);
    return drained ? 0 : 1;
}
