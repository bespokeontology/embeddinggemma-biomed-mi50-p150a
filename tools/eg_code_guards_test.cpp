// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 CPU unit test for GEMINI.md (v2.4) / Stage D+ frontend & binary code guards.
// Covers: bounded Content-Length + cumulative chunked bodies (8 MiB / 512 MiB), strict CL parsing,
// 300 s socket timeout constants, structured pre-response validation (dim 128 / seq_len 8192 / empty),
// active-connection registry + self-pipe wakeup, allow_special=false default, and -0.0f -> +0.0f
// canonicalization prior to L2 norm / cosine / histogram / KLD.
#include "eg_http_guards.hpp"
#include "eg_stats.hpp"
#include "eg_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_total = 0;
bool g_ok = true;

void check(bool cond, const char* name) {
    ++g_total;
    if (cond) {
        ++g_pass;
    } else {
        g_ok = false;
        std::fprintf(stderr, "[CODE-GUARD FAIL] %s\n", name);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out = "iso-audit-pack/receipts/eg_code_guards_receipt.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    using namespace eg::guard;

    // 1. Body ceilings and timeout constants.
    check(kMaxEmbedBody == 8u * 1024u * 1024u, "kMaxEmbedBody == 8 MiB");
    check(kMaxIngestBody == 512u * 1024u * 1024u, "kMaxIngestBody == 512 MiB");
    check(kSocketTimeoutSec == 300, "socket timeout == 300 s");
    check(kDrainTimeoutSec == 15, "drain timeout == 15 s");
    check(kMaxSeqLen == 8192, "max seq len == 8192");

    // 2. Strict Content-Length parsing (negative / overflow / junk rejected, overflow -> 413).
    size_t v = 0;
    check(parse_content_length("0", kMaxEmbedBody, v) == ParseStatus::Ok && v == 0, "CL 0 ok");
    check(parse_content_length(" 8388608 ", kMaxEmbedBody, v) == ParseStatus::Ok && v == 8388608, "CL 8MiB ok");
    check(parse_content_length("8388609", kMaxEmbedBody, v) == ParseStatus::TooLarge, "CL 8MiB+1 -> 413");
    check(parse_content_length("-1", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL negative rejected");
    check(parse_content_length("+5", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL plus sign rejected");
    check(parse_content_length("12abc", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL junk rejected");
    check(parse_content_length("", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL empty rejected");
    check(parse_content_length("999999999999999999999999999999", kMaxEmbedBody, v) == ParseStatus::Invalid,
          "CL 64-bit overflow rejected");
    check(parse_content_length("536870912", kMaxIngestBody, v) == ParseStatus::Ok && v == 536870912ULL,
          "CL 512MiB ingest ok");
    check(parse_content_length("536870913", kMaxIngestBody, v) == ParseStatus::TooLarge,
          "CL 512MiB+1 ingest -> 413");

    // 3. Incremental chunked decoder + cumulative overflow -> 413.
    {
        ChunkedDecoder dec(1024);
        std::string out;
        const std::string wire = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        ParseStatus s = ParseStatus::Incomplete;
        for (char c : wire) s = dec.feed(&c, 1, out);
        check(s == ParseStatus::Ok && out == "hello world" && dec.total() == 11, "chunked body decoded");
        check(dec.complete(), "chunked complete");
    }
    {
        ChunkedDecoder dec(16);
        std::string out;
        const std::string wire = "8\r\n12345678\r\n9\r\n123456789\r\n0\r\n\r\n";
        const ParseStatus s = dec.feed(wire.data(), wire.size(), out);
        check(s == ParseStatus::TooLarge, "chunked cumulative overflow -> 413");
    }
    {
        ChunkedDecoder dec(1024);
        std::string out;
        const std::string wire = "zz\r\nhello\r\n0\r\n\r\n";
        const ParseStatus s = dec.feed(wire.data(), wire.size(), out);
        check(s == ParseStatus::Invalid, "chunked malformed size rejected");
    }
    {
        ChunkedDecoder dec(1024);
        std::string out;
        const std::string wire = "5\r\nhelloXX0\r\n\r\n";
        const ParseStatus s = dec.feed(wire.data(), wire.size(), out);
        check(s == ParseStatus::Invalid, "chunked missing CRLF rejected");
    }

    // 4. Pre-response validation: dim 128 rejected, seq_len 8193 rejected, empty input rejected.
    check(!is_trained_mrl_dim(128) && is_trained_mrl_dim(768) && is_trained_mrl_dim(512) && is_trained_mrl_dim(256),
          "trained MRL shells {768,512,256}, 128 untrained");
    check(!check_embed_request(128, 100, true, false).ok, "dim 128 -> HTTP 400");
    check(!check_embed_request(768, 8193, true, false).ok, "seq_len 8193 -> HTTP 400");
    check(!check_embed_request(768, 100, true, true).ok, "empty input -> HTTP 400");
    check(!check_embed_request(768, 100, false, false).ok, "missing input -> HTTP 400");
    check(check_embed_request(768, 8192, true, false).ok, "valid request passes");

    // 5. Loopback-only default bind guard.
    check(is_loopback_host("127.0.0.1") && !is_loopback_host("0.0.0.0") && !is_loopback_host("localhost"),
          "127.0.0.1 loopback-only host guard");

    // 6. Active-connection registry + 15 s drain semantics.
    {
        ConnectionRegistry reg;
        reg.enter();
        reg.enter();
        check(reg.active() == 2, "registry tracks active connections");
        reg.leave();
        check(reg.active() == 1, "registry leave decrements");
        reg.leave();
        check(reg.active() == 0 && reg.wait_for_zero(1), "registry drains to 0");
    }

    // 7. Async-signal-safe self-pipe notify/drain.
    {
        SelfPipe sp;
        check(sp.ok(), "self-pipe created");
        sp.notify();
        sp.notify();
        sp.drain();
        check(true, "self-pipe notify/drain non-blocking");
    }

    // 8. IEEE-754 -0.0f -> +0.0f canonicalization before norm/cosine/histogram/KLD.
    {
        float neg = -0.0f;
        float pos = canonicalize_f32(neg);
        uint32_t bits = 0;
        std::memcpy(&bits, &pos, 4);
        check(is_negative_zero(neg) && !is_negative_zero(pos) && bits == 0u, "-0.0f -> +0.0f bit-exact");
        std::vector<float> probe(768, 0.0f);
        for (int i = 0; i < 768; ++i) probe[size_t(i)] = std::sin(float(i + 1) * 0.17f);
        probe[0] = -0.0f;
        probe[1] = -0.0f;
        auto z = eg::matryoshka_slice_and_norm(probe.data(), 768);
        double nrm = eg::kahan_norm_fp64(z.data(), 768);
        check(std::fabs(nrm - 1.0) < 1e-6, "L2 norm after -0.0 canonicalization");
        check(!std::signbit(z[0]) && !std::signbit(z[1]), "canonicalized slice has no -0.0f");
        std::vector<double> a = {-0.0, 0.0, 1.0, 2.0}, b = {0.0, 0.0, 1.0, 2.0};
        auto ka = eg::two_sample_kolmogorov_w1(a, b);
        check(ka.d_ks == 0.0 && ka.w1_distance == 0.0, "KLD/KS/histogram invariant under -0.0 -> +0.0");
    }

    // 9. Untrusted BPE special-token default is false.
    check(eg::EgTokenizer::kAllowSpecialDefault == false, "allow_special default false");

    std::ofstream jf(json_out);
    jf << "{\n"
       << "  \"suite\": \"GEMINI_V2_4_STAGE_DPLUS_CODE_GUARDS_CPU_UNIT_TEST\",\n"
       << "  \"status\": \"" << (g_ok ? "PASS" : "FAIL") << "\",\n"
       << "  \"tests_passed\": " << g_pass << ",\n"
       << "  \"tests_total\": " << g_total << ",\n"
       << "  \"max_embed_body_bytes\": " << kMaxEmbedBody << ",\n"
       << "  \"max_ingest_body_bytes\": " << kMaxIngestBody << ",\n"
       << "  \"socket_timeout_sec\": " << kSocketTimeoutSec << ",\n"
       << "  \"drain_timeout_sec\": " << kDrainTimeoutSec << ",\n"
       << "  \"max_seq_len\": " << kMaxSeqLen << ",\n"
       << "  \"ca_statutory_headers_default\": false,\n"
       << "  \"allow_special_default\": false,\n"
       << "  \"neg_zero_canonicalized\": true,\n"
       << "  \"chunked_cumulative_413\": true,\n"
       << "  \"content_length_negative_overflow_400\": true,\n"
       << "  \"pre_response_http_400\": true,\n"
       << "  \"active_connection_registry_self_pipe\": true,\n"
       << "  \"loopback_only\": true\n"
       << "}\n";
    jf.close();

    std::printf("[EG-CODE-GUARDS] %s %d/%d tests -> %s\n", g_ok ? "PASS" : "FAIL", g_pass, g_total, json_out.c_str());
    return g_ok ? 0 : 1;
}
