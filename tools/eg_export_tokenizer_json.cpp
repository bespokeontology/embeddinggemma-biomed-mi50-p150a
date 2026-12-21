// SPDX-License-Identifier: Apache-2.0
// tools/eg_export_tokenizer_json.cpp
// Pure-C++17 exporter: GGUF tokenizer arrays -> upstream-compatible Hugging Face tokenizer.json
// (BPE vocab + 514,906 merges + added special tokens + byte fallback; no Python, no network).
#include "eg_gguf.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o;
}

} // namespace

int main(int argc, char** argv) {
    std::string gguf_path = "upstream/embeddinggemma-biomed-BF16.gguf";
    std::string out_path = "tokenizer.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    eg::GgufFile gguf;
    gguf.open(gguf_path, true);
    if (gguf.tokens.empty()) {
        std::fprintf(stderr, "[TOKENIZER-EXPORT] FAIL empty GGUF tokenizer arrays\n");
        return 1;
    }
    const int32_t bos = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", 2));
    const int32_t eos = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", 1));
    const int32_t unk = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.unknown_token_id", 3));
    const int32_t pad = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.padding_token_id", 0));

    std::ofstream o(out_path, std::ios::binary | std::ios::trunc);
    if (!o) { std::fprintf(stderr, "[TOKENIZER-EXPORT] FAIL cannot write %s\n", out_path.c_str()); return 1; }
    o << "{\n"
      << "  \"version\": \"1.0\",\n"
      << "  \"truncation\": null,\n"
      << "  \"padding\": null,\n"
      << "  \"added_tokens\": [\n";
    bool first_added = true;
    for (size_t i = 0; i < gguf.tokens.size(); ++i) {
        const int32_t tt = (i < gguf.token_types.size()) ? gguf.token_types[i] : 1;
        const int32_t id = static_cast<int32_t>(i);
        const bool is_special = (tt == 2 || tt == 3 || tt == 4 || id == bos || id == eos || id == unk || id == pad);
        if (!is_special) continue;
        if (!first_added) o << ",\n";
        first_added = false;
        o << "    {\"id\": " << id
          << ", \"content\": \"" << json_escape(gguf.tokens[i]) << "\""
          << ", \"single_word\": false, \"lstrip\": false, \"rstrip\": false"
          << ", \"normalized\": false, \"special\": true}";
    }
    o << "\n  ],\n"
      << "  \"normalizer\": {\"type\": \"Sequence\", \"normalizers\": ["
      << "{\"type\": \"Replace\", \"pattern\": {\"String\": \" \"}, \"content\": \"\\u2581\"}]},\n"
      << "  \"pre_tokenizer\": {\"type\": \"Whitespace\", \"prepend_scheme\": \"never\"},\n"
      << "  \"post_processor\": null,\n"
      << "  \"decoder\": {\"type\": \"Sequence\", \"decoders\": ["
      << "{\"type\": \"Replace\", \"pattern\": {\"String\": \"\\u2581\"}, \"content\": \" \"},"
      << "{\"type\": \"ByteFallback\"}, {\"type\": \"Fuse\"}]},\n"
      << "  \"model\": {\n"
      << "    \"type\": \"BPE\",\n"
      << "    \"dropout\": null,\n"
      << "    \"unk_token\": \"" << json_escape(gguf.tokens[static_cast<size_t>(unk)]) << "\",\n"
      << "    \"continuing_subword_prefix\": null,\n"
      << "    \"end_of_word_suffix\": null,\n"
      << "    \"fuse_unk\": false,\n"
      << "    \"byte_fallback\": true,\n"
      << "    \"vocab\": {\n";
    for (size_t i = 0; i < gguf.tokens.size(); ++i) {
        if (i > 0) o << ",\n";
        o << "      \"" << json_escape(gguf.tokens[i]) << "\": " << i;
    }
    o << "\n    },\n"
      << "    \"merges\": [\n";
    for (size_t i = 0; i < gguf.merges.size(); ++i) {
        if (i > 0) o << ",\n";
        o << "      \"" << json_escape(gguf.merges[i]) << "\"";
    }
    o << "\n    ]\n"
      << "  }\n"
      << "}\n";
    o.close();
    if (!o) { std::fprintf(stderr, "[TOKENIZER-EXPORT] FAIL write error\n"); return 1; }
    std::printf("[TOKENIZER-EXPORT] PASS vocab=%zu merges=%zu bos=%d eos=%d unk=%d pad=%d -> %s\n",
                gguf.tokens.size(), gguf.merges.size(), bos, eos, unk, pad, out_path.c_str());
    return 0;
}
