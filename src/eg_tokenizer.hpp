// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Gemma-4 / EmbeddingGemma-2 Tokenizer loaded directly from GGUF
#pragma once

#include "eg_gguf.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eg {

class EgTokenizer {
public:
    static constexpr int32_t kPadId        = 0;
    static constexpr int32_t kEosId        = 1;
    static constexpr int32_t kBosId        = 2;
    static constexpr int32_t kUnkId        = 3;
    static constexpr int32_t kImageBegId   = 255999; // <|image>
    static constexpr int32_t kImageTokId   = 258880; // <|image|>
    static constexpr int32_t kImageEndId   = 258882; // <image|>

    void load_from_gguf(const GgufFile& gguf);

    // Untrusted BPE inputs NEVER interpret special tokens unless explicitly opted in.
    static constexpr bool kAllowSpecialDefault = false;

    // Tokenize raw string, optionally wrapping with <bos> and <eos> and truncating to max_len.
    // allow_special defaults to false so untrusted input cannot inject <|...|> control tokens.
    std::vector<int32_t> encode(const std::string& text,
                                bool add_bos = true,
                                bool add_eos = true,
                                int max_len = 8192,
                                bool allow_special = kAllowSpecialDefault) const;

    std::string decode_token(int32_t id) const;
    size_t vocab_size() const noexcept { return id_to_piece_.size(); }

private:
    struct TrieNode {
        std::vector<std::pair<uint8_t, int32_t>> edges;
        int32_t tok_id = -1;
        int32_t next(uint8_t c) const noexcept {
            for (const auto& kv : edges) if (kv.first == c) return kv.second;
            return -1;
        }
    };

    void trie_insert(const std::string& s, int32_t id);
    void encode_plain_bpe(const std::string& s, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, uint32_t> merge_rank_; // (left_id << 32) | right_id -> rank
    std::array<int32_t, 256> byte_tok_{};
    std::vector<TrieNode> special_trie_;
    std::array<int32_t, 256> special_root_{};
    int32_t bos_id_ = kBosId;
    int32_t eos_id_ = kEosId;
    int32_t unk_id_ = kUnkId;
};

} // namespace eg
