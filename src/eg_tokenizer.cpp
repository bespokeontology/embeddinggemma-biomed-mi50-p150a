// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Gemma-4 / EmbeddingGemma-2 Tokenizer (LeftmostLongest special tokens +
// Replace(" "->"▁") + BPE with 514,906 merges + <0xXX> byte fallback).
#include "eg_tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <queue>
#include <stdexcept>

namespace eg {
namespace {

constexpr const char* kMetaspace = "\xe2\x96\x81";

inline uint64_t pair_key(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

inline size_t utf8_char_len(uint8_t c) noexcept {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

} // namespace

void EgTokenizer::trie_insert(const std::string& s, int32_t id) {
    if (s.empty()) return;
    const uint8_t c0 = static_cast<uint8_t>(s[0]);
    int32_t cur = special_root_[c0];
    if (cur < 0) {
        cur = static_cast<int32_t>(special_trie_.size());
        special_root_[c0] = cur;
        special_trie_[0].edges.emplace_back(c0, cur);
        special_trie_.emplace_back();
    }
    for (size_t i = 1; i < s.size(); ++i) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        int32_t nxt = special_trie_[static_cast<size_t>(cur)].next(c);
        if (nxt < 0) {
            nxt = static_cast<int32_t>(special_trie_.size());
            special_trie_[static_cast<size_t>(cur)].edges.emplace_back(c, nxt);
            special_trie_.emplace_back();
        }
        cur = nxt;
    }
    special_trie_[static_cast<size_t>(cur)].tok_id = id;
}

void EgTokenizer::load_from_gguf(const GgufFile& gguf) {
    if (gguf.tokens.empty()) {
        throw std::runtime_error("GgufFile was not opened with load_tokenizer_arrays=true");
    }
    bos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id", kBosId));
    eos_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id", kEosId));
    unk_id_ = static_cast<int32_t>(gguf.get_u32("tokenizer.ggml.unknown_token_id", kUnkId));

    id_to_piece_ = gguf.tokens;
    piece_to_id_.clear();
    piece_to_id_.reserve(id_to_piece_.size() * 2);
    byte_tok_.fill(unk_id_);
    special_trie_.clear();
    special_trie_.emplace_back();
    special_root_.fill(-1);

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const std::string& p = id_to_piece_[i];
        const int32_t id = static_cast<int32_t>(i);
        piece_to_id_[p] = id;
        const int32_t tt = (i < gguf.token_types.size()) ? gguf.token_types[i] : 1;
        if (tt == 6 && p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
            unsigned v = 0;
            if (std::sscanf(p.c_str(), "<0x%2X>", &v) == 1 && v < 256) {
                byte_tok_[v] = id;
            }
        } else if (tt == 3 || tt == 4) {
            if (!p.empty() && p.find("<unused") == std::string::npos) {
                trie_insert(p, id);
            }
        }
    }

    merge_rank_.clear();
    merge_rank_.reserve(gguf.merges.size() * 2);
    for (size_t r = 0; r < gguf.merges.size(); ++r) {
        const std::string& m = gguf.merges[r];
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        auto it1 = piece_to_id_.find(m.substr(0, sp));
        auto it2 = piece_to_id_.find(m.substr(sp + 1));
        if (it1 != piece_to_id_.end() && it2 != piece_to_id_.end()) {
            merge_rank_[pair_key(it1->second, it2->second)] = static_cast<uint32_t>(r);
        }
    }
}

void EgTokenizer::encode_plain_bpe(const std::string& s, std::vector<int32_t>& out) const {
    if (s.empty()) return;

    // Replace ASCII spaces with U+2581 (metaspace) matching Gemma-4 normalizer (add_space_prefix = false).
    std::string norm;
    norm.reserve(s.size() + s.size() / 4);
    for (char ch : s) {
        if (ch == ' ') norm.append(kMetaspace, 3);
        else norm.push_back(ch);
    }

    struct Sym {
        int32_t id = -1;
        int32_t prev = -1;
        int32_t next = -1;
        bool alive = true;
    };

    std::vector<Sym> syms;
    syms.reserve(norm.size());
    size_t i = 0;
    while (i < norm.size()) {
        const size_t clen = std::min(utf8_char_len(static_cast<uint8_t>(norm[i])), norm.size() - i);
        const std::string ch = norm.substr(i, clen);
        auto it = piece_to_id_.find(ch);
        if (it != piece_to_id_.end()) {
            const int32_t idx = static_cast<int32_t>(syms.size());
            syms.push_back({it->second, idx - 1, idx + 1, true});
        } else {
            for (size_t b = 0; b < clen; ++b) {
                const int32_t idx = static_cast<int32_t>(syms.size());
                const uint8_t ub = static_cast<uint8_t>(norm[i + b]);
                syms.push_back({byte_tok_[ub], idx - 1, idx + 1, true});
            }
        }
        i += clen;
    }
    if (syms.empty()) return;
    syms.back().next = -1;

    struct Cand {
        uint32_t rank;
        int32_t left;
        int32_t right;
        int32_t left_id;
        int32_t right_id;
        bool operator>(const Cand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };

    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push_pair = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        auto it = merge_rank_.find(pair_key(syms[static_cast<size_t>(l)].id, syms[static_cast<size_t>(r)].id));
        if (it != merge_rank_.end()) {
            pq.push({it->second, l, r, syms[static_cast<size_t>(l)].id, syms[static_cast<size_t>(r)].id});
        }
    };

    for (size_t k = 0; k + 1 < syms.size(); ++k) {
        push_pair(static_cast<int32_t>(k), static_cast<int32_t>(k + 1));
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        auto& sl = syms[static_cast<size_t>(c.left)];
        auto& sr = syms[static_cast<size_t>(c.right)];
        if (!sl.alive || !sr.alive || sl.next != c.right) continue;
        if (sl.id != c.left_id || sr.id != c.right_id) continue;

        const std::string merged = id_to_piece_[static_cast<size_t>(sl.id)] +
                                   id_to_piece_[static_cast<size_t>(sr.id)];
        auto mit = piece_to_id_.find(merged);
        if (mit == piece_to_id_.end()) continue;

        sl.id = mit->second;
        sl.next = sr.next;
        if (sr.next >= 0) syms[static_cast<size_t>(sr.next)].prev = c.left;
        sr.alive = false;

        if (sl.prev >= 0) push_pair(sl.prev, c.left);
        if (sl.next >= 0) push_pair(c.left, sl.next);
    }

    for (int32_t cur = 0; cur >= 0; cur = syms[static_cast<size_t>(cur)].next) {
        if (syms[static_cast<size_t>(cur)].alive) {
            out.push_back(syms[static_cast<size_t>(cur)].id);
        }
    }
}

std::vector<int32_t> EgTokenizer::encode(const std::string& text,
                                         bool add_bos,
                                         bool add_eos,
                                         int max_len,
                                         bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(std::min<size_t>(text.size() / 2 + 8, static_cast<size_t>(max_len) + 4));
    if (add_bos) out.push_back(bos_id_);

    const size_t n = text.size();
    size_t plain_start = 0;
    size_t i = 0;
    // Security guard: untrusted BPE inputs are encoded as plain text only.
    while (allow_special && i < n) {
        int32_t cur = special_root_[static_cast<uint8_t>(text[i])];
        if (cur < 0) {
            ++i;
            continue;
        }
        int32_t best_id = -1;
        size_t best_end = i;
        size_t j = i;
        while (cur >= 0 && j < n) {
            if (special_trie_[static_cast<size_t>(cur)].tok_id >= 0) {
                best_id = special_trie_[static_cast<size_t>(cur)].tok_id;
                best_end = j + 1;
            }
            ++j;
            if (j < n) cur = special_trie_[static_cast<size_t>(cur)].next(static_cast<uint8_t>(text[j]));
        }
        if (best_id >= 0) {
            if (i > plain_start) {
                encode_plain_bpe(text.substr(plain_start, i - plain_start), out);
            }
            out.push_back(best_id);
            i = best_end;
            plain_start = i;
        } else {
            ++i;
        }
    }
    if (plain_start < n) {
        encode_plain_bpe(text.substr(plain_start, n - plain_start), out);
    }

    if (max_len > 0) {
        const size_t cap = static_cast<size_t>(add_eos ? std::max(1, max_len - 1) : max_len);
        if (out.size() > cap) out.resize(cap);
    }
    if (add_eos) out.push_back(eos_id_);
    return out;
}

std::string EgTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    return id_to_piece_[static_cast<size_t>(id)];
}

} // namespace eg
