// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Rule-0 Golden Fixture & Semantic Sanity Verification for google/embeddinggemma-biomed
#include "eg_cpu_fp32_encoder.hpp"
#include "sc_canonical_serializer.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string canon_tsv = "upstream/canonical_genes.tsv";
    std::string text_gguf = "upstream/embeddinggemma-biomed-BF16.gguf";
    std::string mm_gguf   = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
    std::string probe_img = "edition_a_public/plates/plate_01_as_uveitis_4quadrant_concordance.png";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--canonical-genes" && i + 1 < argc) canon_tsv = argv[++i];
        else if (a == "--text-gguf" && i + 1 < argc) text_gguf = argv[++i];
        else if (a == "--mm-gguf" && i + 1 < argc) mm_gguf = argv[++i];
        else if (a == "--probe-img" && i + 1 < argc) probe_img = argv[++i];
    }
    std::string actual;
    if (!eg::ScCanonicalSerializer::verify_golden_fixture(&actual)) {
        std::cerr << "FAIL golden fixture! actual=" << actual << "\n";
        return 1;
    }
    std::cout << "[PASS] Golden single-cell fixture byte-exact:\n  " << actual << "\n";

    eg::ScCanonicalSerializer sc;
    sc.load_canonical_genes(canon_tsv);
    std::cout << "[PASS] Loaded canonical_genes.tsv: " << sc.num_canonical_genes() << " genes\n";

    eg::CpuFp32Encoder enc;
    auto t0 = std::chrono::steady_clock::now();
    enc.load(text_gguf, mm_gguf);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[PASS] Loaded text+vision BF16 GGUF (audio stripped) in " << load_ms << " ms, vocab="
              << enc.tokenizer().vocab_size() << "\n";

    const std::string q_treg = "task: search result | query: regulatory T cell FOXP3 IL2RA CTLA4 adenosine ENTPD1";
    const std::string d_treg = "title: Treg biology | text: Regulatory T cells expressing FOXP3, CD25 (IL2RA), CTLA4, and ectonucleotidase CD39 (ENTPD1) suppress effector inflammation via adenosine signaling.";
    const std::string d_goli = "title: FDA BLA 125433 SIMPONI ARIA | text: Intravenous golimumab binds soluble and transmembrane human TNF-alpha with high affinity in ankylosing spondylitis and polyarticular JIA.";
    const std::string d_astro = "title: Orbital mechanics | text: Keplerian elliptical orbits around a central gravitational body conserve angular momentum and obey the inverse-square law.";

    auto eq = enc.encode_text(q_treg);
    auto e1 = enc.encode_text(d_treg);
    auto e2 = enc.encode_text(d_goli);
    auto e3 = enc.encode_text(d_astro);
    auto esc = enc.encode_text(actual, 6400);

    std::printf("nan_inf=%d seq_lens=(%d,%d,%d,%d,%d)\n",
                eq.nan_inf_count + e1.nan_inf_count + e2.nan_inf_count + e3.nan_inf_count + esc.nan_inf_count,
                eq.seq_len, e1.seq_len, e2.seq_len, e3.seq_len, esc.seq_len);
    std::printf("cos(q_treg, d_treg)  : 768=%.5f  512=%.5f  256=%.5f\n",
                eg::cosine_fp64(eq.emb768.data(), e1.emb768.data(), 768),
                eg::cosine_fp64(eq.emb512.data(), e1.emb512.data(), 512),
                eg::cosine_fp64(eq.emb256.data(), e1.emb256.data(), 256));
    std::printf("cos(q_treg, d_goli)  : 768=%.5f  512=%.5f  256=%.5f\n",
                eg::cosine_fp64(eq.emb768.data(), e2.emb768.data(), 768),
                eg::cosine_fp64(eq.emb512.data(), e2.emb512.data(), 512),
                eg::cosine_fp64(eq.emb256.data(), e2.emb256.data(), 256));
    std::printf("cos(q_treg, d_astro) : 768=%.5f  512=%.5f  256=%.5f\n",
                eg::cosine_fp64(eq.emb768.data(), e3.emb768.data(), 768),
                eg::cosine_fp64(eq.emb512.data(), e3.emb512.data(), 512),
                eg::cosine_fp64(eq.emb256.data(), e3.emb256.data(), 256));
    std::printf("cos(sc_cell, d_treg) : 768=%.5f  cos(sc_cell, d_astro)=%.5f\n",
                eg::cosine_fp64(esc.emb768.data(), e1.emb768.data(), 768),
                eg::cosine_fp64(esc.emb768.data(), e3.emb768.data(), 768));

    // Vision smoke test on a public plate
    auto rgb = eg::load_image_file(probe_img);
    auto prep = eg::prepare_gemma4v_image(rgb, 140);
    auto ev = enc.encode_multimodal("", {prep});
    std::printf("vision plate_01: resized=%dx%d soft_tokens=%d total_seq=%d nan=%d norm768=%.6f\n",
                prep.width, prep.height, prep.soft_tokens, ev.seq_len, ev.nan_inf_count,
                eg::kahan_norm_fp64(ev.emb768.data(), 768));
    std::printf("cos(plate_01_img, d_goli)=%.5f  cos(plate_01_img, d_astro)=%.5f\n",
                eg::cosine_fp64(ev.emb768.data(), e2.emb768.data(), 768),
                eg::cosine_fp64(ev.emb768.data(), e3.emb768.data(), 768));
    return 0;
}
