// SPDX-License-Identifier: Apache-2.0
// tools/eg_empirical_distribution_export.cpp
// Pure-C++17 exporter: extracts real measured cross-silicon cosine / H2-vs-H1 margin vectors from
// receipts/gate0_iso5725_metrology.json and edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json
// and writes receipts/real_empirical_distribution.json for kolmogorov_dumitrescu_metrology_verifier.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool read_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return !out.empty();
}

std::vector<double> extract_all(const std::string& s, const std::string& key) {
    const std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)");
    std::vector<double> out;
    for (std::sregex_iterator it(s.begin(), s.end(), re), e; it != e; ++it) {
        out.push_back(std::stod((*it)[1].str()));
    }
    return out;
}

bool extract_nested(const std::string& s, const std::string& outer, const std::string& inner, double& out) {
    const size_t p = s.find("\"" + outer + "\"");
    if (p == std::string::npos) return false;
    const size_t b = s.find('{', p);
    const size_t e = s.find('}', b);
    if (b == std::string::npos || e == std::string::npos) return false;
    const std::string sub = s.substr(b, e - b + 1u);
    const std::regex re("\"" + inner + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)");
    std::smatch m;
    if (!std::regex_search(sub, m, re)) return false;
    out = std::stod(m[1].str());
    return true;
}

std::vector<double> histogram_logp(const std::vector<double>& xs, int bins) {
    std::vector<double> out;
    if (xs.empty() || bins <= 0) return out;
    const double mn = *std::min_element(xs.begin(), xs.end());
    const double mx = *std::max_element(xs.begin(), xs.end());
    const double span = (mx > mn) ? (mx - mn) : 1.0;
    std::vector<double> counts(static_cast<size_t>(bins), 1.0e-12);
    for (double x : xs) {
        int b = static_cast<int>((x - mn) / span * static_cast<double>(bins));
        if (b < 0) b = 0;
        if (b >= bins) b = bins - 1;
        counts[static_cast<size_t>(b)] += 1.0;
    }
    double tot = 0.0;
    for (double c : counts) tot += c;
    for (double c : counts) out.push_back(std::log(c / tot));
    return out;
}

void emit_array(std::ostringstream& o, const char* name, const std::vector<double>& v, int prec, bool last) {
    o << "  \"" << name << "\": [";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) o << ", ";
        o << std::fixed << std::setprecision(prec) << v[i];
    }
    o << "]" << (last ? "\n" : ",\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string gate0_path = "receipts/gate0_iso5725_metrology.json";
    std::string study2_path = "edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json";
    std::string standalone_path = "edition_a_public/p150a_standalone_l1_sram_study2_receipt.json";
    std::string out_path = "receipts/real_empirical_distribution.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--gate0" && i + 1 < argc) gate0_path = argv[++i];
        else if (a == "--study2" && i + 1 < argc) study2_path = argv[++i];
        else if (a == "--standalone" && i + 1 < argc) standalone_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::string g0, s2, st;
    if (!read_file(gate0_path, g0)) { std::fprintf(stderr, "[EG-EMPIRICAL] FAIL missing %s\n", gate0_path.c_str()); return 1; }
    if (!read_file(study2_path, s2)) { std::fprintf(stderr, "[EG-EMPIRICAL] FAIL missing %s\n", study2_path.c_str()); return 1; }
    if (!read_file(standalone_path, st)) { std::fprintf(stderr, "[EG-EMPIRICAL] FAIL missing %s\n", standalone_path.c_str()); return 1; }

    // Real Gate-0 cross-silicon minimum cosine vectors (768d / 512d / 256d shells).
    std::vector<double> g0_mi50_text, g0_bf16, g0_hlut4;
    double v = 0.0;
    for (const char* dim : {"768", "512", "256"}) {
        if (extract_nested(g0, "epyc_fp32_vs_mi50_fp32_text_min_cos", dim, v)) g0_mi50_text.push_back(v);
        if (extract_nested(g0, "epyc_fp32_vs_p150a_bf16_l1_min_cos", dim, v)) g0_bf16.push_back(v);
        if (extract_nested(g0, "epyc_fp32_vs_p150a_hlut4_l1_min_cos", dim, v)) g0_hlut4.push_back(v);
    }

    // Real Study-2 empirical H2-vs-H1 margins (MI50 FP32 measured on 28 unchunked documents).
    const std::vector<double> study2_deltas = extract_all(s2, "delta");                 // 28 per-document margins
    const std::vector<double> study2_means = extract_all(s2, "mean_margin_H2_minus_H1"); // 15 framing x shell means
    const std::vector<double> study2_medians = extract_all(s2, "median_margin");         // 15 framing x shell medians
    const std::vector<double> study2_pvals = extract_all(s2, "wilcoxon_p_two_sided");    // 15 framing x shell p-values

    // Real cross-silicon paired distribution: MI50 FP32 vs standalone 3x P150A L1 SRAM
    // 768d H2-vs-H1 mean margins across the 5 prompt framings (same 28 documents).
    std::vector<double> cross_mi50, cross_p150a;
    if (study2_means.size() >= 15U) {
        for (size_t k = 2U; k < study2_means.size(); k += 3U) cross_mi50.push_back(study2_means[k]);
    }
    {
        const size_t p = st.find("\"standalone_p150a_prompt_framings_768d\"");
        if (p != std::string::npos) {
            const size_t b = st.find('{', p);
            if (b != std::string::npos) {
                // Extract mean_margin_H2_minus_H1 within the standalone framing object.
                size_t depth = 0U;
                size_t e = b;
                for (; e < st.size(); ++e) {
                    if (st[e] == '{') ++depth;
                    else if (st[e] == '}') { --depth; if (depth == 0U) { ++e; break; } }
                }
                const std::string sub = st.substr(b, e - b);
                cross_p150a = extract_all(sub, "mean_margin_H2_minus_H1");
            }
        }
    }
    const std::vector<double> hist_a = histogram_logp(cross_mi50, 4);
    const std::vector<double> hist_b = histogram_logp(cross_p150a, 4);
    if (study2_deltas.size() < 28 || study2_means.size() < 15 || study2_medians.size() < 15 ||
        g0_bf16.size() != 3 || g0_hlut4.size() != 3 || g0_mi50_text.size() != 3 ||
        cross_mi50.size() < 5 || cross_p150a.size() < 5 || hist_a.size() != 4 || hist_b.size() != 4) {
        std::fprintf(stderr, "[EG-EMPIRICAL] FAIL incomplete empirical vectors (deltas=%zu means=%zu medians=%zu)\n",
                     study2_deltas.size(), study2_means.size(), study2_medians.size());
        return 1;
    }


    std::ostringstream o;
    o << "{\n"
      << "  \"schema\": \"bespoke-ontology.real-empirical-silicon-distributions.v1\",\n"
      << "  \"source_receipts\": [\n"
      << "    \"" << gate0_path << "\",\n"
      << "    \"" << study2_path << "\",\n"
      << "    \"" << standalone_path << "\"\n"
      << "  ],\n"
      << "  \"real_measured_silicon_only\": true,\n";
    emit_array(o, "gate0_mi50_text_min_cos", g0_mi50_text, 7, false);
    emit_array(o, "gate0_p150a_bf16_l1_min_cos", g0_bf16, 7, false);
    emit_array(o, "gate0_p150a_hlut4_l1_min_cos", g0_hlut4, 7, false);
    emit_array(o, "study2_per_document_deltas", study2_deltas, 6, false);
    emit_array(o, "study2_mean_margins", study2_means, 6, false);
    emit_array(o, "study2_median_margins", study2_medians, 6, false);
    emit_array(o, "study2_wilcoxon_p", study2_pvals, 10, false);
    emit_array(o, "cross_silicon_mi50_means_768d", cross_mi50, 6, false);
    emit_array(o, "cross_silicon_p150a_means_768d", cross_p150a, 7, false);
    emit_array(o, "histogram4_logp_mi50", hist_a, 8, false);
    emit_array(o, "histogram4_logp_p150a", hist_b, 8, false);
    o << "  \"n_cross_silicon_cosines\": " << (g0_mi50_text.size() + g0_bf16.size() + g0_hlut4.size()) << ",\n"
      << "  \"n_per_document_deltas\": " << study2_deltas.size() << ",\n"
      << "  \"n_mean_margins\": " << study2_means.size() << ",\n"
      << "  \"n_median_margins\": " << study2_medians.size() << ",\n"
      << "  \"histogram_bins\": 16\n"
      << "}\n";

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) { std::fprintf(stderr, "[EG-EMPIRICAL] FAIL cannot write %s\n", out_path.c_str()); return 1; }
    out << o.str();
    out.close();
    std::printf("[EG-EMPIRICAL] PASS real measured silicon distributions exported -> %s (cosines=%zu, deltas=%zu, means=%zu, medians=%zu)\n",
                out_path.c_str(), g0_mi50_text.size() + g0_bf16.size() + g0_hlut4.size(),
                study2_deltas.size(), study2_means.size(), study2_medians.size());
    return 0;
}
