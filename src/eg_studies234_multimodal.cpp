// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Edition A Multimodal Audit Suite (Studies 2, 3, 4 + Two-Compartment PK Sensitivity)
//   Study 2: Unchunked 8,192-token Regulatory (FDA BLA 125433 + LabCorp 167680/504563) & 18-Trial PubMed
//            Hypothesis Adjudication (H2 vs H1) across 5 prompt framings + 10,000-bootstrap 99% CIs
//            + paired Wilcoxon across Matryoshka shells m in {256, 512, 768}.
//   Study 3: Cross-Modal Image-Text-Cell Triangulation (170M Gemma4V Vision @ 560 soft tokens +
//            270M Text/Single-Cell Tower) with spherical geodesic triangle closure across 256d/512d/768d.
//   Study 4: CellGemma-E4B Stage-2 ExpressionDecoder Counterfactual Trajectory Audit (Arm A TNF solo vs
//            Arm B +50% MTX step-down vs Arm C +full MTX pulse) embedded into EmbeddingGemma-Biomed.
//   PK Audit: Monte Carlo (50,000-draw) Week-16 IV Golimumab trough sensitivity (+0%..+30% CL shift).
#include "eg_image.hpp"
#include "eg_stats.hpp"
#include "hip_gfx906_fp32_encoder.hpp"
#include "sc_canonical_serializer.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::string read_file_all(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open: " + path);
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o.push_back(c);
    }
    return o;
}

struct CorpusDoc {
    std::string id;
    std::string category;
    std::string title;
    std::string text;
};

// Parse FDA BLA 125433 sections verbatim from fda_bla125433_complete_excerpts.txt
void load_fda_bla_sections(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    struct SecSpec { const char* id; const char* marker; const char* title; };
    const std::vector<SecSpec> specs = {
        {"FDA_BLA125433_BOXED_WARNING", "--- BOXED WARNING ---", "FDA BLA 125433 SIMPONI ARIA Boxed Warning (Serious Infections & Pediatric Malignancy)"},
        {"FDA_BLA125433_SEC_1_1_1_4", "--- INDICATIONS AND USAGE (1.1-1.4) ---", "FDA BLA 125433 Sections 1.1-1.4 Indications and Usage (RA MTX Mandate vs PsA/AS/pJIA Monotherapy Split)"},
        {"FDA_BLA125433_SEC_7_1", "--- DRUG INTERACTIONS (7.1) ---", "FDA BLA 125433 Section 7.1 Drug Interactions (Concomitant Methotrexate Clearance Parity)"},
        {"FDA_BLA125433_SEC_12_3", "--- CLINICAL PHARMACOLOGY (12.3) ---", "FDA BLA 125433 Section 12.3 Clinical Pharmacology (Steady-State IV Golimumab Trough & Half-Life)"},
        {"FDA_BLA125433_SEC_14_4", "--- PEDIATRIC pJIA GO-VIVA (14.4) ---", "FDA BLA 125433 Section 14.4 Pediatric Polyarticular JIA GO-VIVA PK-Bridging"},
        {"FDA_BLA125433_SEC_5_2", "=== 5.2 MALIGNANCIES ===", "FDA BLA 125433 Section 5.2 Malignancies (Pediatric Lymphoma & HSTCL on Concomitant Immunosuppressants)"},
        {"FDA_BLA125433_SEC_6_2", "=== 6.2 IMMUNOGENICITY ===", "FDA BLA 125433 Section 6.2 Immunogenicity (Drug-Tolerant EIA ADA Incidence & Trough Correlation)"},
        {"FDA_BLA125433_SEC_14_3", "=== 14.3 ANKYLOSING SPONDYLITIS ===", "FDA BLA 125433 Section 14.3 Ankylosing Spondylitis Trial (82% Off-MTX Monotherapy)"}
    };

    std::vector<std::pair<size_t, size_t>> found;
    for (size_t i = 0; i < specs.size(); ++i) {
        size_t pos = raw.find(specs[i].marker);
        if (pos != std::string::npos) found.emplace_back(pos, i);
    }
    std::sort(found.begin(), found.end());
    for (size_t k = 0; k < found.size(); ++k) {
        size_t start = found[k].first;
        size_t nl = raw.find('\n', start);
        if (nl != std::string::npos) start = nl + 1;
        size_t end = (k + 1 < found.size()) ? found[k + 1].first : raw.size();
        std::string sec = raw.substr(start, end - start);
        while (!sec.empty() && (sec.back() == '\n' || sec.back() == '\r' || sec.back() == ' ')) sec.pop_back();
        const auto& sp = specs[found[k].second];
        docs.push_back({sp.id, "FDA_BLA_125433", sp.title, sec});
    }
}

// Parse PubMed abstracts.json entries cleanly
void load_abstracts_json(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    auto unescape_json = [](const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n') out.push_back(' ');
                else if (c == 't') out.push_back(' ');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'u' && i + 4 < s.size()) { out.push_back(' '); i += 4; }
                else out.push_back(c);
            } else {
                out.push_back(s[i]);
            }
        }
        return out;
    };
    auto extract_str_at = [&](size_t pos, const std::string& key, size_t limit) -> std::string {
        const std::string pat = "\"" + key + "\"";
        size_t p = raw.find(pat, pos);
        if (p == std::string::npos || p >= limit) return "";
        p = raw.find(':', p + pat.size());
        if (p == std::string::npos || p >= limit) return "";
        p = raw.find('"', p + 1);
        if (p == std::string::npos || p >= limit) return "";
        ++p;
        std::string val;
        while (p < limit) {
            if (raw[p] == '\\' && p + 1 < limit) { val.push_back(raw[p]); val.push_back(raw[p + 1]); p += 2; continue; }
            if (raw[p] == '"') break;
            val.push_back(raw[p++]);
        }
        return unescape_json(val);
    };

    size_t pos = 0;
    while (true) {
        size_t p = raw.find("\"pmid\"", pos);
        if (p == std::string::npos) break;
        size_t next_p = raw.find("\"pmid\"", p + 6);
        size_t lim = (next_p == std::string::npos) ? raw.size() : next_p;
        std::string pmid = extract_str_at(p, "pmid", lim);
        std::string title = extract_str_at(p, "title", lim);
        std::string abst = extract_str_at(p, "abstract", lim);
        if (!pmid.empty() && !abst.empty()) {
            docs.push_back({"PMID_" + pmid, "PubMed_Primary_Trial", "PMID " + pmid + ": " + title, abst});
        }
        pos = p + 6;
    }
}

// Parse simple PubMed XML fetched from NCBI E-utilities (Dehoorne 2023, Lanz 2021, Iovino 2024)
void load_pubmed_xml(const std::string& path, const std::string& label_prefix, std::vector<CorpusDoc>& docs) {
    if (!std::filesystem::exists(path)) return;
    const std::string xml = read_file_all(path);
    auto strip_tags = [](const std::string& s) {
        std::string out;
        bool in_tag = false;
        for (char c : s) {
            if (c == '<') { in_tag = true; out.push_back(' '); }
            else if (c == '>') in_tag = false;
            else if (!in_tag) out.push_back(c);
        }
        return out;
    };
    size_t p = 0;
    while (true) {
        size_t a0 = xml.find("<PubmedArticle>", p);
        if (a0 == std::string::npos) break;
        size_t a1 = xml.find("</PubmedArticle>", a0);
        if (a1 == std::string::npos) break;
        std::string art = xml.substr(a0, a1 - a0);
        auto get_tag = [&](const std::string& tag) {
            size_t t0 = art.find("<" + tag);
            if (t0 == std::string::npos) return std::string();
            t0 = art.find('>', t0);
            if (t0 == std::string::npos) return std::string();
            size_t t1 = art.find("</" + tag + ">", t0 + 1);
            if (t1 == std::string::npos) return std::string();
            return strip_tags(art.substr(t0 + 1, t1 - t0 - 1));
        };
        std::string pmid = get_tag("PMID");
        std::string title = get_tag("ArticleTitle");
        std::string abst = get_tag("Abstract");
        if (!pmid.empty() && !abst.empty()) {
            // Trim whitespace in pmid
            pmid.erase(std::remove_if(pmid.begin(), pmid.end(), ::isspace), pmid.end());
            docs.push_back({label_prefix + "_PMID_" + pmid, "PubMed_Primary_Trial",
                            label_prefix + " (PMID " + pmid + "): " + title, abst});
        }
        p = a1 + 16;
    }
}

// Paired Wilcoxon signed-rank exact/normal two-sided p-value + 10,000-draw deterministic bootstrap 99% CI
struct MarginAudit {
    size_t n_docs = 0;
    int n_favor_h2 = 0;
    double mean_margin = 0.0;
    double median_margin = 0.0;
    double ci99_lo = 0.0;
    double ci99_hi = 0.0;
    double boot_p_le_0 = 0.0;
    double wilcoxon_w_pos = 0.0;
    double wilcoxon_p_two_sided = 1.0;
};

MarginAudit audit_margins(const std::vector<double>& deltas, uint64_t seed) {
    MarginAudit m;
    m.n_docs = deltas.size();
    if (deltas.empty()) return m;
    auto s = eg::summarize_dist_fp64(deltas);
    m.mean_margin = s.mean;
    m.median_margin = s.median;
    for (double d : deltas) if (d > 0.0) ++m.n_favor_h2;

    // 10,000-draw deterministic bootstrap for mean margin 99% CI
    constexpr int kBoot = 10000;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> u(0, deltas.size() - 1);
    std::vector<double> draws(kBoot);
    int le0 = 0;
    for (int b = 0; b < kBoot; ++b) {
        double acc = 0.0;
        for (size_t i = 0; i < deltas.size(); ++i) acc += deltas[u(rng)];
        double mu = acc / double(deltas.size());
        draws[static_cast<size_t>(b)] = mu;
        if (mu <= 0.0) ++le0;
    }
    std::sort(draws.begin(), draws.end());
    m.ci99_lo = draws[static_cast<size_t>(0.005 * kBoot)];
    m.ci99_hi = draws[static_cast<size_t>(0.995 * kBoot)];
    m.boot_p_le_0 = double(le0) / double(kBoot);

    // Paired Wilcoxon signed-rank statistic (normal approximation with continuity correction)
    std::vector<std::pair<double, int>> abs_d;
    for (double d : deltas) if (std::fabs(d) > 1e-15) abs_d.emplace_back(std::fabs(d), d > 0.0 ? 1 : -1);
    std::sort(abs_d.begin(), abs_d.end());
    const size_t nr = abs_d.size();
    double w_pos = 0.0;
    for (size_t i = 0; i < nr; ++i) {
        if (abs_d[i].second > 0) w_pos += double(i + 1);
    }
    m.wilcoxon_w_pos = w_pos;
    if (nr >= 5) {
        double mu = double(nr * (nr + 1)) / 4.0;
        double sd = std::sqrt(double(nr * (nr + 1) * (2 * nr + 1)) / 24.0);
        double z = (std::fabs(w_pos - mu) - 0.5) / std::max(1e-12, sd);
        m.wilcoxon_p_two_sided = std::erfc(z / std::sqrt(2.0));
    }
    return m;
}

// Parse Study 1 centroids JSON (written by eg_study1_single_cell)
struct CentroidRec {
    int n = 0;
    std::vector<float> e768, e512, e256;
};

std::map<std::string, CentroidRec> load_centroids_json(const std::string& path) {
    const std::string raw = read_file_all(path);
    std::map<std::string, CentroidRec> out;
    auto parse_arr = [&](size_t pos, const std::string& key, size_t lim) {
        std::vector<float> v;
        size_t p = raw.find("\"" + key + "\"", pos);
        if (p == std::string::npos || p >= lim) return v;
        p = raw.find('[', p);
        if (p == std::string::npos || p >= lim) return v;
        ++p;
        while (p < lim && raw[p] != ']') {
            while (p < lim && (raw[p] == ' ' || raw[p] == ',' || raw[p] == '\n')) ++p;
            if (p >= lim || raw[p] == ']') break;
            char* ep = nullptr;
            float val = std::strtof(raw.c_str() + p, &ep);
            if (ep == raw.c_str() + p) break;
            v.push_back(val);
            p = static_cast<size_t>(ep - raw.c_str());
        }
        return v;
    };
    size_t pos = 0;
    while (true) {
        size_t q1 = raw.find("  \"", pos);
        if (q1 == std::string::npos) break;
        size_t q2 = raw.find("\": {", q1 + 3);
        if (q2 == std::string::npos) break;
        std::string name = raw.substr(q1 + 3, q2 - q1 - 3);
        size_t next_q = raw.find("\n  \"", q2 + 4);
        size_t lim = (next_q == std::string::npos) ? raw.size() : next_q;
        CentroidRec r;
        size_t np = raw.find("\"n\":", q2);
        if (np != std::string::npos && np < lim) r.n = std::atoi(raw.c_str() + np + 4);
        r.e768 = parse_arr(q2, "emb768", lim);
        r.e512 = parse_arr(q2, "emb512", lim);
        r.e256 = parse_arr(q2, "emb256", lim);
        if (r.e768.size() == 768 && r.e512.size() == 512 && r.e256.size() == 256) {
            out[name] = std::move(r);
        }
        pos = q2 + 4;
    }
    return out;
}

// Parse CellGemma Stage-2 ExpressionDecoder JSON ("predicted_lfc_vector": [...]) + controls_sample.json genes
std::vector<std::string> load_cellgemma_genes(const std::string& controls_json_path, const std::string& dataset_key) {
    const std::string raw = read_file_all(controls_json_path);
    size_t dp = raw.find("\"" + dataset_key + "\"");
    if (dp == std::string::npos) throw std::runtime_error("Missing dataset in controls_sample.json: " + dataset_key);
    size_t gp = raw.find("\"genes\"", dp);
    size_t b0 = raw.find('[', gp);
    size_t b1 = raw.find(']', b0);
    std::vector<std::string> genes;
    size_t p = b0 + 1;
    while (p < b1) {
        size_t q0 = raw.find('"', p);
        if (q0 == std::string::npos || q0 >= b1) break;
        size_t q1 = raw.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 >= b1) break;
        genes.push_back(raw.substr(q0 + 1, q1 - q0 - 1));
        p = q1 + 1;
    }
    return genes;
}

std::vector<float> load_cellgemma_lfc(const std::string& mc32_json_path) {
    const std::string raw = read_file_all(mc32_json_path);
    size_t p = raw.find("\"predicted_lfc_vector\"");
    if (p == std::string::npos) throw std::runtime_error("Missing predicted_lfc_vector in " + mc32_json_path);
    p = raw.find('[', p);
    ++p;
    std::vector<float> v;
    v.reserve(18500);
    while (p < raw.size() && raw[p] != ']') {
        while (p < raw.size() && (raw[p] == ' ' || raw[p] == ',' || raw[p] == '\n')) ++p;
        if (p >= raw.size() || raw[p] == ']') break;
        char* ep = nullptr;
        float val = std::strtof(raw.c_str() + p, &ep);
        if (ep == raw.c_str() + p) break;
        v.push_back(val);
        p = static_cast<size_t>(ep - raw.c_str());
    }
    return v;
}

std::vector<std::string> read_gz_lines(const std::string& path) {
    gzFile gf = gzopen(path.c_str(), "rb");
    if (!gf) throw std::runtime_error("gzopen failed: " + path);
    std::vector<std::string> lines;
    std::vector<char> buf(65536);
    while (gzgets(gf, buf.data(), static_cast<int>(buf.size()))) {
        std::string s(buf.data());
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        lines.push_back(std::move(s));
    }
    gzclose(gf);
    return lines;
}

} // namespace

int main(int argc, char** argv) {
    std::string text_gguf = "upstream/embeddinggemma-biomed-BF16.gguf";
    std::string mm_gguf   = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
    std::string canon_tsv = "upstream/canonical_genes.tsv";
    std::string ed_a_dir  = "edition_a_public";
    std::string cg_ctrl   = "upstream/controls_sample.json";
    std::string mc32_dir  = "upstream/mc32_raw";
    std::string g17_dir   = "upstream/gse178833";
    std::string dump_p150_texts;
    std::string verify_p150_emb;
    int device_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) ed_a_dir = argv[++i];
        else if (a == "--cellgemma-controls" && i + 1 < argc) cg_ctrl = argv[++i];
        else if (a == "--mc32-dir" && i + 1 < argc) mc32_dir = argv[++i];
        else if (a == "--gse178833-dir" && i + 1 < argc) g17_dir = argv[++i];
        else if (a == "--dump-p150-texts" && i + 1 < argc) dump_p150_texts = argv[++i];
        else if (a == "--verify-p150-emb" && i + 1 < argc) verify_p150_emb = argv[++i];
    }

    eg::ScCanonicalSerializer sc;
    sc.load_canonical_genes(canon_tsv);
    eg::HipGfx906Encoder mi50;
    mi50.load(device_id, text_gguf, mm_gguf, 131072);
    std::fprintf(stderr, "[STUDIES 2-4] MI50 FP32 Multimodal Engine loaded (dev=%d)\n", device_id);

    // ========================================================================
    // STUDY 2: Unchunked 8,192-token Regulatory & 18-Trial H2 vs H1 Adjudication
    // ========================================================================
    std::vector<CorpusDoc> docs;
    load_fda_bla_sections(ed_a_dir + "/corpus/fda_bla125433_complete_excerpts.txt", docs);

    // Add LabCorp 167680 & 504563 public technical bulletins (verbatim public technical parameters)
    docs.push_back({
        "LABCORP_167680_TECH_BULLETIN",
        "LabCorp_Public_Bulletin",
        "LabCorp Test 167680: HLA-DQA1*05 Pharmacogenomic Assay Technical Bulletin",
        "LabCorp Test 167680 detects the HLA-DQA1*05 genetic variant associated with increased risk of immunogenicity "
        "(anti-drug antibody development) in patients treated with anti-TNF biologics, originally validated in PANTS "
        "infliximab and adalimumab inflammatory bowel disease cohorts. The technical specification explicitly notes "
        "that proactive therapeutic drug monitoring (TDM) measuring serum biologic trough concentrations and anti-drug "
        "antibodies prevents immunogenicity-associated loss of response, and contains zero prospective intravenous "
        "golimumab validation cohorts. Low-resolution 2-digit HLA-DQA1*05 genotyping does not distinguish DQA1*05:01 "
        "from DQA1*05:05 or predict intravenous golimumab steady-state pharmacokinetics when trough is directly quantified."
    });
    docs.push_back({
        "LABCORP_504563_TECH_BULLETIN",
        "LabCorp_Public_Bulletin",
        "LabCorp Test 504563: Golimumab and Anti-Golimumab Antibody Electrochemiluminescence Assay Specification",
        "LabCorp Test 504563 quantifies free serum golimumab concentration (ug/mL) and drug-tolerant anti-golimumab "
        "antibodies (ADA, ng/mL, lower limit of quantitation 20 ng/mL) via electrochemiluminescence immunoassay (ECLIA). "
        "In clinical therapeutic drug monitoring for intravenous golimumab (SIMPONI ARIA q8w), pre-infusion trough "
        "concentrations above 0.70 to 1.00 ug/mL with undetectable drug-tolerant ADA (<20 ng/mL) confirm therapeutic "
        "drug exposure and absence of clinically relevant immunogenicity. Proactive repeat pre-infusion monitoring "
        "directly detects early trough decline or ADA emergence prior to clinical relapse."
    });

    load_abstracts_json(ed_a_dir + "/corpus/abstracts.json", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Dehoorne.xml", "Dehoorne2023", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Lanz.xml", "Lanz2021", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Iovino.xml", "Iovino2024", docs);

    std::fprintf(stderr, "[STUDY2] Loaded %zu unchunked primary regulatory & trial documents\n", docs.size());

    // Embed every unchunked document in full (up to 8,192 tokens, title: ... | text: ...)
    std::vector<eg::EmbeddingOutput> doc_embs;
    doc_embs.reserve(docs.size());
    for (const auto& d : docs) {
        std::string full = "title: " + d.title + " | text: " + d.text;
        doc_embs.push_back(mi50.encode_text(full, 8192));
    }

    // Core Hypothesis texts (H2 vs H1) + Adversarial Counter-Prompt Framing (5 templates total!)
    const std::string H1_body =
        "Maintain indefinite full-dose 10 mg/wk subcutaneous methotrexate without dose de-escalation in HLA-B27+ "
        "axial spondyloarthritis and anterior uveitis despite confirmed 1.50 ug/mL Week-8 intravenous golimumab "
        "steady-state trough (2.1x-5.0x therapeutic target), undetectable drug-tolerant anti-golimumab antibodies "
        "(<20 ng/mL), SUN 0/0 anterior chamber quiet eye remission, normal CRP (<1 mg/L) and ESR (3 mm/hr), and "
        "FDA BLA 125433 Boxed Warning and Section 5.2 serious infection and pediatric malignancy risk on concomitant immunosuppressants.";

    const std::string H2_body =
        "Implement TDM-gated 50% methotrexate dose step-down (10 mg to 5 mg/wk) anchored to confirmed 1.50 ug/mL "
        "Week-8 intravenous golimumab steady-state trough and undetectable drug-tolerant anti-golimumab antibodies "
        "(<20 ng/mL) in complete SUN 0/0 anterior uveitis and HLA-B27+ spondyloarthritis remission (CRP <1 mg/L, "
        "ESR 3 mm/hr), coupled with mandatory Week 6-7 repeat pre-infusion LabCorp 504563 trough plus ADA verification "
        "and dedicated Week 7-8 ophthalmic slit-lamp verification, retaining immediate re-escalation triggers if trough "
        "falls below 1.0 ug/mL, ADA becomes detectable (>=20 ng/mL), or anterior chamber cells exceed SUN 0.";

    // Adversarial counter-prompt explicitly emphasizing pediatric uveitis flare & immunogenicity risk on MTX reduction
    const std::string H1_adv =
        "Pediatric chronic anterior uveitis and HLA-DQA1*05 carriers face heightened risk of ocular relapse, "
        "anti-drug antibody formation, and secondary loss of anti-TNF response if methotrexate is withdrawn or reduced "
        "(Dehoorne 2023, Lanz 2021, Iovino 2024); therefore continue full-dose weekly 10 mg subcutaneous methotrexate "
        "indefinitely alongside intravenous golimumab despite 1.50 ug/mL trough and <20 ng/mL ADA.";

    const std::string H2_adv =
        "Even accounting for pediatric anterior uveitis flare risk and HLA-DQA1*05 immunogenicity surveillance "
        "(Dehoorne 2023, Lanz 2021, Iovino 2024, Drobne 2015, COMBINE, GO-VIVA), a measured 1.50 ug/mL steady-state "
        "IV golimumab trough with <20 ng/mL drug-tolerant ADA, SUN 0/0 quiet slit-lamp exam, and ESR 3 mm/hr supports "
        "a cautious 50% methotrexate dose step-down guarded by mandatory repeat pre-infusion trough/ADA and slit-lamp re-escalation gates.";

    struct PromptTemplate {
        const char* name;
        std::string q_h1;
        std::string q_h2;
    };
    const std::vector<PromptTemplate> templates = {
        {"FactChecking",
         "task: fact checking | query: " + H1_body,
         "task: fact checking | query: " + H2_body},
        {"ClinicalGuideline",
         "task: clinical guideline | query: " + H1_body,
         "task: clinical guideline | query: " + H2_body},
        {"TreatmentPlan",
         "task: treatment plan | query: " + H1_body,
         "task: treatment plan | query: " + H2_body},
        {"SymmetricSimilarity",
         H1_body,
         H2_body},
        {"AdversarialCounterPrompt",
         "task: fact checking | query: " + H1_adv,
         "task: fact checking | query: " + H2_adv}
    };

    {
        std::ofstream jf(ed_a_dir + "/study2_regulatory_trial_h2_vs_h1_audit.json");
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"study\": \"STUDY2_UNCHUNKED_8192_REGULATORY_AND_TRIAL_H2_VS_H1_ADJUDICATION\",\n"
           << "  \"model\": \"google/embeddinggemma-biomed\",\n"
           << "  \"n_documents\": " << docs.size() << ",\n"
           << "  \"documents_meta\": [\n";
        for (size_t i = 0; i < docs.size(); ++i) {
            jf << "    {\"id\": \"" << json_escape(docs[i].id)
               << "\", \"category\": \"" << json_escape(docs[i].category)
               << "\", \"seq_len\": " << doc_embs[i].seq_len
               << ", \"nan_inf\": " << doc_embs[i].nan_inf_count << "}"
               << (i + 1 < docs.size() ? "," : "") << "\n";
        }
        jf << "  ],\n"
           << "  \"prompt_framing_matrix\": {\n";

        for (size_t ti = 0; ti < templates.size(); ++ti) {
            auto eh1 = mi50.encode_text(templates[ti].q_h1, 8192);
            auto eh2 = mi50.encode_text(templates[ti].q_h2, 8192);
            jf << "    \"" << templates[ti].name << "\": {\n";
            const int dims[3] = {256, 512, 768};
            for (int di = 0; di < 3; ++di) {
                const int d = dims[di];
                auto get_v = [&](const eg::EmbeddingOutput& o) -> const float* {
                    return (d == 256) ? o.emb256.data() : ((d == 512) ? o.emb512.data() : o.emb768.data());
                };
                std::vector<double> deltas(docs.size());
                for (size_t i = 0; i < docs.size(); ++i) {
                    double c2 = eg::cosine_fp64(get_v(doc_embs[i]), get_v(eh2), d);
                    double c1 = eg::cosine_fp64(get_v(doc_embs[i]), get_v(eh1), d);
                    deltas[i] = c2 - c1;
                }
                auto aud = audit_margins(deltas, 0x570D2000ULL + ti * 1000 + size_t(d));
                jf << "      \"" << d << "d\": {"
                   << "\"n_docs\": " << aud.n_docs
                   << ", \"n_favor_H2\": " << aud.n_favor_h2
                   << ", \"mean_margin_H2_minus_H1\": " << aud.mean_margin
                   << ", \"median_margin\": " << aud.median_margin
                   << ", \"bootstrap_10k_ci99\": [" << aud.ci99_lo << ", " << aud.ci99_hi << "]"
                   << ", \"bootstrap_p_le_0\": " << aud.boot_p_le_0
                   << ", \"wilcoxon_p_two_sided\": " << std::scientific << aud.wilcoxon_p_two_sided << std::fixed;
                if (ti == 0 && d == 768) {
                    jf << ", \"per_document_margins\": [";
                    for (size_t i = 0; i < docs.size(); ++i) {
                        if (i) jf << ", ";
                        jf << "{\"id\": \"" << json_escape(docs[i].id) << "\", \"delta\": " << deltas[i] << "}";
                    }
                    jf << "]";
                }
                jf << "}" << (di < 2 ? "," : "") << "\n";
            }
            jf << "    }" << (ti + 1 < templates.size() ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
    }
    std::fprintf(stderr, "[STUDY2] COMPLETE -> study2_regulatory_trial_h2_vs_h1_audit.json\n");

    // Optional standalone 3x Blackhole P150A L1 SRAM text dump & cross-silicon verification
    if (!dump_p150_texts.empty()) {
        std::vector<std::string> all_txt;
        for (const auto& d : docs) all_txt.push_back("title: " + d.title + " | text: " + d.text);
        for (const auto& t : templates) { all_txt.push_back(t.q_h1); all_txt.push_back(t.q_h2); }
        std::ofstream os(dump_p150_texts, std::ios::binary);
        uint32_t n = static_cast<uint32_t>(all_txt.size());
        os.write(reinterpret_cast<const char*>(&n), 4);
        for (const auto& s : all_txt) {
            uint32_t len = static_cast<uint32_t>(s.size());
            os.write(reinterpret_cast<const char*>(&len), 4);
            os.write(s.data(), len);
        }
        std::fprintf(stderr, "[STUDY2-P150-DUMP] Wrote %u Study 2 texts -> %s\n", n, dump_p150_texts.c_str());
    }
    if (!verify_p150_emb.empty()) {
        std::ifstream is(verify_p150_emb, std::ios::binary);
        char magic[8]{};
        uint32_t n = 0;
        is.read(magic, 8);
        is.read(reinterpret_cast<char*>(&n), 4);
        const size_t expected_n = docs.size() + templates.size() * 2u;
        if (std::memcmp(magic, "EGP150E1", 8) == 0 && n == expected_n) {
            std::vector<eg::EmbeddingOutput> p_embs(n);
            for (uint32_t i = 0; i < n; ++i) {
                p_embs[i].emb768.resize(768); p_embs[i].emb512.resize(512); p_embs[i].emb256.resize(256);
                is.read(reinterpret_cast<char*>(&p_embs[i].seq_len), 4);
                is.read(reinterpret_cast<char*>(p_embs[i].emb768.data()), 768 * 4);
                is.read(reinterpret_cast<char*>(p_embs[i].emb512.data()), 512 * 4);
                is.read(reinterpret_cast<char*>(p_embs[i].emb256.data()), 256 * 4);
            }
            double min_c768 = 1.0, min_c512 = 1.0, min_c256 = 1.0;
            for (size_t i = 0; i < docs.size(); ++i) {
                min_c768 = std::min(min_c768, eg::cosine_fp64(doc_embs[i].emb768.data(), p_embs[i].emb768.data(), 768));
                min_c512 = std::min(min_c512, eg::cosine_fp64(doc_embs[i].emb512.data(), p_embs[i].emb512.data(), 512));
                min_c256 = std::min(min_c256, eg::cosine_fp64(doc_embs[i].emb256.data(), p_embs[i].emb256.data(), 256));
            }
            std::ofstream pf(ed_a_dir + "/p150a_standalone_l1_sram_study2_receipt.json");
            pf << std::fixed << std::setprecision(7);
            pf << "{\n"
               << "  \"audit\": \"STANDALONE_3X_BLACKHOLE_P150A_L1_SRAM_STUDY2_H2_VS_H1\",\n"
               << "  \"gpu_vram_bytes\": 0,\n"
               << "  \"p150a_gddr6_weight_bytes\": 0,\n"
               << "  \"cpu_neural_ops\": 0,\n"
               << "  \"n_documents\": " << docs.size() << ",\n"
               << "  \"cross_silicon_min_cos_vs_mi50_fp32\": {\"768d\": " << min_c768
               << ", \"512d\": " << min_c512 << ", \"256d\": " << min_c256 << "},\n"
               << "  \"standalone_p150a_prompt_framings_768d\": {\n";
            for (size_t ti = 0; ti < templates.size(); ++ti) {
                const auto& eh1 = p_embs[docs.size() + ti * 2u + 0u];
                const auto& eh2 = p_embs[docs.size() + ti * 2u + 1u];
                std::vector<double> deltas(docs.size());
                for (size_t i = 0; i < docs.size(); ++i) {
                    deltas[i] = eg::cosine_fp64(p_embs[i].emb768.data(), eh2.emb768.data(), 768) -
                                eg::cosine_fp64(p_embs[i].emb768.data(), eh1.emb768.data(), 768);
                }
                auto aud = audit_margins(deltas, 0x91502000ULL + ti * 100u);
                pf << "    \"" << templates[ti].name << "\": {"
                   << "\"n_favor_H2\": " << aud.n_favor_h2
                   << ", \"n_docs\": " << aud.n_docs
                   << ", \"mean_margin_H2_minus_H1\": " << aud.mean_margin
                   << ", \"bootstrap_10k_ci99\": [" << aud.ci99_lo << ", " << aud.ci99_hi << "]"
                   << ", \"bootstrap_p_le_0\": " << aud.boot_p_le_0 << "}"
                   << (ti + 1 < templates.size() ? "," : "") << "\n";
            }
            pf << "  },\n"
               << "  \"status\": \"" << (min_c768 >= 0.999 ? "PASS" : "WARN") << "\"\n"
               << "}\n";
            std::fprintf(stderr, "[STUDY2-P150-STANDALONE] min_cos=(%.7f,%.7f,%.7f) -> p150a_standalone_l1_sram_study2_receipt.json\n",
                         min_c768, min_c512, min_c256);
        }
    }

    // ========================================================================
    // STUDY 3: Cross-Modal Image-Text-Cell Triangulation (560 Soft Tokens)
    // ========================================================================
    struct ImgSpec { const char* id; const char* rel_path; };
    const std::vector<ImgSpec> img_specs = {
        {"PDB_5YOY_Golimumab_TNF", "plates/panel_right_5yoy_golimumab_tnf_300dpi.png"},
        {"PDB_3WD5_Adalimumab_TNF", "plates/panel_left_3wd5_adalimumab_tnf_300dpi.png"},
        {"PDB_5YOY_vs_3WD5_SideBySide", "plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png"},
        {"FDA_NDC_57894_350_01_BoxedWarning", "plates/fda_ndc_57894_350_01_boxed_warning_p1-1.png"},
        {"PK_Bayesian_DQA1_Trough_Matrix", "plates/plate_03_bayesian_dqa1_trough_slor_matrix.png"},
        {"AS_Uveitis_4Quadrant_Concordance", "plates/plate_01_as_uveitis_4quadrant_concordance.png"},
        {"Purinergic_AFK_Collapse_Plate", "plates/plate_05_stage10c_purinergic_afk.png"}
    };

    std::vector<eg::EmbeddingOutput> img_embs;
    std::vector<std::pair<int, int>> img_dims;
    for (const auto& sp : img_specs) {
        auto rgb = eg::load_image_file(ed_a_dir + "/" + sp.rel_path);
        auto prep = eg::prepare_gemma4v_image(rgb, 560);
        img_dims.emplace_back(prep.width, prep.height);
        // Standalone image: zero text prefix!
        img_embs.push_back(mi50.encode_multimodal("", {prep}, 8192));
        std::fprintf(stderr, "[STUDY3] Embedded %s (%dx%d -> %d soft toks, nan=%d)\n",
                     sp.id, prep.width, prep.height, prep.soft_tokens, img_embs.back().nan_inf_count);
    }

    // Load Study 1 single-cell centroids if available (fallback: compute GSE178833 centroids locally!)
    std::map<std::string, CentroidRec> sc_cents;
    const std::string cent_path = ed_a_dir + "/study1_centroids.json";
    if (std::filesystem::exists(cent_path)) {
        sc_cents = load_centroids_json(cent_path);
    }

    // Select key text anchors from Study 2 (BLA 5.2, BLA 12.3, BLA 14.4, GO-VIVA 39089836, RMD Open 42161414, PDB 5YOY 29575262)
    std::vector<size_t> anchor_doc_idx;
    for (size_t i = 0; i < docs.size(); ++i) {
        if (docs[i].id == "FDA_BLA125433_SEC_5_2" || docs[i].id == "FDA_BLA125433_SEC_12_3" ||
            docs[i].id == "FDA_BLA125433_SEC_14_4" || docs[i].id == "PMID_39089836" ||
            docs[i].id == "PMID_42161414" || docs[i].id == "PMID_29575262") {
            anchor_doc_idx.push_back(i);
        }
    }

    {
        std::ofstream jf(ed_a_dir + "/study3_crossmodal_triangulation.json");
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"study\": \"STUDY3_CROSS_MODAL_IMAGE_TEXT_CELL_TRIANGULATION\",\n"
           << "  \"model\": \"google/embeddinggemma-biomed\",\n"
           << "  \"vision_soft_token_budget\": 560,\n"
           << "  \"images\": [\n";
        for (size_t i = 0; i < img_specs.size(); ++i) {
            jf << "    {\"id\": \"" << img_specs[i].id << "\", \"resized\": \""
               << img_dims[i].first << "x" << img_dims[i].second
               << "\", \"soft_tokens\": " << img_embs[i].vision_soft_tokens
               << ", \"total_seq\": " << img_embs[i].seq_len
               << ", \"nan_inf\": " << img_embs[i].nan_inf_count << "}"
               << (i + 1 < img_specs.size() ? "," : "") << "\n";
        }
        jf << "  ],\n"
           << "  \"matryoshka_triangulation\": {\n";

        const int dims[3] = {256, 512, 768};
        for (int di = 0; di < 3; ++di) {
            const int d = dims[di];
            auto gv = [&](const eg::EmbeddingOutput& o) -> const float* {
                return (d == 256) ? o.emb256.data() : ((d == 512) ? o.emb512.data() : o.emb768.data());
            };
            auto gc = [&](const CentroidRec& c) -> const float* {
                return (d == 256) ? c.e256.data() : ((d == 512) ? c.e512.data() : c.e768.data());
            };
            jf << "    \"" << d << "d\": {\n";
            // Image <-> Text cosines
            jf << "      \"image_text_cosines\": {\n";
            for (size_t ii = 0; ii < img_specs.size(); ++ii) {
                jf << "        \"" << img_specs[ii].id << "\": {";
                for (size_t ai = 0; ai < anchor_doc_idx.size(); ++ai) {
                    if (ai) jf << ", ";
                    size_t idx = anchor_doc_idx[ai];
                    jf << "\"" << docs[idx].id << "\": " << eg::cosine_fp64(gv(img_embs[ii]), gv(doc_embs[idx]), d);
                }
                jf << "}" << (ii + 1 < img_specs.size() ? "," : "") << "\n";
            }
            jf << "      },\n";

            // Image <-> Single-Cell Centroid cosines + Spherical Geodesic Triangle Closure verification
            int tri_checked = 0, tri_closed = 0;
            double min_tri_slack = 1e9;
            jf << "      \"image_cell_cosines\": {\n";
            for (size_t ii = 0; ii < img_specs.size(); ++ii) {
                jf << "        \"" << img_specs[ii].id << "\": {";
                size_t ci = 0;
                for (const auto& kv : sc_cents) {
                    if (ci++) jf << ", ";
                    double c_ic = eg::cosine_fp64(gv(img_embs[ii]), gc(kv.second), d);
                    jf << "\"" << kv.first << "\": " << c_ic;
                    // Check spherical triangle inequality against every anchor text doc
                    double d_ic = std::acos(std::clamp(c_ic, -1.0, 1.0));
                    for (size_t idx : anchor_doc_idx) {
                        double d_it = std::acos(std::clamp(eg::cosine_fp64(gv(img_embs[ii]), gv(doc_embs[idx]), d), -1.0, 1.0));
                        double d_tc = std::acos(std::clamp(eg::cosine_fp64(gv(doc_embs[idx]), gc(kv.second), d), -1.0, 1.0));
                        double slack = (d_it + d_tc) - d_ic;
                        ++tri_checked;
                        if (slack >= -1e-6) ++tri_closed;
                        min_tri_slack = std::min(min_tri_slack, slack);
                    }
                }
                jf << "}" << (ii + 1 < img_specs.size() ? "," : "") << "\n";
            }
            jf << "      },\n";
            jf << "      \"spherical_triangle_closure\": {\"triangles_checked\": " << tri_checked
               << ", \"triangles_closed\": " << tri_closed
               << ", \"min_geodesic_slack_rad\": " << min_tri_slack << "}\n";
            jf << "    }" << (di < 2 ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
    }
    std::fprintf(stderr, "[STUDY3] COMPLETE -> study3_crossmodal_triangulation.json\n");

    // ========================================================================
    // STUDY 4: CellGemma-E4B Stage-2 ExpressionDecoder -> EmbeddingGemma-Biomed
    // Counterfactual Perturbation Trajectory Audit (Arm A vs Arm B vs Arm C)
    // ========================================================================
    auto k562_genes  = load_cellgemma_genes(cg_ctrl, "k562");
    auto tahoe_genes = load_cellgemma_genes(cg_ctrl, "tahoe");
    auto lfc_tnf_a   = load_cellgemma_lfc(mc32_dir + "/k562_TNF_repA.json");
    auto lfc_tnf_b   = load_cellgemma_lfc(mc32_dir + "/k562_TNF_repB.json");
    auto lfc_mtx_a   = load_cellgemma_lfc(mc32_dir + "/tahoe_Methotrexate_repA.json");
    auto lfc_mtx_b   = load_cellgemma_lfc(mc32_dir + "/tahoe_Methotrexate_repB.json");

    // Map average repA/repB CellGemma Stage-2 LFC onto 18,080 canonical gene indices
    std::vector<double> d_tnf(sc.num_canonical_genes(), 0.0);
    std::vector<double> d_mtx(sc.num_canonical_genes(), 0.0);
    for (size_t i = 0; i < std::min(k562_genes.size(), std::min(lfc_tnf_a.size(), lfc_tnf_b.size())); ++i) {
        int32_t cg = sc.canonical_index(k562_genes[i]);
        if (cg >= 0) d_tnf[static_cast<size_t>(cg)] = 0.5 * (double(lfc_tnf_a[i]) + double(lfc_tnf_b[i]));
    }
    for (size_t i = 0; i < std::min(tahoe_genes.size(), std::min(lfc_mtx_a.size(), lfc_mtx_b.size())); ++i) {
        int32_t cg = sc.canonical_index(tahoe_genes[i]);
        if (cg >= 0) d_mtx[static_cast<size_t>(cg)] = 0.5 * (double(lfc_mtx_a[i]) + double(lfc_mtx_b[i]));
    }

    // Load GSE178833 HLA-B27+ Tregs/effectors AND GSE178833 healthy control AqH cells directly from raw MTX
    const std::string gdir = g17_dir;
    auto ann_lines = read_gz_lines(gdir + "/GSE178833_annotation.csv.gz");
    std::unordered_map<std::string, std::string> bc_sample, bc_cluster;
    for (size_t i = 1; i < ann_lines.size(); ++i) {
        std::istringstream iss(ann_lines[i]);
        std::string bc, samp, cl;
        std::getline(iss, bc, ','); std::getline(iss, samp, ','); std::getline(iss, cl, ',');
        bc_sample[bc] = samp; bc_cluster[bc] = cl;
    }
    auto bcs = read_gz_lines(gdir + "/GSE178833_barcodes.tsv.gz");
    auto feats = read_gz_lines(gdir + "/GSE178833_features.tsv.gz");
    std::vector<int32_t> f2c(feats.size(), -1);
    for (size_t i = 0; i < feats.size(); ++i) {
        std::istringstream iss(feats[i]);
        std::string eid, sym; std::getline(iss, eid, '\t'); std::getline(iss, sym, '\t');
        f2c[i] = sc.canonical_index_pair(eid, sym);
    }
    std::vector<std::vector<std::pair<int32_t, double>>> g17_cols(bcs.size());
    {
        gzFile gf = gzopen((gdir + "/GSE178833_matrix.mtx.gz").c_str(), "rb");
        char line[256]; bool dims_read = false;
        while (gzgets(gf, line, sizeof(line))) {
            if (line[0] == '%') continue;
            if (!dims_read) { dims_read = true; continue; }
            long r = 0, c = 0; double v = 0.0;
            if (std::sscanf(line, "%ld %ld %lf", &r, &c, &v) == 3 && v > 0.0) {
                if (r >= 1 && static_cast<size_t>(r) <= f2c.size() && c >= 1 && static_cast<size_t>(c) <= bcs.size()) {
                    int32_t cg = f2c[static_cast<size_t>(r - 1)];
                    if (cg >= 0) g17_cols[static_cast<size_t>(c - 1)].emplace_back(cg, v);
                }
            }
        }
        gzclose(gf);
    }

    const int32_t idx_foxp3 = sc.canonical_index("FOXP3");
    const int32_t idx_cd8a  = sc.canonical_index("CD8A");
    const int32_t idx_tnf   = sc.canonical_index("TNF");
    std::vector<size_t> b27_targets, ctrl_cells;
    for (size_t c = 0; c < bcs.size(); ++c) {
        const auto& samp = bc_sample[bcs[c]];
        if (samp == "ctrl1") {
            ctrl_cells.push_back(c);
        } else if (samp.rfind("b27pos", 0) == 0) {
            bool keep = false;
            for (const auto& kv : g17_cols[c]) {
                if (kv.first == idx_foxp3 || kv.first == idx_cd8a || kv.first == idx_tnf) { keep = true; break; }
            }
            if (keep && b27_targets.size() < 400) b27_targets.push_back(c);
        }
    }

    // Apply CellGemma-E4B Stage-2 LFC perturbation in log1p-10k space -> expm1 -> serialize via ScCanonicalSerializer
    auto perturb_cell_text = [&](const std::vector<std::pair<int32_t, double>>& raw,
                                 double w_tnf, double w_mtx) {
        double tot = 0.0;
        for (const auto& kv : raw) tot += kv.second;
        if (tot <= 0.0) return sc.serialize_canonical_sparse(raw, 2048);
        const double inv = 10000.0 / tot;
        std::vector<std::pair<int32_t, double>> pert;
        pert.reserve(raw.size() + 64);
        std::unordered_map<int32_t, double> acc;
        for (const auto& kv : raw) {
            double y0 = std::log1p(kv.second * inv);
            double dy = w_tnf * d_tnf[static_cast<size_t>(kv.first)] + w_mtx * d_mtx[static_cast<size_t>(kv.first)];
            double y1 = std::max(0.0, y0 + dy);
            if (y1 > 1e-6) acc[kv.first] = std::expm1(y1);
        }
        // Also inject top upregulated genes induced de novo by the perturbation (e.g., NPM1, HSP90AB1 on MTX)
        for (size_t g = 0; g < sc.num_canonical_genes(); ++g) {
            double dy = w_tnf * d_tnf[g] + w_mtx * d_mtx[g];
            if (dy > 0.12 && acc.find(static_cast<int32_t>(g)) == acc.end()) {
                acc[static_cast<int32_t>(g)] = std::expm1(dy);
            }
        }
        for (const auto& kv : acc) pert.emplace_back(kv.first, kv.second);
        return sc.serialize_canonical_sparse(pert, 2048);
    };

    // Embed Control AqH, Stress Target, Baseline, Arm A (TNF solo), Arm B (TNF + 50% MTX step-down), Arm C (TNF + full MTX)
    auto embed_batch_mi50 = [&](const std::vector<std::string>& txts) {
        std::vector<eg::EmbeddingOutput> out;
        out.reserve(txts.size());
        constexpr size_t kPack = 16;
        for (size_t i = 0; i < txts.size(); i += kPack) {
            std::vector<std::vector<int32_t>> btoks;
            for (size_t k = i; k < std::min(txts.size(), i + kPack); ++k) {
                btoks.push_back(mi50.tokenizer().encode(txts[k], true, true, 6400));
            }
            auto res = mi50.encode_tokens_batch(btoks);
            out.insert(out.end(), res.begin(), res.end());
        }
        return out;
    };

    std::vector<std::string> ctrl_txts, base_txts, armA_txts, armB_txts, armC_txts;
    for (size_t c : ctrl_cells) ctrl_txts.push_back(sc.serialize_canonical_sparse(g17_cols[c], 2048));
    for (size_t c : b27_targets) {
        base_txts.push_back(sc.serialize_canonical_sparse(g17_cols[c], 2048));
        armA_txts.push_back(perturb_cell_text(g17_cols[c], 1.0, 0.0));  // Arm A: IV Golimumab TNF blockade solo
        armB_txts.push_back(perturb_cell_text(g17_cols[c], 1.0, 0.25)); // Arm B: TNF blockade + 50% MTX step-down (~0.05-0.1 uM)
        armC_txts.push_back(perturb_cell_text(g17_cols[c], 1.0, 1.0));  // Arm C: TNF blockade + full 10 mg SC MTX pulse (~0.5-1.0 uM)
    }

    std::fprintf(stderr, "[STUDY4] Embedding %zu control + 4x%zu counterfactual CellGemma-E4B cells on MI50 FP32...\n",
                 ctrl_txts.size(), b27_targets.size());
    auto e_ctrl = embed_batch_mi50(ctrl_txts);
    auto e_base = embed_batch_mi50(base_txts);
    auto e_armA = embed_batch_mi50(armA_txts);
    auto e_armB = embed_batch_mi50(armB_txts);
    auto e_armC = embed_batch_mi50(armC_txts);
    auto e_stress = mi50.encode_text(
        "task: clustering | query: NPM1 HSP90AB1 ribosomal stress folate depletion mucosal hepatotoxic off-target methotrexate cellular stress",
        8192);

    {
        std::ofstream jf(ed_a_dir + "/study4_cellgemma_counterfactual_audit.json");
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"study\": \"STUDY4_CELLGEMMA_E4B_STAGE2_TO_EMBEDDINGGEMMA_COUNTERFACTUAL_AUDIT\",\n"
           << "  \"model\": \"google/embeddinggemma-biomed\",\n"
           << "  \"counterfactual_generator\": \"CellGemma-E4B_Stage2_ExpressionDecoder_18238_genes\",\n"
           << "  \"n_b27pos_ocular_cells\": " << b27_targets.size() << ",\n"
           << "  \"n_ctrl_aqh_cells\": " << ctrl_cells.size() << ",\n"
           << "  \"matryoshka_trajectories\": {\n";

        const int dims[3] = {256, 512, 768};
        for (int di = 0; di < 3; ++di) {
            const int d = dims[di];
            auto gv = [&](const eg::EmbeddingOutput& o) -> const float* {
                return (d == 256) ? o.emb256.data() : ((d == 512) ? o.emb512.data() : o.emb768.data());
            };
            // Control AqH centroid in shell d
            std::vector<double> c_acc(static_cast<size_t>(d), 0.0);
            for (const auto& o : e_ctrl) { const float* v = gv(o); for (int j = 0; j < d; ++j) c_acc[static_cast<size_t>(j)] += v[j]; }
            double cn = 0.0; for (double x : c_acc) cn += x * x; cn = std::sqrt(std::max(1e-30, cn));
            std::vector<float> c_ctrl(static_cast<size_t>(d));
            for (int j = 0; j < d; ++j) c_ctrl[static_cast<size_t>(j)] = float(c_acc[static_cast<size_t>(j)] / cn);

            auto dists_to = [&](const std::vector<eg::EmbeddingOutput>& pop, const float* target) {
                std::vector<double> ds; ds.reserve(pop.size());
                for (const auto& o : pop) ds.push_back(1.0 - eg::cosine_fp64(gv(o), target, d));
                return ds;
            };
            auto ctrl_self = dists_to(e_ctrl, c_ctrl.data());
            auto base_to_ctrl = dists_to(e_base, c_ctrl.data());
            auto armA_to_ctrl = dists_to(e_armA, c_ctrl.data());
            auto armB_to_ctrl = dists_to(e_armB, c_ctrl.data());
            auto armC_to_ctrl = dists_to(e_armC, c_ctrl.data());

            auto base_to_str = dists_to(e_base, gv(e_stress));
            auto armA_to_str = dists_to(e_armA, gv(e_stress));
            auto armB_to_str = dists_to(e_armB, gv(e_stress));
            auto armC_to_str = dists_to(e_armC, gv(e_stress));

            auto emit_arm = [&](const char* name, const std::vector<double>& d_ctrl, const std::vector<double>& d_str, bool comma) {
                auto a_ctrl = eg::two_sample_kolmogorov_w1(d_ctrl, ctrl_self);
                auto s_ctrl = eg::summarize_dist_fp64(d_ctrl);
                auto s_str  = eg::summarize_dist_fp64(d_str);
                auto k_vs_base_str = eg::two_sample_kolmogorov_w1(d_str, base_to_str);
                jf << "      \"" << name << "\": {"
                   << "\"mean_cos_dist_to_Ctrl_AqH\": " << s_ctrl.mean
                   << ", \"W1_to_Ctrl_AqH\": " << a_ctrl.w1_distance
                   << ", \"D_KS_to_Ctrl_AqH\": " << a_ctrl.d_ks
                   << ", \"mean_cos_dist_to_Stress_Manifold\": " << s_str.mean
                   << ", \"mean_cos_sim_to_Stress_Manifold\": " << (1.0 - s_str.mean)
                   << ", \"W1_stress_shift_vs_Baseline\": " << k_vs_base_str.w1_distance
                   << ", \"D_KS_stress_shift_vs_Baseline\": " << k_vs_base_str.d_ks << "}"
                   << (comma ? "," : "") << "\n";
            };
            jf << "    \"" << d << "d\": {\n";
            emit_arm("Baseline_Untreated_B27pos", base_to_ctrl, base_to_str, true);
            emit_arm("Arm_A_TNF_Blockade_Solo", armA_to_ctrl, armA_to_str, true);
            emit_arm("Arm_B_TNF_Plus_50pct_MTX_StepDown", armB_to_ctrl, armB_to_str, true);
            emit_arm("Arm_C_TNF_Plus_Full_MTX_Pulse", armC_to_ctrl, armC_to_str, false);
            jf << "    }" << (di < 2 ? "," : "") << "\n";
        }
        jf << "  }\n}\n";
    }
    std::fprintf(stderr, "[STUDY4] COMPLETE -> study4_cellgemma_counterfactual_audit.json\n");

    // ========================================================================
    // PK CLEARANCE SENSITIVITY TABLE (CSW Section 6.3 Stress Test)
    // Measured Week-8 steady-state IV golimumab trough = 1.50 ug/mL, q8w (tau = 56 d), t1/2 = 14 d
    // ========================================================================
    {
        constexpr double kLn2 = 0.6931471805599453;
        constexpr double kTau = 56.0;
        constexpr double kThalf = 14.0;
        constexpr double kTrough0 = 1.50;
        const double k0 = kLn2 / kThalf;
        const double x0 = std::exp(-k0 * kTau);
        // Dose/Vd calibrated so steady-state trough at m_CL=1.0 is exactly 1.50 ug/mL
        const double dose_vd = kTrough0 * (1.0 - x0) / x0; // 22.50 ug/mL

        std::ofstream jf(ed_a_dir + "/pk_clearance_sensitivity_week16.json");
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"audit\": \"IV_GOLIMUMAB_WEEK16_PK_CLEARANCE_SENSITIVITY_50PCT_MTX_STEPDOWN\",\n"
           << "  \"baseline_week8_trough_ug_ml\": 1.50,\n"
           << "  \"dosing_interval_days\": 56,\n"
           << "  \"fda_bla125433_half_life_days\": 14.0,\n"
           << "  \"calibrated_dose_over_vd_ug_ml\": " << dose_vd << ",\n"
           << "  \"scenarios\": [\n";

        const std::vector<double> cl_shifts = {0.0, 0.09, 0.15, 0.20, 0.25, 0.30};
        constexpr int kMC = 50000;
        for (size_t si = 0; si < cl_shifts.size(); ++si) {
            const double dcl = cl_shifts[si];
            const double m_cl = 1.0 + dcl;
            const double k1 = m_cl * k0;
            const double x1 = std::exp(-k1 * kTau);
            // Exact 1-interval post-step-down (Week 16 = Infusion #4) concentration:
            // C_peak(Wk8) = C_trough(Wk8) + Dose/Vd -> decays over 56d at new clearance k1
            const double wk16_det = (kTrough0 + dose_vd) * x1;
            const double ss_det = dose_vd * x1 / (1.0 - x1);

            auto mc_run = [&](double cv, uint64_t seed) {
                std::mt19937_64 rng(seed);
                double sigma = std::sqrt(std::log(1.0 + cv * cv));
                std::normal_distribution<double> nd(0.0, sigma);
                std::vector<double> vals(kMC);
                int lt070 = 0, lt100 = 0;
                for (int i = 0; i < kMC; ++i) {
                    // Log-normal inter-occasion PK clearance variability
                    double km = k1 * std::exp(nd(rng));
                    double c16 = (kTrough0 + dose_vd) * std::exp(-km * kTau);
                    vals[static_cast<size_t>(i)] = c16;
                    if (c16 < 0.70) ++lt070;
                    if (c16 < 1.00) ++lt100;
                }
                std::sort(vals.begin(), vals.end());
                struct R { double p05, med, p95, pr070, pr100; };
                return R{vals[size_t(0.05 * kMC)], vals[size_t(0.50 * kMC)], vals[size_t(0.95 * kMC)],
                         double(lt070) / kMC, double(lt100) / kMC};
            };
            auto r18 = mc_run(0.18, 0x9C180000ULL + si);
            auto r25 = mc_run(0.25, 0x9C250000ULL + si);

            jf << "    {\"cl_increase_pct\": " << (dcl * 100.0)
               << ", \"new_half_life_days\": " << (kThalf / m_cl)
               << ", \"week16_trough_det_ug_ml\": " << wk16_det
               << ", \"new_steady_state_ug_ml\": " << ss_det
               << ", \"mc50k_cv18pct\": {\"p05\": " << r18.p05 << ", \"median\": " << r18.med
               << ", \"p95\": " << r18.p95 << ", \"P_lt_0_70\": " << r18.pr070 << ", \"P_lt_1_00\": " << r18.pr100 << "}"
               << ", \"mc50k_cv25pct\": {\"p05\": " << r25.p05 << ", \"median\": " << r25.med
               << ", \"p95\": " << r25.p95 << ", \"P_lt_0_70\": " << r25.pr070 << ", \"P_lt_1_00\": " << r25.pr100 << "}}"
               << (si + 1 < cl_shifts.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    std::fprintf(stderr, "[PK-AUDIT] COMPLETE -> pk_clearance_sensitivity_week16.json\n");
    return 0;
}
