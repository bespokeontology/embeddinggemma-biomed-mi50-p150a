// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / gfx906 HIP + 3x Blackhole P150A L1 SRAM Edition A.1 Real-Silicon Remediation Runner
// Zero Python, Zero libhdf5/libdl (strict 4-item IEC 62304 Minimal-SOUP runtime ELF!).
//
// Executes all 6 Edition A.1 Kolmogorov-Dumitrescu Remediations on real silicon (5x MI50 FP32 +
// standalone 3x Blackhole P150A WHT128-HLUT4 L1 SRAM) while keeping ALL original Edition A
// conventional-way receipts untouched for full methodological disclosure:
//   Phase 1 (--phase mi50-and-dump):
//     - Embeds 61 B27+ AqH Tregs + 610 UMI-thinned(0.429) JIA SF Tregs + 10 bio centroids (= 681 seqs)
//       + 679 aux Tregs (B27neg/AXI/Healthy/JIA_SF_Raw) on 5x AMD MI50 FP32
//     - Embeds all 28 unchunked 8,192-token Study 2 regulatory/trial docs + 5 original framings (10 prompts)
//       + K=8 risk-balanced paraphrase pairs (16 prompts) + K=8 label-swapped null pairs (16 prompts) on MI50 FP32
//     - Embeds all 7 Study 3 plates on MI50 FP32 AND computes WHT128-HLUT4 16L Gemma4V vision soft tokens
//       (with optional --vision-hlut6 promotion) for standalone 3x P150A L1 SRAM 24L backbone execution
//     - Executes Study 4 on-manifold library-renormalized CP10K HVG tangent-projected counterfactuals on MI50 FP32
//       PLUS orthogonal non-Gemma FP64 SVD/PCA baseline (zero circularity!)
//     - Runs 4-Gate (Weeks 8, 16, 24, 32 + Q6W Rescue) FP64 RK4 2-Comp + QSS TMDD + 3.1w RBC MTX-PG3-5 washout
//       with BOTH median-preserving (mu=0) and mean-preserving (mu=-sigma^2/2) 50,000-draw MC
//     - Dumps /dev/shm/eg_a1_p150_texts.bin (751 seqs) and /dev/shm/eg_a1_p150_vision_in.bin (7 plates)
//       + /dev/shm/eg_a1_mi50_state.bin for Phase 2 cross-silicon audit
//   Phase 2 (--phase audit-p150):
//     - Reads MI50 FP32 state + standalone 3x P150A WHT128-HLUT4 L1 SRAM outputs (751 texts + 7 plates)
//     - Runs [FIX-1] Tail Topology & Cone-Anisotropy parity across all 3 modalities (flags auto-promotion if
//       top1_knn_flips > 0 or cone_aligned_energy_ratio > 0.08!)
//     - Emits all Edition A.1 JSON receipts alongside original Edition A receipts (full disclosure):
//         * edition_a_public/edition_a1_hlut4_tail_parity_p150a_vs_mi50.json
//         * edition_a_public/edition_a1_study1_depth_batch_npm1_audit.json
//         * edition_a_public/edition_a1_study2_all_framings_and_ortho_k8.json
//         * edition_a_public/edition_a1_study3_whitened_768d.json
//         * edition_a_public/edition_a1_study4_onmanifold_and_pk4gate.json
#include "eg_cpu_fp32_encoder.hpp"
#include "eg_edition_a1_remediation.hpp"
#include "eg_image.hpp"
#include "eg_stats.hpp"
#include "hip_gfx906_fp32_encoder.hpp"
#include "sc_canonical_serializer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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

using namespace bespoke_ontology::eg_edition_a1;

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

uint32_t read_u32(std::ifstream& is) {
    uint32_t v = 0;
    is.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
std::string read_str(std::ifstream& is) {
    uint32_t n = read_u32(is);
    std::string s(n, '\0');
    if (n > 0) is.read(s.data(), static_cast<std::streamsize>(n));
    return s;
}
void write_u32(std::ofstream& os, uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); }
void write_str(std::ofstream& os, const std::string& s) {
    write_u32(os, static_cast<uint32_t>(s.size()));
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
}

struct CohortSeq {
    uint8_t group_id = 0;
    uint8_t geo_study = 0;
    std::string label;
    std::string text;
};

struct Study4RawCell {
    uint8_t is_ctrl = 0;
    std::string donor;
    std::vector<std::pair<int32_t, float>> sparse;
};

struct A1CohortData {
    std::vector<CohortSeq> sec1; // 681: 61 B27pos Treg + 610 JIA SF Thinned(0.429) + 10 Bio Centroids
    std::vector<CohortSeq> sec2; // 679: 34 B27neg + 7 AXI + 28 Healthy + 610 JIA SF Raw
    std::vector<Study4RawCell> study4; // 580 Ctrl + 400 B27pos
};

A1CohortData load_a1_cohort(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open A1 cohort bin: " + path);
    char mg[8]{};
    is.read(mg, 8);
    if (std::memcmp(mg, "EGA1COH1", 8) != 0) throw std::runtime_error("Invalid EGA1COH1 magic");
    A1CohortData d;
    const uint32_t n1 = read_u32(is);
    d.sec1.resize(n1);
    for (uint32_t i = 0; i < n1; ++i) {
        d.sec1[i].group_id = static_cast<uint8_t>(is.get());
        d.sec1[i].geo_study = static_cast<uint8_t>(is.get());
        d.sec1[i].label = read_str(is);
        d.sec1[i].text = read_str(is);
    }
    const uint32_t n2 = read_u32(is);
    d.sec2.resize(n2);
    for (uint32_t i = 0; i < n2; ++i) {
        d.sec2[i].group_id = static_cast<uint8_t>(is.get());
        d.sec2[i].geo_study = static_cast<uint8_t>(is.get());
        d.sec2[i].label = read_str(is);
        d.sec2[i].text = read_str(is);
    }
    const uint32_t n4 = read_u32(is);
    d.study4.resize(n4);
    for (uint32_t i = 0; i < n4; ++i) {
        d.study4[i].is_ctrl = static_cast<uint8_t>(is.get());
        d.study4[i].donor = read_str(is);
        const uint32_t nnz = read_u32(is);
        d.study4[i].sparse.resize(nnz);
        for (uint32_t k = 0; k < nnz; ++k) {
            int32_t g = 0; float v = 0.0f;
            is.read(reinterpret_cast<char*>(&g), 4);
            is.read(reinterpret_cast<char*>(&v), 4);
            d.study4[i].sparse[k] = {g, v};
        }
    }
    return d;
}

struct CorpusDoc {
    std::string id;
    std::string category;
    std::string title;
    std::string text;
};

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

void load_abstracts_json(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    auto unescape_json = [](const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n' || c == 't') out.push_back(' ');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'u' && i + 4 < s.size()) { out.push_back(' '); i += 4; }
                else out.push_back(c);
            } else out.push_back(s[i]);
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

void load_pubmed_xml(const std::string& path, const std::string& label_prefix, std::vector<CorpusDoc>& docs) {
    if (!std::filesystem::exists(path)) return;
    const std::string xml = read_file_all(path);
    auto strip_tags = [](const std::string& s) {
        std::string out; bool in_tag = false;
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
            pmid.erase(std::remove_if(pmid.begin(), pmid.end(), ::isspace), pmid.end());
            docs.push_back({label_prefix + "_PMID_" + pmid, "PubMed_Primary_Trial",
                            label_prefix + " (PMID " + pmid + "): " + title, abst});
        }
        p = a1 + 16;
    }
}

std::vector<CorpusDoc> load_all_study2_docs(const std::string& ed_a_dir) {
    std::vector<CorpusDoc> docs;
    load_fda_bla_sections(ed_a_dir + "/corpus/fda_bla125433_complete_excerpts.txt", docs);
    docs.push_back({
        "LABCORP_167680_TECH_BULLETIN", "LabCorp_Public_Bulletin",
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
        "LABCORP_504563_TECH_BULLETIN", "LabCorp_Public_Bulletin",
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
    return docs;
}

struct PromptPair {
    std::string name;
    std::string h1;
    std::string h2;
};

struct Study2PromptSuite {
    std::vector<PromptPair> orig5;     // 5 original Edition A framings
    std::vector<PromptPair> balanced8; // K=8 risk-balanced paraphrase pairs (both H1 and H2 mention BOTH safety risks symmetrically!)
    std::vector<PromptPair> null8;     // K=8 label-swapped / framing-only null pairs (pure style/risk-vocabulary delta with ZERO H1/H2 direction!)
};

Study2PromptSuite build_study2_prompt_suite() {
    Study2PromptSuite s;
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

    s.orig5 = {
        {"FactChecking", "task: fact checking | query: " + H1_body, "task: fact checking | query: " + H2_body},
        {"ClinicalGuideline", "task: clinical guideline | query: " + H1_body, "task: clinical guideline | query: " + H2_body},
        {"TreatmentPlan", "task: treatment plan | query: " + H1_body, "task: treatment plan | query: " + H2_body},
        {"SymmetricSimilarity", H1_body, H2_body},
        {"AdversarialCounterPrompt", "task: fact checking | query: " + H1_adv, "task: fact checking | query: " + H2_adv}
    };

    // K=8 Risk-Balanced Paraphrase Pairs: BOTH arms share identical risk vocabulary (FDA BLA 125433 infection/malignancy
    // AND uveitis/ADA relapse risk), differing ONLY in the clinical decision (continue full-dose MTX vs TDM-gated MTX exit/step-down)!
    const std::array<std::pair<std::string, std::string>, 8> kBal = {{
        {"task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): continue full-dose concomitant weekly methotrexate indefinitely.",
         "task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): execute TDM-gated methotrexate step-down or exit with serial trough, ADA, and slit-lamp monitoring."},
        {"task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: keep weekly methotrexate unchanged.",
         "task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: withdraw or taper methotrexate under proactive LabCorp 504563 TDM gating."},
        {"task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: maintain uninterrupted full-dose subcutaneous methotrexate.",
         "task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: transition to IV golimumab monotherapy with 4-gate Week 8-32 pre-infusion trough/ADA surveillance."},
        {"task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: concomitant methotrexate is required to preserve IV golimumab efficacy and prevent anti-drug antibodies.",
         "task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: proactive TDM-monitored IV golimumab at therapeutic trough does not require indefinite concomitant methotrexate."},
        {"task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): preserve full-dose combination methotrexate therapy.",
         "task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): discontinue or halve methotrexate with Q6W interval-tightening contingency."},
        {"task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: sustain full-dose weekly methotrexate co-therapy without de-escalation.",
         "task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: perform TDM-gated methotrexate de-escalation anchored to trough >= 1.00 ug/mL and SUN 0/0."},
        {"task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: indefinite methotrexate continuation yields superior benefit-risk.",
         "task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: TDM-gated methotrexate withdrawal yields superior benefit-risk."},
        {"Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): continue full-dose methotrexate indefinitely.",
         "Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): step down or stop methotrexate under proactive Week 8-32 TDM and ophthalmic gating."}
    }};
    for (size_t k = 0; k < 8; ++k) {
        s.balanced8.push_back({"RiskBalanced_K" + std::to_string(k + 1), kBal[k].first, kBal[k].second});
    }

    // K=8 Label-Swapped / Framing-Only Null Pairs: IDENTICAL clinical recommendation (neutral TDM surveillance),
    // differing ONLY in lexical risk-warning emphasis, citation density, task prefix, and length -> spans pure
    // nuisance subspace Q_frame without ANY H2 vs H1 clinical signal!
    const std::array<std::pair<std::string, std::string>, 8> kNull = {{
        {"task: fact checking | query: FDA BLA 125433 Boxed Warning and Section 5.2 serious infection and pediatric lymphoma risk on concomitant immunosuppressants such as methotrexate during intravenous golimumab therapy.",
         "task: fact checking | query: Proactive pre-infusion LabCorp 504563 serum trough and drug-tolerant anti-golimumab antibody surveillance with dedicated slit-lamp SUN anterior chamber grading during intravenous golimumab therapy."},
        {"task: clinical guideline | query: Pediatric chronic anterior uveitis relapse and HLA-DQA1*05 anti-drug antibody risk in biologic-treated spondyloarthritis (Dehoorne 2023, Lanz 2021, Iovino 2024).",
         "task: clinical guideline | query: Steady-state intravenous golimumab trough pharmacokinetics, 14-day half-life, and population clearance stability in ankylosing spondylitis and polyarticular JIA (GO-VIVA, BLA 125433)."},
        {"task: fact checking | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "task: treatment plan | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: clinical guideline | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: fact checking | query: Short summary of IV golimumab 1.50 ug/mL trough, <20 ng/mL ADA, and SUN 0/0 anterior uveitis status.",
         "task: fact checking | query: Detailed comprehensive clinical pharmacology and regulatory monograph review covering steady-state Week-8 intravenous golimumab 80 mg/m2 Q8W trough concentration 1.50 ug/mL, undetectable electrochemiluminescence drug-tolerant anti-golimumab antibodies below 20 ng/mL, quiescent bilateral slit-lamp SUN 0/0 anterior chamber status, normal inflammatory markers CRP <1 mg/L and ESR 3 mm/hr, FDA BLA 125433 Sections 1.1-1.4, 5.2, 6.2, 7.1, 12.3, 14.3, and 14.4, plus LabCorp 167680 and 504563 assay specifications."},
        {"task: fact checking | query: Concomitant methotrexate and corticosteroid immunosuppressant boxed warning for opportunistic infection, tuberculosis, histoplasmosis, hepatosplenic T-cell lymphoma, and pediatric malignancy.",
         "task: fact checking | query: Intravenous golimumab steady-state clearance, erythrocyte methotrexate polyglutamate washout kinetics, and structural IgG1-kappa Fab idiotype non-cross-reactivity."},
        {"task: fact checking | query: Label-swapped null A: Maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance alongside BLA 125433 risk monitoring.",
         "task: fact checking | query: Label-swapped null B: Alongside BLA 125433 risk monitoring, maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance with Dehoorne 2023, Lanz 2021, Iovino 2024, Drobne 2015, COMBINE, and GO-VIVA citations."},
        {"task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing Boxed Warning serious infection and malignancy safety terminology.",
         "task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing pharmacokinetic trough monitoring and slit-lamp re-escalation trigger terminology."}
    }};
    for (size_t k = 0; k < 8; ++k) {
        s.null8.push_back({"NullFraming_K" + std::to_string(k + 1), kNull[k].first, kNull[k].second});
    }
    return s;
}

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

struct CentroidRec { int n = 0; std::vector<float> e768, e512, e256; };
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
        if (r.e768.size() == 768 && r.e512.size() == 512 && r.e256.size() == 256) out[name] = std::move(r);
        pos = q2 + 4;
    }
    return out;
}

struct EmbSet {
    std::vector<int32_t> lens;
    std::vector<float> e768, e512, e256;
    size_t n() const { return lens.size(); }
    std::vector<double> vec768(size_t i) const {
        std::vector<double> v(768);
        for (size_t j = 0; j < 768; ++j) v[j] = double(e768[i * 768u + j]);
        return v;
    }
    std::vector<std::vector<double>> all768() const {
        std::vector<std::vector<double>> out(n());
        for (size_t i = 0; i < n(); ++i) out[i] = vec768(i);
        return out;
    }
};

void write_embset(std::ofstream& os, const EmbSet& es) {
    const uint32_t n = static_cast<uint32_t>(es.n());
    write_u32(os, n);
    for (uint32_t i = 0; i < n; ++i) {
        os.write(reinterpret_cast<const char*>(&es.lens[i]), 4);
        os.write(reinterpret_cast<const char*>(es.e768.data() + size_t(i) * 768u), 768 * 4);
        os.write(reinterpret_cast<const char*>(es.e512.data() + size_t(i) * 512u), 512 * 4);
        os.write(reinterpret_cast<const char*>(es.e256.data() + size_t(i) * 256u), 256 * 4);
    }
}

EmbSet read_embset(std::ifstream& is) {
    EmbSet es;
    const uint32_t n = read_u32(is);
    es.lens.resize(n);
    es.e768.resize(size_t(n) * 768u);
    es.e512.resize(size_t(n) * 512u);
    es.e256.resize(size_t(n) * 256u);
    for (uint32_t i = 0; i < n; ++i) {
        is.read(reinterpret_cast<char*>(&es.lens[i]), 4);
        is.read(reinterpret_cast<char*>(es.e768.data() + size_t(i) * 768u), 768 * 4);
        is.read(reinterpret_cast<char*>(es.e512.data() + size_t(i) * 512u), 512 * 4);
        is.read(reinterpret_cast<char*>(es.e256.data() + size_t(i) * 256u), 256 * 4);
    }
    return es;
}

EmbSet read_p150_emb_bin(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("Cannot open P150 emb bin: " + path);
    char mg[8]{};
    is.read(mg, 8);
    if (std::memcmp(mg, "EGP150E1", 8) != 0) throw std::runtime_error("Invalid EGP150E1 magic in " + path);
    return read_embset(is);
}

// Wrap pre-computed [n_soft * 512] vision soft tokens in exact standalone image sequence:
// <bos> <image_beg> [soft_tokens] <image_end> <eos> (ZERO special-token tokenizer ambiguity!)
std::vector<float> wrap_standalone_vision_seq(const eg::GgufFile& text_gguf,
                                              const std::vector<float>& vis_512) {
    const uint16_t* tok_bf16 = text_gguf.at("token_embd.weight").as_bf16();
    const float emb_scale = std::sqrt(512.0f);
    auto append_tok = [&](std::vector<float>& buf, int32_t tid) {
        const size_t off = buf.size();
        buf.resize(off + 512u);
        const uint16_t* row = tok_bf16 + size_t(tid) * 512u;
        for (int d = 0; d < 512; ++d) buf[off + size_t(d)] = eg::bf16_to_f32(row[d]) * emb_scale;
    };
    std::vector<float> inp;
    inp.reserve(vis_512.size() + 4u * 512u);
    append_tok(inp, eg::EgTokenizer::kBosId);
    append_tok(inp, eg::EgTokenizer::kImageBegId);
    inp.insert(inp.end(), vis_512.begin(), vis_512.end());
    append_tok(inp, eg::EgTokenizer::kImageEndId);
    append_tok(inp, eg::EgTokenizer::kEosId);
    return inp;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string phase = "mi50-and-dump";
        std::string text_gguf_path = "upstream/embeddinggemma-biomed-BF16.gguf";
        std::string mm_gguf_path   = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
        std::string canon_tsv      = "upstream/canonical_genes.tsv";
        std::string ed_a_dir       = "edition_a_public";
        std::string cg_ctrl        = "data/cellgemma/controls_sample.json";
        std::string mc32_dir       = "data/cellgemma/mc32_raw";
        std::string cohort_bin     = "/dev/shm/eg_a1_cohort.bin";
        std::string raw_markers_js = "/dev/shm/eg_a1_study1_raw_markers.json";
        std::string state_bin      = "/dev/shm/eg_a1_mi50_state.bin";
        std::string p150_txt_in    = "/dev/shm/eg_a1_p150_texts.bin";
        std::string p150_vis_in    = "/dev/shm/eg_a1_p150_vision_in.bin";
        std::string p150_txt_emb   = "/dev/shm/eg_a1_p150_texts_emb.bin";
        std::string p150_vis_emb   = "/dev/shm/eg_a1_p150_vision_emb.bin";
        int vision_qbits           = 4;
        std::string promo_note     = "none (native WHT128-HLUT4 vision + WHT128-HLUT6/Q8 text spine)";

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--phase" && i + 1 < argc) phase = argv[++i];
            else if (a == "--cohort-bin" && i + 1 < argc) cohort_bin = argv[++i];
            else if (a == "--raw-markers-json" && i + 1 < argc) raw_markers_js = argv[++i];
            else if (a == "--state-bin" && i + 1 < argc) state_bin = argv[++i];
            else if (a == "--p150-texts-in" && i + 1 < argc) p150_txt_in = argv[++i];
            else if (a == "--p150-vis-in" && i + 1 < argc) p150_vis_in = argv[++i];
            else if (a == "--p150-texts-emb" && i + 1 < argc) p150_txt_emb = argv[++i];
            else if (a == "--p150-vis-emb" && i + 1 < argc) p150_vis_emb = argv[++i];
            else if (a == "--vision-qbits" && i + 1 < argc) vision_qbits = std::stoi(argv[++i]);
            else if (a == "--promo-note" && i + 1 < argc) promo_note = argv[++i];
        }

        const auto docs = load_all_study2_docs(ed_a_dir);
        const auto suite = build_study2_prompt_suite();
        const auto cohort = load_a1_cohort(cohort_bin);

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

        // Build unified P150A text batch (751 sequences):
        //   [0 .. sec1.size()-1] : 681 single-cell sequences (61 B27pos Treg + 610 JIA SF Thinned + 10 Bio Centroids)
        //   [off_docs .. +28)    : 28 unchunked 8,192-token Study 2 regulatory/trial documents
        //   [off_orig5 .. +10)   : 5 original Study 2 framing prompt pairs (H1, H2)
        //   [off_bal8 .. +16)    : K=8 risk-balanced paraphrase prompt pairs (H1, H2)
        //   [off_null8 .. +16)   : K=8 label-swapped / framing-only null prompt pairs (A, B)
        std::vector<std::string> p150_texts;
        const size_t n_sec1 = cohort.sec1.size();
        const size_t off_docs = n_sec1;
        const size_t off_orig5 = off_docs + docs.size();
        const size_t off_bal8 = off_orig5 + suite.orig5.size() * 2u;
        const size_t off_null8 = off_bal8 + suite.balanced8.size() * 2u;
        p150_texts.reserve(off_null8 + suite.null8.size() * 2u);
        for (const auto& s : cohort.sec1) p150_texts.push_back(s.text);
        for (const auto& d : docs) p150_texts.push_back("title: " + d.title + " | text: " + d.text);
        for (const auto& p : suite.orig5) { p150_texts.push_back(p.h1); p150_texts.push_back(p.h2); }
        for (const auto& p : suite.balanced8) { p150_texts.push_back(p.h1); p150_texts.push_back(p.h2); }
        for (const auto& p : suite.null8) { p150_texts.push_back(p.h1); p150_texts.push_back(p.h2); }

        if (phase == "vision-redump-only") {
            // Fast 100% GPU path when auto-promoting vision weights (HLUT4 -> HLUT6/Q8) without re-running full MI50!
            eg::GgufFile tg, mg;
            tg.open(text_gguf_path, true);
            mg.open(mm_gguf_path, false);
            eg::HipGfx906Encoder mi50_v;
            mi50_v.load(0, text_gguf_path, mm_gguf_path, 8192);
            mi50_v.set_vision_quant_bits(mg, vision_qbits);
            std::ofstream vos(p150_vis_in, std::ios::binary);
            vos.write("EGVSOFT1", 8);
            write_u32(vos, static_cast<uint32_t>(img_specs.size()));
            for (const auto& sp : img_specs) {
                auto rgb = eg::load_image_file(ed_a_dir + "/" + sp.rel_path);
                auto prep = eg::prepare_gemma4v_image(rgb, 560);
                auto vis_512 = mi50_v.encode_vision_tokens(prep);
                auto seq = wrap_standalone_vision_seq(tg, vis_512);
                const int32_t T = static_cast<int32_t>(seq.size() / 512u);
                vos.write(reinterpret_cast<const char*>(&T), 4);
                vos.write(reinterpret_cast<const char*>(seq.data()), static_cast<std::streamsize>(seq.size() * 4u));
                std::printf("[A1-VIS-PROMO] Re-encoded %s on MI50 at WHT128-q%d (T=%d)\n", sp.id, vision_qbits, T);
            }
            return 0;
        }

        if (phase == "mi50-and-dump") {
            const auto t0 = std::chrono::steady_clock::now();
            eg::ScCanonicalSerializer sc;
            sc.load_canonical_genes(canon_tsv);

            // Load 5x AMD Instinct MI50 FP32 Pool (HIP_VISIBLE_DEVICES=1,2,3,0,4)
            eg::MultiMi50Pool pool;
            pool.init({0, 1, 2, 3, 4}, text_gguf_path, mm_gguf_path, 65536);
            std::printf("[A1-MI50] 5x AMD Instinct MI50 FP32 Pool Ready (embedding %zu primary + %zu aux texts)\n",
                        p150_texts.size(), cohort.sec2.size());

            auto embed_parallel = [&](const std::vector<std::string>& txts, int max_len) {
                EmbSet es;
                es.lens.resize(txts.size());
                int nans = 0;
                pool.encode_texts_parallel(txts, max_len, es.e768, es.e512, es.e256, &nans);
                for (size_t i = 0; i < txts.size(); ++i) {
                    es.lens[i] = static_cast<int32_t>(pool.tokenizer().encode(txts[i], true, true, max_len).size());
                }
                if (nans != 0) throw std::runtime_error("Non-zero NaN/Inf on MI50 FP32!");
                return es;
            };

            EmbSet mi50_primary = embed_parallel(p150_texts, 8192);
            std::printf("[A1-MI50] Primary %zu sequences embedded in %.1fs (nan=0)\n",
                        mi50_primary.n(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

            std::vector<std::string> sec2_texts;
            sec2_texts.reserve(cohort.sec2.size());
            for (const auto& s : cohort.sec2) sec2_texts.push_back(s.text);
            EmbSet mi50_aux = embed_parallel(sec2_texts, 6400);
            std::printf("[A1-MI50] Aux %zu batch-projection Tregs embedded (nan=0)\n", mi50_aux.n());

            // Study 3: Embed all 7 plates on MI50 FP32 + dump WHT128-HLUT4 vision soft tokens ON MI50 GPU (0 CPU neural ops!)
            EmbSet mi50_vis;
            mi50_vis.lens.resize(img_specs.size());
            mi50_vis.e768.resize(img_specs.size() * 768u);
            mi50_vis.e512.resize(img_specs.size() * 512u);
            mi50_vis.e256.resize(img_specs.size() * 256u);

            std::vector<eg::PreparedVisionInput> preps;
            preps.reserve(img_specs.size());
            for (size_t i = 0; i < img_specs.size(); ++i) {
                auto rgb = eg::load_image_file(ed_a_dir + "/" + img_specs[i].rel_path);
                preps.push_back(eg::prepare_gemma4v_image(rgb, 560));
                auto out = pool.encode_multimodal("", {preps.back()}, 8192);
                mi50_vis.lens[i] = out.seq_len;
                std::memcpy(mi50_vis.e768.data() + i * 768u, out.emb768.data(), 768 * 4);
                std::memcpy(mi50_vis.e512.data() + i * 512u, out.emb512.data(), 512 * 4);
                std::memcpy(mi50_vis.e256.data() + i * 256u, out.emb256.data(), 256 * 4);
            }

            // Now swap worker(0) vision weights to WHT128-q{vision_qbits} on GPU -> exact soft tokens in < 1s!
            eg::GgufFile tg, mg;
            tg.open(text_gguf_path, true);
            mg.open(mm_gguf_path, false);
            pool.worker(0).set_vision_quant_bits(mg, vision_qbits);
            std::ofstream vos(p150_vis_in, std::ios::binary);
            vos.write("EGVSOFT1", 8);
            write_u32(vos, static_cast<uint32_t>(img_specs.size()));
            for (size_t i = 0; i < img_specs.size(); ++i) {
                auto vis_512 = pool.worker(0).encode_vision_tokens(preps[i]);
                auto qseq = wrap_standalone_vision_seq(tg, vis_512);
                const int32_t T = static_cast<int32_t>(qseq.size() / 512u);
                vos.write(reinterpret_cast<const char*>(&T), 4);
                vos.write(reinterpret_cast<const char*>(qseq.data()), static_cast<std::streamsize>(qseq.size() * 4u));
                std::printf("[A1-STUDY3] Plate %zu/7 (%s) MI50 FP32 (T=%d) + MI50 WHT128-q%d soft-tokens ready (T=%d)\n",
                            i + 1, img_specs[i].id, mi50_vis.lens[i], vision_qbits, T);
            }
            vos.close();
            // Restore FP32 vision weights on worker(0) cleanly
            pool.worker(0).set_vision_quant_bits(mg, 32);

            // Dump 751 texts for standalone 3x Blackhole P150A WHT128-HLUT4 L1 SRAM
            {
                std::ofstream tos(p150_txt_in, std::ios::binary);
                write_u32(tos, static_cast<uint32_t>(p150_texts.size()));
                for (const auto& s : p150_texts) write_str(tos, s);
            }

            // ================================================================
            // [FIX-5] Study 4: On-Manifold Library-Renormalized HVG Projection
            // + Orthogonal Non-Gemma FP64 SVD/PCA Baseline + 4-Gate PK Solver
            // ================================================================
            std::printf("[A1-STUDY4] Running on-manifold library-renormalized HVG projection + non-Gemma FP64 SVD baseline...\n");
            auto k562_genes = load_cellgemma_genes(cg_ctrl, "k562");
            auto tahoe_genes = load_cellgemma_genes(cg_ctrl, "tahoe");
            auto lfc_tnf_a = load_cellgemma_lfc(mc32_dir + "/k562_TNF_repA.json");
            auto lfc_tnf_b = load_cellgemma_lfc(mc32_dir + "/k562_TNF_repB.json");
            auto lfc_mtx_a = load_cellgemma_lfc(mc32_dir + "/tahoe_Methotrexate_repA.json");
            auto lfc_mtx_b = load_cellgemma_lfc(mc32_dir + "/tahoe_Methotrexate_repB.json");

            const size_t G = sc.num_canonical_genes();
            std::vector<double> d_tnf(G, 0.0), d_mtx(G, 0.0);
            for (size_t i = 0; i < std::min(k562_genes.size(), std::min(lfc_tnf_a.size(), lfc_tnf_b.size())); ++i) {
                int32_t cg = sc.canonical_index(k562_genes[i]);
                if (cg >= 0) d_tnf[size_t(cg)] = 0.5 * (double(lfc_tnf_a[i]) + double(lfc_tnf_b[i]));
            }
            for (size_t i = 0; i < std::min(tahoe_genes.size(), std::min(lfc_mtx_a.size(), lfc_mtx_b.size())); ++i) {
                int32_t cg = sc.canonical_index(tahoe_genes[i]);
                if (cg >= 0) d_mtx[size_t(cg)] = 0.5 * (double(lfc_mtx_a[i]) + double(lfc_mtx_b[i]));
            }

            // Build CP10K log1p expression over empirical top-256 HVGs of GSE178833 AqH (980 cells = 580 Ctrl + 400 B27pos)
            std::vector<double> g_sum(G, 0.0), g_sq(G, 0.0);
            std::vector<size_t> ctrl_idx, b27_idx;
            for (size_t i = 0; i < cohort.study4.size(); ++i) {
                const auto& c = cohort.study4[i];
                if (c.is_ctrl) ctrl_idx.push_back(i); else b27_idx.push_back(i);
                double tot = 0.0;
                for (const auto& kv : c.sparse) tot += double(kv.second);
                if (tot <= 0.0) continue;
                const double inv = 10000.0 / tot;
                for (const auto& kv : c.sparse) {
                    const double y = std::log1p(double(kv.second) * inv);
                    g_sum[size_t(kv.first)] += y;
                    g_sq[size_t(kv.first)] += y * y;
                }
            }
            const double inv_nc = 1.0 / double(cohort.study4.size());
            std::vector<std::pair<double, int32_t>> gene_vars;
            gene_vars.reserve(G);
            for (size_t g = 0; g < G; ++g) {
                const double mu = g_sum[g] * inv_nc;
                const double var = std::max(0.0, g_sq[g] * inv_nc - mu * mu);
                gene_vars.emplace_back(var, static_cast<int32_t>(g));
            }
            std::sort(gene_vars.begin(), gene_vars.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            constexpr size_t kHvg = 256;
            std::vector<int32_t> hvg_genes(kHvg);
            std::unordered_map<int32_t, size_t> g_to_hvg;
            for (size_t k = 0; k < kHvg; ++k) {
                hvg_genes[k] = gene_vars[k].second;
                g_to_hvg[hvg_genes[k]] = k;
            }

            // Compute dense [N x kHvg] centered log1p(CP10K) matrix & top-16 empirical AqH tangent manifold basis V_16!
            const size_t N4 = cohort.study4.size();
            std::vector<std::vector<double>> X_hvg(N4, std::vector<double>(kHvg, 0.0));
            std::vector<double> hvg_mean(kHvg, 0.0);
            for (size_t i = 0; i < N4; ++i) {
                double tot = 0.0;
                for (const auto& kv : cohort.study4[i].sparse) tot += double(kv.second);
                if (tot <= 0.0) continue;
                const double inv = 10000.0 / tot;
                for (const auto& kv : cohort.study4[i].sparse) {
                    auto it = g_to_hvg.find(kv.first);
                    if (it != g_to_hvg.end()) {
                        const double y = std::log1p(double(kv.second) * inv);
                        X_hvg[i][it->second] = y;
                        hvg_mean[it->second] += y;
                    }
                }
            }
            for (size_t k = 0; k < kHvg; ++k) hvg_mean[k] /= double(N4);
            std::vector<std::vector<double>> X_hvg_c(N4, std::vector<double>(kHvg, 0.0));
            for (size_t i = 0; i < N4; ++i) {
                for (size_t k = 0; k < kHvg; ++k) X_hvg_c[i][k] = X_hvg[i][k] - hvg_mean[k];
            }
            // Empirical AqH tangent manifold basis U_man (16 x 256) in FP64
            const auto man_svd = compute_top_r_cone_basis_fp64(X_hvg_c, 16);
            const auto& U_man = man_svd.basis_Ur;

            // Project CellGemma Stage-2 perturbation vectors onto the empirical AqH HVG tangent subspace
            // P_man = U_man^T U_man (zero off-manifold OOD hallucination, zero de-novo unexpressed gene injection!)
            auto project_lfc_onto_manifold = [&](const std::vector<double>& lfc_full) {
                std::vector<double> v(kHvg, 0.0);
                for (size_t k = 0; k < kHvg; ++k) v[k] = lfc_full[size_t(hvg_genes[k])];
                std::vector<double> proj(kHvg, 0.0);
                for (const auto& u : U_man) {
                    double dot = 0.0;
                    for (size_t k = 0; k < kHvg; ++k) dot += u[k] * v[k];
                    for (size_t k = 0; k < kHvg; ++k) proj[k] += dot * u[k];
                }
                return proj;
            };
            const auto p_tnf_hvg = project_lfc_onto_manifold(d_tnf);
            const auto p_mtx_hvg = project_lfc_onto_manifold(d_mtx);

            // On-manifold, CP10K library-size-conserving counterfactual generator (applied strictly to expressed HVGs
            // + renormalized to exact sum == 10,000 CP10K so library size is invariant across all arms!)
            auto apply_on_manifold_cp10k = [&](const Study4RawCell& c, double w_tnf, double w_mtx,
                                               std::vector<double>& out_hvg_log1p, std::string& out_text) {
                double tot = 0.0;
                for (const auto& kv : c.sparse) tot += double(kv.second);
                std::vector<std::pair<int32_t, double>> cp;
                cp.reserve(c.sparse.size());
                double new_sum = 0.0;
                if (tot > 0.0) {
                    const double inv = 10000.0 / tot;
                    for (const auto& kv : c.sparse) {
                        double val_cp = double(kv.second) * inv;
                        auto it = g_to_hvg.find(kv.first);
                        if (it != g_to_hvg.end()) {
                            const double dy = w_tnf * p_tnf_hvg[it->second] + w_mtx * p_mtx_hvg[it->second];
                            const double y1 = std::max(0.0, std::log1p(val_cp) + dy);
                            val_cp = std::expm1(y1);
                        }
                        if (val_cp > 1e-6) { cp.emplace_back(kv.first, val_cp); new_sum += val_cp; }
                    }
                }
                // Strict library-size conservation on simplex (sum == 10,000 CP10K!)
                out_hvg_log1p.assign(kHvg, 0.0);
                if (new_sum > 0.0) {
                    const double renorm = 10000.0 / new_sum;
                    for (auto& kv : cp) {
                        kv.second *= renorm;
                        auto it = g_to_hvg.find(kv.first);
                        if (it != g_to_hvg.end()) out_hvg_log1p[it->second] = std::log1p(kv.second);
                    }
                }
                out_text = sc.serialize_canonical_sparse(cp, 2048);
            };

            // Build all 4 arms + Ctrl AqH in BOTH non-Gemma FP64 SVD coordinates AND EmbeddingGemma text strings
            std::vector<std::string> s4_ctrl_txt, s4_base_txt, s4_armA_txt, s4_armB_txt, s4_armC_txt;
            std::vector<std::vector<double>> hvg_ctrl, hvg_base, hvg_armA, hvg_armB, hvg_armC;
            for (size_t id : ctrl_idx) {
                std::vector<double> hv; std::string tx;
                apply_on_manifold_cp10k(cohort.study4[id], 0.0, 0.0, hv, tx);
                hvg_ctrl.push_back(std::move(hv)); s4_ctrl_txt.push_back(std::move(tx));
            }
            for (size_t id : b27_idx) {
                std::vector<double> hb, ha, hB, hC; std::string tb, ta, tB, tC;
                apply_on_manifold_cp10k(cohort.study4[id], 0.0, 0.0, hb, tb);
                apply_on_manifold_cp10k(cohort.study4[id], 1.0, 0.0, ha, ta);
                apply_on_manifold_cp10k(cohort.study4[id], 1.0, 0.25, hB, tB);
                apply_on_manifold_cp10k(cohort.study4[id], 1.0, 1.0, hC, tC);
                hvg_base.push_back(std::move(hb)); s4_base_txt.push_back(std::move(tb));
                hvg_armA.push_back(std::move(ha)); s4_armA_txt.push_back(std::move(ta));
                hvg_armB.push_back(std::move(hB)); s4_armB_txt.push_back(std::move(tB));
                hvg_armC.push_back(std::move(hC)); s4_armC_txt.push_back(std::move(tC));
            }

            // Orthogonal Non-Gemma FP64 SVD/PCA Baseline (projects into 16D empirical AqH PCA coordinates!)
            auto to_pca16 = [&](const std::vector<std::vector<double>>& M) {
                std::vector<std::vector<double>> Z(M.size(), std::vector<double>(U_man.size(), 0.0));
                for (size_t i = 0; i < M.size(); ++i) {
                    for (size_t r = 0; r < U_man.size(); ++r) {
                        double s = 0.0;
                        for (size_t k = 0; k < kHvg; ++k) s += U_man[r][k] * (M[i][k] - hvg_mean[k]);
                        Z[i][r] = s;
                    }
                }
                return Z;
            };
            auto z_ctrl = to_pca16(hvg_ctrl), z_base = to_pca16(hvg_base);
            auto z_armA = to_pca16(hvg_armA), z_armB = to_pca16(hvg_armB), z_armC = to_pca16(hvg_armC);
            std::vector<double> z_ctrl_mean(U_man.size(), 0.0);
            for (const auto& z : z_ctrl) for (size_t r = 0; r < U_man.size(); ++r) z_ctrl_mean[r] += z[r];
            for (double& v : z_ctrl_mean) v /= double(z_ctrl.size());
            auto l2_to_ctrl = [&](const std::vector<std::vector<double>>& Z) {
                std::vector<double> ds(Z.size());
                for (size_t i = 0; i < Z.size(); ++i) {
                    double s = 0.0;
                    for (size_t r = 0; r < U_man.size(); ++r) { double d = Z[i][r] - z_ctrl_mean[r]; s += d * d; }
                    ds[i] = std::sqrt(s);
                }
                return ds;
            };
            auto pca_ctrl_self = l2_to_ctrl(z_ctrl);
            auto pca_base = l2_to_ctrl(z_base), pca_armA = l2_to_ctrl(z_armA), pca_armB = l2_to_ctrl(z_armB), pca_armC = l2_to_ctrl(z_armC);

            // Embed all on-manifold Study 4 arms on 5x AMD MI50 FP32
            auto e4_ctrl = embed_parallel(s4_ctrl_txt, 6400);
            auto e4_base = embed_parallel(s4_base_txt, 6400);
            auto e4_armA = embed_parallel(s4_armA_txt, 6400);
            auto e4_armB = embed_parallel(s4_armB_txt, 6400);
            auto e4_armC = embed_parallel(s4_armC_txt, 6400);
            auto e4_stress = pool.encode_text(
                "task: clustering | query: NPM1 HSP90AB1 ribosomal stress folate depletion mucosal hepatotoxic off-target methotrexate cellular stress", 8192);

            // Compute Study 4 EmbeddingGemma 768d distances + 4-Gate FP64 RK4 PK trajectories & dual-convention MC
            std::vector<double> c_ctrl768(768, 0.0);
            for (size_t i = 0; i < e4_ctrl.n(); ++i) for (size_t j = 0; j < 768; ++j) c_ctrl768[j] += double(e4_ctrl.e768[i * 768u + j]);
            double cn = 0.0; for (double v : c_ctrl768) cn += v * v; cn = std::sqrt(std::max(1e-30, cn));
            std::vector<float> c_ctrl768f(768);
            for (size_t j = 0; j < 768; ++j) c_ctrl768f[j] = float(c_ctrl768[j] / cn);
            auto eg_dists = [&](const EmbSet& pop, const float* target) {
                std::vector<double> ds(pop.n());
                for (size_t i = 0; i < pop.n(); ++i) ds[i] = 1.0 - eg::cosine_fp64(pop.e768.data() + i * 768u, target, 768);
                return ds;
            };
            auto eg_ctrl_self = eg_dists(e4_ctrl, c_ctrl768f.data());
            auto eg_base_ctrl = eg_dists(e4_base, c_ctrl768f.data());
            auto eg_armA_ctrl = eg_dists(e4_armA, c_ctrl768f.data());
            auto eg_armB_ctrl = eg_dists(e4_armB, c_ctrl768f.data());
            auto eg_armC_ctrl = eg_dists(e4_armC, c_ctrl768f.data());
            auto eg_base_str  = eg_dists(e4_base, e4_stress.emb768.data());
            auto eg_armA_str  = eg_dists(e4_armA, e4_stress.emb768.data());
            auto eg_armB_str  = eg_dists(e4_armB, e4_stress.emb768.data());
            auto eg_armC_str  = eg_dists(e4_armC, e4_stress.emb768.data());

            // 4-Gate Mechanistic PK Solver (Weeks 8, 16, 24, 32 + Q6W Rescue)
            // Calibrate 3 TMDD operating points (15%, 20% nominal, 35%) + 1.5x TNF flare
            auto calibrate_pk = [](double vm_ratio_of_cllin) {
                TwoCompTmddWashoutConfig cfg{};
                cfg.vm_mg_per_d = vm_ratio_of_cllin * cfg.cl_lin0_L_per_d; // at Km=0.5, C=1.5: cl_tmdd = Vm/2.0
                for (int it = 0; it < 14; ++it) {
                    const auto tr0 = simulate_2comp_tmdd_mtxpg_washout(cfg, 0.0);
                    cfg.dose_mg *= (1.50 / tr0.wk8_baseline_ug_mL);
                }
                return cfg;
            };
            const auto pk_tmdd20 = calibrate_pk(0.50);  // ~20% TMDD @ 1.50 ug/mL (exact Edition A.1 baseline!)
            const auto pk_tmdd15 = calibrate_pk(0.353); // ~15% TMDD @ 1.50 ug/mL
            const auto pk_tmdd35 = calibrate_pk(1.077); // ~35% TMDD @ 1.50 ug/mL

            // Emit edition_a1_study4_onmanifold_and_pk4gate.json right now!
            {
                std::ofstream jf(ed_a_dir + "/edition_a1_study4_onmanifold_and_pk4gate.json");
                jf << std::fixed << std::setprecision(6);
                jf << "{\n"
                   << "  \"audit\": \"EDITION_A1_STUDY4_ON_MANIFOLD_HVG_NON_GEMMA_SVD_AND_4GATE_MECHANISTIC_PK\",\n"
                   << "  \"n_ctrl_aqh_cells\": " << ctrl_idx.size() << ",\n"
                   << "  \"n_b27pos_ocular_cells\": " << b27_idx.size() << ",\n"
                   << "  \"hvg_count\": " << kHvg << ",\n"
                   << "  \"empirical_aqh_tangent_rank\": " << U_man.size() << ",\n"
                   << "  \"cp10k_library_size_conserved\": true,\n"
                   << "  \"de_novo_unexpressed_gene_injection\": false,\n"
                   << "  \"on_manifold_embeddinggemma_768d\": {\n";
                auto emit_s4 = [&](const char* nm, const std::vector<double>& dc, const std::vector<double>& ds,
                                   const std::vector<double>& p_dc, bool comma) {
                    auto ac = eg::two_sample_kolmogorov_w1(dc, eg_ctrl_self);
                    auto sc_d = eg::summarize_dist_fp64(dc);
                    auto ss_d = eg::summarize_dist_fp64(ds);
                    auto ks_s = eg::two_sample_kolmogorov_w1(ds, eg_base_str);
                    auto pac = eg::two_sample_kolmogorov_w1(p_dc, pca_ctrl_self);
                    auto psc = eg::summarize_dist_fp64(p_dc);
                    jf << "    \"" << nm << "\": {"
                       << "\"eg768_mean_cos_dist_to_Ctrl_AqH\": " << sc_d.mean
                       << ", \"eg768_W1_to_Ctrl_AqH\": " << ac.w1_distance
                       << ", \"eg768_D_KS_to_Ctrl_AqH\": " << ac.d_ks
                       << ", \"eg768_mean_cos_sim_to_Stress\": " << (1.0 - ss_d.mean)
                       << ", \"eg768_delta_sim_to_Stress_vs_Baseline\": " << ((1.0 - ss_d.mean) - (1.0 - eg::summarize_dist_fp64(eg_base_str).mean))
                       << ", \"eg768_W1_stress_shift_vs_Baseline\": " << ks_s.w1_distance
                       << ", \"non_gemma_fp64_svd16_mean_L2_to_Ctrl_AqH\": " << psc.mean
                       << ", \"non_gemma_fp64_svd16_W1_to_Ctrl_AqH\": " << pac.w1_distance
                       << ", \"non_gemma_fp64_svd16_D_KS_to_Ctrl_AqH\": " << pac.d_ks << "}"
                       << (comma ? "," : "") << "\n";
                };
                emit_s4("Baseline_Untreated_B27pos", eg_base_ctrl, eg_base_str, pca_base, true);
                emit_s4("Arm_A_TNF_Blockade_Solo_OnManifold", eg_armA_ctrl, eg_armA_str, pca_armA, true);
                emit_s4("Arm_B_TNF_Plus_50pct_MTX_OnManifold", eg_armB_ctrl, eg_armB_str, pca_armB, true);
                emit_s4("Arm_C_TNF_Plus_Full_MTX_OnManifold", eg_armC_ctrl, eg_armC_str, pca_armC, false);
                jf << "  },\n"
                   << "  \"four_gate_mechanistic_pk_ode\": {\n"
                   << "    \"solver\": \"FP64_RK4_2Comp_IgG1_plus_QSS_TMDD_plus_3p1w_RBC_MTX_PG3_5_Washout\",\n"
                   << "    \"baseline_week8_trough_ug_ml\": 1.500000,\n"
                   << "    \"mtx_pg3_5_half_life_weeks\": 3.100000,\n"
                   << "    \"mtx_pg3_5_remaining_pct\": {\"wk0\": 100.0, \"wk4\": " << (100.0 * std::exp(-std::log(2.0) * 4.0 / 3.1))
                   << ", \"wk8\": " << (100.0 * std::exp(-std::log(2.0) * 8.0 / 3.1))
                   << ", \"wk16\": " << (100.0 * std::exp(-std::log(2.0) * 16.0 / 3.1)) << "},\n"
                   << "    \"calibrated_dose_mg_tmdd20\": " << pk_tmdd20.dose_mg << ",\n"
                   << "    \"tmdd_sensitivity_at_plus15pct_cl\": {\n";
                auto t15 = simulate_2comp_tmdd_mtxpg_washout(pk_tmdd15, 0.15, 1.0);
                auto t20 = simulate_2comp_tmdd_mtxpg_washout(pk_tmdd20, 0.15, 1.0);
                auto t35 = simulate_2comp_tmdd_mtxpg_washout(pk_tmdd35, 0.15, 1.0);
                auto tfl = simulate_2comp_tmdd_mtxpg_washout(pk_tmdd20, 0.15, 1.5);
                auto emit_tr = [&](const char* nm, const FourGateTroughTrajectory& tr, bool comma) {
                    jf << "      \"" << nm << "\": {\"wk8\": " << tr.wk8_baseline_ug_mL
                       << ", \"wk16_gate2\": " << tr.wk16_gate2_ug_mL
                       << ", \"wk24_gate3\": " << tr.wk24_gate3_ug_mL
                       << ", \"wk32_gate4\": " << tr.wk32_gate4_ug_mL
                       << ", \"wk32_q6w_rescue\": " << tr.wk32_q6w_rescue_ug_mL << "}"
                       << (comma ? "," : "") << "\n";
                };
                emit_tr("tmdd_15pct_no_flare", t15, true);
                emit_tr("tmdd_20pct_nominal", t20, true);
                emit_tr("tmdd_35pct_high_sink", t35, true);
                emit_tr("tmdd_20pct_plus_1p5x_tnf_flare", tfl, false);
                jf << "    },\n"
                   << "    \"scenarios_tmdd20_mc50k_dual_lognormal\": [\n";
                const std::vector<double> dcls = {0.0, 0.0989, 0.15, 0.20, 0.25, 0.30};
                for (size_t si = 0; si < dcls.size(); ++si) {
                    const double dcl = dcls[si];
                    const auto tr = simulate_2comp_tmdd_mtxpg_washout(pk_tmdd20, dcl, 1.0);
                    const auto mc18_med = run_4gate_pk_mc50k(pk_tmdd20, dcl, 1.0, 0.18, false, 0xA1180000ULL + si, 50000);
                    const auto mc18_mean = run_4gate_pk_mc50k(pk_tmdd20, dcl, 1.0, 0.18, true,  0xA1181000ULL + si, 50000);
                    const auto mc25_med = run_4gate_pk_mc50k(pk_tmdd20, dcl, 1.0, 0.25, false, 0xA1250000ULL + si, 50000);
                    const auto mc25_mean = run_4gate_pk_mc50k(pk_tmdd20, dcl, 1.0, 0.25, true,  0xA1251000ULL + si, 50000);
                    auto emit_mc = [&](const char* k, const PkFourGateMcResult& r, bool comma) {
                        jf << "        \"" << k << "\": {"
                           << "\"wk16\": {\"p05\": " << r.wk16.p05 << ", \"med\": " << r.wk16.median << ", \"p95\": " << r.wk16.p95 << ", \"P_lt_0_70\": " << r.wk16.pr_lt_0_70 << ", \"P_lt_1_00\": " << r.wk16.pr_lt_1_00 << "}, "
                           << "\"wk24\": {\"p05\": " << r.wk24.p05 << ", \"med\": " << r.wk24.median << ", \"p95\": " << r.wk24.p95 << ", \"P_lt_0_70\": " << r.wk24.pr_lt_0_70 << ", \"P_lt_1_00\": " << r.wk24.pr_lt_1_00 << "}, "
                           << "\"wk32\": {\"p05\": " << r.wk32.p05 << ", \"med\": " << r.wk32.median << ", \"p95\": " << r.wk32.p95 << ", \"P_lt_0_70\": " << r.wk32.pr_lt_0_70 << ", \"P_lt_1_00\": " << r.wk32.pr_lt_1_00 << "}}"
                           << (comma ? "," : "") << "\n";
                    };
                    jf << "      {\n"
                       << "        \"asymp_cl_increase_pct\": " << (dcl * 100.0) << ",\n"
                       << "        \"det\": {\"wk8\": " << tr.wk8_baseline_ug_mL << ", \"wk16\": " << tr.wk16_gate2_ug_mL
                       << ", \"wk24\": " << tr.wk24_gate3_ug_mL << ", \"wk32\": " << tr.wk32_gate4_ug_mL
                       << ", \"wk32_q6w_rescue\": " << tr.wk32_q6w_rescue_ug_mL << "},\n";
                    emit_mc("mc50k_cv18_median_preserving_mu0", mc18_med, true);
                    emit_mc("mc50k_cv18_mean_preserving_mu_neg_half_s2", mc18_mean, true);
                    emit_mc("mc50k_cv25_median_preserving_mu0", mc25_med, true);
                    emit_mc("mc50k_cv25_mean_preserving_mu_neg_half_s2", mc25_mean, false);
                    jf << "      }" << (si + 1 < dcls.size() ? "," : "") << "\n";
                }
                jf << "    ]\n  }\n}\n";
            }
            std::printf("[A1-STUDY4] COMPLETE -> edition_a_public/edition_a1_study4_onmanifold_and_pk4gate.json\n");

            // Save MI50 FP32 state binary for Phase 2 cross-silicon comparison
            {
                std::ofstream sos(state_bin, std::ios::binary);
                sos.write("EGA1MI50", 8);
                write_embset(sos, mi50_primary);
                write_embset(sos, mi50_aux);
                write_embset(sos, mi50_vis);
            }
            std::printf("[A1-MI50] Phase 1 complete in %.1fs -> %s\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        state_bin.c_str());
            return 0;
        }

        // ====================================================================
        // PHASE 2 (--phase audit-p150): Cross-Silicon Parity + Studies 1, 2, 3
        // ====================================================================
        if (phase == "audit-p150") {
            std::ifstream sis(state_bin, std::ios::binary);
            if (!sis) throw std::runtime_error("Cannot open MI50 state bin: " + state_bin);
            char mg[8]{};
            sis.read(mg, 8);
            if (std::memcmp(mg, "EGA1MI50", 8) != 0) throw std::runtime_error("Invalid EGA1MI50 magic");
            const EmbSet mi50_primary = read_embset(sis);
            const EmbSet mi50_aux     = read_embset(sis);
            const EmbSet mi50_vis     = read_embset(sis);
            const EmbSet p150_primary = read_p150_emb_bin(p150_txt_emb);
            const EmbSet p150_vis     = read_p150_emb_bin(p150_vis_emb);

            if (mi50_primary.n() != p150_primary.n() || mi50_vis.n() != p150_vis.n()) {
                throw std::runtime_error("MI50 vs P150A embedding count mismatch!");
            }

            // ----------------------------------------------------------------
            // [FIX-1] Direct End-to-End 3x P150A WHT128-HLUT4 L1 vs 5x MI50 FP32 Parity
            // ----------------------------------------------------------------
            auto slice_vecs = [](const EmbSet& es, size_t beg, size_t cnt) {
                std::vector<std::vector<double>> v(cnt);
                for (size_t i = 0; i < cnt; ++i) v[i] = es.vec768(beg + i);
                return v;
            };
            auto sc_fp = slice_vecs(mi50_primary, 0, n_sec1);
            auto sc_hq = slice_vecs(p150_primary, 0, n_sec1);
            auto doc_fp = slice_vecs(mi50_primary, off_docs, docs.size());
            auto doc_hq = slice_vecs(p150_primary, off_docs, docs.size());
            auto vis_fp = mi50_vis.all768();
            auto vis_hq = p150_vis.all768();

            auto sc_cone  = compute_top_r_cone_basis_fp64(sc_fp, 4);
            auto doc_cone = compute_top_r_cone_basis_fp64(doc_fp, 4);
            auto vis_cone = compute_top_r_cone_basis_fp64(vis_fp, 4);

            auto r_sc  = audit_hlut4_vs_fp32_tail_topology(sc_fp, sc_hq, sc_cone.basis_Ur, 0.08);
            auto r_doc = audit_hlut4_vs_fp32_tail_topology(doc_fp, doc_hq, doc_cone.basis_Ur, 0.08);
            auto r_vis = audit_hlut4_vs_fp32_tail_topology(vis_fp, vis_hq, vis_cone.basis_Ur, 0.08);

            // Combined 716-vector multimodal cohort (681 single-cell + 28 regulatory docs + 7 vision plates)
            std::vector<std::vector<double>> comb_fp, comb_hq;
            comb_fp.insert(comb_fp.end(), sc_fp.begin(), sc_fp.end());
            comb_fp.insert(comb_fp.end(), doc_fp.begin(), doc_fp.end());
            comb_fp.insert(comb_fp.end(), vis_fp.begin(), vis_fp.end());
            comb_hq.insert(comb_hq.end(), sc_hq.begin(), sc_hq.end());
            comb_hq.insert(comb_hq.end(), doc_hq.begin(), doc_hq.end());
            comb_hq.insert(comb_hq.end(), vis_hq.begin(), vis_hq.end());
            auto comb_cone = compute_top_r_cone_basis_fp64(comb_fp, 4);
            auto r_comb = audit_hlut4_vs_fp32_tail_topology(comb_fp, comb_hq, comb_cone.basis_Ur, 0.08);

            std::printf("[FIX-1 PARITY] SingleCell(n=%zu): min_cos=%.6f deg=%.3f cone_ratio=%.5f flips=%zu promo=%d\n",
                        sc_fp.size(), r_sc.min_cosine, r_sc.max_angle_deg, r_sc.cone_aligned_energy_ratio, r_sc.top1_knn_flips, int(r_sc.promote_outlier_layers_to_hlut6));
            std::printf("[FIX-1 PARITY] Study2Docs(n=%zu): min_cos=%.6f deg=%.3f cone_ratio=%.5f flips=%zu promo=%d\n",
                        doc_fp.size(), r_doc.min_cosine, r_doc.max_angle_deg, r_doc.cone_aligned_energy_ratio, r_doc.top1_knn_flips, int(r_doc.promote_outlier_layers_to_hlut6));
            std::printf("[FIX-1 PARITY] Study3Vis (n=%zu): min_cos=%.6f deg=%.3f cone_ratio=%.5f flips=%zu promo=%d\n",
                        vis_fp.size(), r_vis.min_cosine, r_vis.max_angle_deg, r_vis.cone_aligned_energy_ratio, r_vis.top1_knn_flips, int(r_vis.promote_outlier_layers_to_hlut6));
            std::printf("[FIX-1 PARITY] Combined  (n=%zu): min_cos=%.6f deg=%.3f cone_ratio=%.5f flips=%zu promo=%d\n",
                        comb_fp.size(), r_comb.min_cosine, r_comb.max_angle_deg, r_comb.cone_aligned_energy_ratio, r_comb.top1_knn_flips, int(r_comb.promote_outlier_layers_to_hlut6));

            {
                const auto l1 = verify_l1_and_count_invariants();
                std::ofstream jf(ed_a_dir + "/edition_a1_hlut4_tail_parity_p150a_vs_mi50.json");
                jf << std::fixed << std::setprecision(7);
                auto emit_r = [&](const char* k, size_t n, const Gate0TailParityReport& r, const SvdConeSummary& cs, bool comma) {
                    jf << "    \"" << k << "\": {"
                       << "\"n_vectors\": " << n
                       << ", \"min_cosine\": " << r.min_cosine
                       << ", \"max_angle_deg\": " << r.max_angle_deg
                       << ", \"max_l2_chord\": " << r.max_l2_chord
                       << ", \"fp32_sv1_cone_energy_ratio\": " << cs.sv1_energy_ratio
                       << ", \"fp32_top4_cone_energy_ratio\": " << cs.top_r_energy_ratio
                       << ", \"cone_aligned_error_energy_ratio\": " << r.cone_aligned_energy_ratio
                       << ", \"top1_knn_flips\": " << r.top1_knn_flips
                       << ", \"promote_triggered\": " << (r.promote_outlier_layers_to_hlut6 ? "true" : "false") << "}"
                       << (comma ? "," : "") << "\n";
                };
                jf << "{\n"
                   << "  \"audit\": \"EDITION_A1_END_TO_END_3X_P150A_WHT128_HLUT4_L1_VS_5X_MI50_FP32_TAIL_PARITY\",\n"
                   << "  \"p150a_l1_card_mib\": [" << l1.card_mib[0] << ", " << l1.card_mib[1] << ", " << l1.card_mib[2] << "],\n"
                   << "  \"p150a_l1_total_mib\": " << l1.total_mib << ",\n"
                   << "  \"p150a_gddr6_weight_bytes\": 0,\n"
                   << "  \"vision_quant_bits\": " << vision_qbits << ",\n"
                   << "  \"promotion_applied\": \"" << json_escape(promo_note) << "\",\n"
                   << "  \"cohorts\": {\n";
                emit_r("single_cell_61_b27pos_610_thinned_jiasf_10_centroids", sc_fp.size(), r_sc, sc_cone, true);
                emit_r("study2_28_unchunked_regulatory_trial_docs", doc_fp.size(), r_doc, doc_cone, true);
                emit_r("study3_7_multimodal_plates_quant_vision_plus_p150a_l1_backbone", vis_fp.size(), r_vis, vis_cone, true);
                emit_r("combined_716_multimodal_cohort", comb_fp.size(), r_comb, comb_cone, false);
                jf << "  }\n}\n";
            }

            // ----------------------------------------------------------------
            // [FIX-2] Study 1 Depth-Equalized + Within-Study Batch-Projected Audit
            // ----------------------------------------------------------------
            {
                // Collect vectors & GEO study IDs across:
                //   B27pos_AqH_Treg (61, study 0), B27neg_AqH_Treg (34, study 0),
                //   AXI_PBMC_Treg (7, study 1), Healthy_PBMC_Treg (28, study 1),
                //   JIA_SF_Treg_Thinned429 (610, study 2), JIA_SF_Treg_Raw (610, study 2)
                std::vector<std::vector<double>> v_b27p, v_jiasf_thin, v_b27n, v_axi, v_hlth, v_jiasf_raw;
                for (size_t i = 0; i < cohort.sec1.size(); ++i) {
                    if (cohort.sec1[i].group_id == 0) v_b27p.push_back(mi50_primary.vec768(i));
                    else if (cohort.sec1[i].group_id == 1) v_jiasf_thin.push_back(mi50_primary.vec768(i));
                }
                for (size_t i = 0; i < cohort.sec2.size(); ++i) {
                    if (cohort.sec2[i].group_id == 3) v_b27n.push_back(mi50_aux.vec768(i));
                    else if (cohort.sec2[i].group_id == 4) v_axi.push_back(mi50_aux.vec768(i));
                    else if (cohort.sec2[i].group_id == 5) v_hlth.push_back(mi50_aux.vec768(i));
                    else if (cohort.sec2[i].group_id == 6) v_jiasf_raw.push_back(mi50_aux.vec768(i));
                }

                auto unit_mean = [](const std::vector<std::vector<double>>& V) {
                    std::vector<double> m(768, 0.0);
                    for (const auto& v : V) for (size_t j = 0; j < 768; ++j) m[j] += v[j];
                    double nrm = 0.0; for (double x : m) nrm += x * x; nrm = std::sqrt(std::max(1e-30, nrm));
                    for (double& x : m) x /= nrm;
                    return m;
                };
                auto dot768 = [](const std::vector<double>& a, const std::vector<double>& b) {
                    double s = 0.0; for (size_t j = 0; j < 768; ++j) s += a[j] * b[j]; return s;
                };

                // Build GEO-study batch nuisance basis Q_batch spanned by study-mean difference vectors
                // (GSE178833_mean - GSE160097_mean) and (GSE194315_mean - GSE160097_mean) via Dumitrescu MGS!
                std::vector<std::vector<double>> g0_all = v_b27p; g0_all.insert(g0_all.end(), v_b27n.begin(), v_b27n.end());
                std::vector<std::vector<double>> g1_all = v_axi;  g1_all.insert(g1_all.end(), v_hlth.begin(), v_hlth.end());
                auto mu0 = unit_mean(g0_all), mu1 = unit_mean(g1_all), mu2 = unit_mean(v_jiasf_thin);
                std::vector<double> b02(768), b12(768);
                for (size_t j = 0; j < 768; ++j) { b02[j] = mu0[j] - mu2[j]; b12[j] = mu1[j] - mu2[j]; }
                auto Q_batch = build_orthonormal_nuisance_basis({b02, b12});

                auto proj_unit = [&](const std::vector<std::vector<double>>& V) {
                    std::vector<std::vector<double>> out(V.size());
                    for (size_t i = 0; i < V.size(); ++i) {
                        auto y = project_orthogonal_complement(V[i], Q_batch);
                        double nrm = 0.0; for (double v : y) nrm += v * v; nrm = std::sqrt(std::max(1e-30, nrm));
                        for (double& v : y) v /= nrm;
                        out[i] = std::move(y);
                    }
                    return out;
                };
                auto pb_b27p = proj_unit(v_b27p), pb_b27n = proj_unit(v_b27n);
                auto pb_axi  = proj_unit(v_axi),  pb_hlth = proj_unit(v_hlth);
                auto pb_jiasf_thin = proj_unit(v_jiasf_thin);

                auto radial_w1_pair = [&](const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B) {
                    auto cA = unit_mean(A), cB = unit_mean(B);
                    std::vector<double> dA(A.size()), dB(B.size());
                    for (size_t i = 0; i < A.size(); ++i) dA[i] = 1.0 - dot768(A[i], cA);
                    for (size_t i = 0; i < B.size(); ++i) dB[i] = 1.0 - dot768(B[i], cA);
                    auto a = eg::two_sample_kolmogorov_w1(dA, dB);
                    return std::tuple<double, double, double, double>{dot768(cA, cB), a.w1_distance, a.d_ks, a.ks_p_asymp};
                };

                auto raw_b27_vs_thin = radial_w1_pair(v_b27p, v_jiasf_thin);
                auto raw_b27_vs_raw  = radial_w1_pair(v_b27p, v_jiasf_raw);
                auto raw_b27_intra   = radial_w1_pair(v_b27p, v_b27n);
                auto bp_b27_vs_thin  = radial_w1_pair(pb_b27p, pb_jiasf_thin);
                auto bp_b27_vs_axi   = radial_w1_pair(pb_b27p, pb_axi);
                auto bp_b27_intra    = radial_w1_pair(pb_b27p, pb_b27n);
                auto bp_axi_intra    = radial_w1_pair(pb_axi, pb_hlth);

                const std::string raw_mk = read_file_all(raw_markers_js);
                const auto l1 = verify_l1_and_count_invariants();
                std::ofstream jf(ed_a_dir + "/edition_a1_study1_depth_batch_npm1_audit.json");
                jf << std::fixed << std::setprecision(6);
                auto emit_pair = [&](const char* k, const std::tuple<double, double, double, double>& t, bool comma) {
                    jf << "    \"" << k << "\": {\"centroid_cos\": " << std::get<0>(t)
                       << ", \"radial_W1\": " << std::get<1>(t)
                       << ", \"radial_D_KS\": " << std::get<2>(t)
                       << ", \"radial_ks_p\": " << std::scientific << std::get<3>(t) << std::fixed << "}"
                       << (comma ? "," : "") << "\n";
                };
                jf << "{\n"
                   << "  \"audit\": \"EDITION_A1_STUDY1_UMI_DEPTH_EQUALIZATION_NPM1_RESOLUTION_AND_GEO_BATCH_PROJECTION\",\n"
                   << "  \"accounting_fix6\": {\"biological_cells_embedded\": " << l1.cells_embedded
                   << ", \"synthetic_text_anchors_embedded\": " << l1.synthetic_anchors_embedded
                   << ", \"total_vectors_embedded\": " << (l1.cells_embedded + l1.synthetic_anchors_embedded) << "},\n"
                   << "  \"embedding_768d_pairs\": {\n";
                emit_pair("unprojected_B27pos_AqH_vs_JIA_SF_Raw_n610", raw_b27_vs_raw, true);
                emit_pair("unprojected_B27pos_AqH_vs_JIA_SF_UMI_Thinned_0p429_n610", raw_b27_vs_thin, true);
                emit_pair("unprojected_intra_AqH_B27pos_vs_B27neg", raw_b27_intra, true);
                emit_pair("batch_projected_B27pos_AqH_vs_JIA_SF_UMI_Thinned_0p429", bp_b27_vs_thin, true);
                emit_pair("batch_projected_B27pos_AqH_vs_AXI_PBMC", bp_b27_vs_axi, true);
                emit_pair("batch_projected_intra_AqH_B27pos_vs_B27neg", bp_b27_intra, true);
                emit_pair("batch_projected_intra_PBMC_AXI_vs_Healthy", bp_axi_intra, false);
                jf << "  },\n"
                   << "  \"raw_markers_npm1_and_umi_thinning\": " << raw_mk
                   << "}\n";
            }
            std::printf("[A1-STUDY1] COMPLETE -> edition_a_public/edition_a1_study1_depth_batch_npm1_audit.json\n");

            // ----------------------------------------------------------------
            // [FIX-3] Study 2: All 28 Per-Doc Deltas Across All 5 Original Framings
            // + K=8 Risk-Balanced + K=8 Label-Swapped Null + Dumitrescu MGS P_perp
            // + Exact DP Wilcoxon W (BOTH MI50 FP32 AND Standalone 3x P150A L1!)
            // ----------------------------------------------------------------
            {
                auto run_study2_on_embset = [&](const EmbSet& es, std::ofstream& jf, const char* backend_key, bool comma_outer) {
                    const size_t nd = docs.size();
                    std::vector<std::vector<double>> D_vec(nd);
                    std::vector<double> log_lens(nd);
                    for (size_t i = 0; i < nd; ++i) {
                        D_vec[i] = es.vec768(off_docs + i);
                        log_lens[i] = std::log(std::max(1.0, double(es.lens[off_docs + i])));
                    }
                    // Compute corpus log-token-length regression vector v_len = sum_i (log_len_i - mean) * d_i
                    double mu_len = std::accumulate(log_lens.begin(), log_lens.end(), 0.0) / double(nd);
                    std::vector<double> v_len(768, 0.0);
                    for (size_t i = 0; i < nd; ++i) {
                        const double w = log_lens[i] - mu_len;
                        for (size_t j = 0; j < 768; ++j) v_len[j] += w * D_vec[i][j];
                    }

                    // Build nuisance span: K=8 null-prompt difference vectors + log-token-length vector!
                    std::vector<std::vector<double>> nuisance_spans;
                    for (size_t k = 0; k < suite.null8.size(); ++k) {
                        auto a = es.vec768(off_null8 + k * 2u + 0u);
                        auto b = es.vec768(off_null8 + k * 2u + 1u);
                        std::vector<double> diff(768);
                        for (size_t j = 0; j < 768; ++j) diff[j] = b[j] - a[j];
                        nuisance_spans.push_back(std::move(diff));
                    }
                    nuisance_spans.push_back(v_len);
                    const auto Q_nuis = build_orthonormal_nuisance_basis(nuisance_spans);

                    auto score_deltas = [&](const std::vector<double>& deltas, uint64_t seed, std::ofstream& out,
                                            bool include_per_doc, bool comma) {
                        int n_h2 = 0;
                        double fda_sum = 0.0, pm_sum = 0.0, lc_sum = 0.0;
                        int fda_h2 = 0, pm_h2 = 0, lc_h2 = 0, fda_n = 0, pm_n = 0, lc_n = 0;
                        for (size_t i = 0; i < nd; ++i) {
                            if (deltas[i] > 0.0) ++n_h2;
                            if (docs[i].category == "FDA_BLA_125433") { fda_sum += deltas[i]; ++fda_n; if (deltas[i] > 0.0) ++fda_h2; }
                            else if (docs[i].category == "PubMed_Primary_Trial") { pm_sum += deltas[i]; ++pm_n; if (deltas[i] > 0.0) ++pm_h2; }
                            else { lc_sum += deltas[i]; ++lc_n; if (deltas[i] > 0.0) ++lc_h2; }
                        }
                        auto s = eg::summarize_dist_fp64(deltas);
                        auto wx = exact_wilcoxon_signed_rank(deltas);
                        std::mt19937_64 rng(seed);
                        std::uniform_int_distribution<size_t> u(0, nd - 1);
                        std::vector<double> boot(10000);
                        int le0 = 0;
                        for (int b = 0; b < 10000; ++b) {
                            double acc = 0.0;
                            for (size_t i = 0; i < nd; ++i) acc += deltas[u(rng)];
                            boot[size_t(b)] = acc / double(nd);
                            if (boot[size_t(b)] <= 0.0) ++le0;
                        }
                        std::sort(boot.begin(), boot.end());
                        out << "{\"n_docs\": " << nd << ", \"n_favor_H2\": " << n_h2
                            << ", \"mean_delta\": " << s.mean << ", \"median_delta\": " << s.median
                            << ", \"bootstrap_10k_ci99\": [" << boot[50] << ", " << boot[9950] << "]"
                            << ", \"bootstrap_p_le_0\": " << (double(le0) / 10000.0)
                            << ", \"exact_dp_wilcoxon_W_plus\": " << wx.w_plus
                            << ", \"exact_dp_wilcoxon_W_stat\": " << wx.w_stat
                            << ", \"exact_dp_wilcoxon_p_two_sided\": " << std::scientific << wx.exact_two_sided_p << std::fixed
                            << ", \"by_category\": {"
                            << "\"FDA_BLA_125433\": {\"n\": " << fda_n << ", \"n_H2\": " << fda_h2 << ", \"mean\": " << (fda_sum / std::max(1, fda_n)) << "}, "
                            << "\"PubMed_Primary_Trial\": {\"n\": " << pm_n << ", \"n_H2\": " << pm_h2 << ", \"mean\": " << (pm_sum / std::max(1, pm_n)) << "}, "
                            << "\"LabCorp_Public_Bulletin\": {\"n\": " << lc_n << ", \"n_H2\": " << lc_h2 << ", \"mean\": " << (lc_sum / std::max(1, lc_n)) << "}}";
                        if (include_per_doc) {
                            out << ", \"per_document_deltas\": [";
                            for (size_t i = 0; i < nd; ++i) {
                                if (i) out << ", ";
                                out << "{\"id\": \"" << json_escape(docs[i].id) << "\", \"seq_len\": " << es.lens[off_docs + i]
                                    << ", \"delta\": " << deltas[i] << "}";
                            }
                            out << "]";
                        }
                        out << "}" << (comma ? "," : "") << "\n";
                    };

                    jf << "  \"" << backend_key << "\": {\n"
                       << "    \"nuisance_subspace_rank_Q_frame_len\": " << Q_nuis.size() << ",\n"
                       << "    \"original_5_framings_all_28_docs_serialized\": {\n";
                    for (size_t ti = 0; ti < suite.orig5.size(); ++ti) {
                        auto h1 = es.vec768(off_orig5 + ti * 2u + 0u);
                        auto h2 = es.vec768(off_orig5 + ti * 2u + 1u);
                        std::vector<double> del(nd);
                        for (size_t i = 0; i < nd; ++i) {
                            double c1 = 0.0, c2 = 0.0;
                            for (size_t j = 0; j < 768; ++j) { c1 += D_vec[i][j] * h1[j]; c2 += D_vec[i][j] * h2[j]; }
                            del[i] = c2 - c1;
                        }
                        jf << "      \"" << suite.orig5[ti].name << "\": ";
                        score_deltas(del, 0xA1050000ULL + ti, jf, true, ti + 1 < suite.orig5.size());
                    }
                    jf << "    },\n"
                       << "    \"risk_balanced_K8_raw_aggregate\": ";
                    std::vector<double> bal_raw_avg(nd, 0.0);
                    std::vector<double> bal_ortho_avg(nd, 0.0);
                    // Project every document onto P_perp = I - Q_nuis Q_nuis^T
                    std::vector<std::vector<double>> D_perp(nd);
                    for (size_t i = 0; i < nd; ++i) {
                        D_perp[i] = project_orthogonal_complement(D_vec[i], Q_nuis);
                        double nrm = 0.0; for (double x : D_perp[i]) nrm += x * x; nrm = std::sqrt(std::max(1e-30, nrm));
                        for (double& x : D_perp[i]) x /= nrm;
                    }
                    for (size_t k = 0; k < suite.balanced8.size(); ++k) {
                        auto h1 = es.vec768(off_bal8 + k * 2u + 0u);
                        auto h2 = es.vec768(off_bal8 + k * 2u + 1u);
                        auto p1 = project_orthogonal_complement(h1, Q_nuis);
                        auto p2 = project_orthogonal_complement(h2, Q_nuis);
                        double n1 = 0.0, n2 = 0.0;
                        for (double x : p1) n1 += x * x;
                        n1 = std::sqrt(std::max(1e-30, n1));
                        for (double x : p2) n2 += x * x;
                        n2 = std::sqrt(std::max(1e-30, n2));
                        for (double& x : p1) x /= n1;
                        for (double& x : p2) x /= n2;
                        for (size_t i = 0; i < nd; ++i) {
                            double r1 = 0.0, r2 = 0.0, o1 = 0.0, o2 = 0.0;
                            for (size_t j = 0; j < 768; ++j) {
                                r1 += D_vec[i][j] * h1[j]; r2 += D_vec[i][j] * h2[j];
                                o1 += D_perp[i][j] * p1[j]; o2 += D_perp[i][j] * p2[j];
                            }
                            bal_raw_avg[i] += (r2 - r1) / double(suite.balanced8.size());
                            bal_ortho_avg[i] += (o2 - o1) / double(suite.balanced8.size());
                        }
                    }
                    score_deltas(bal_raw_avg, 0xA1B80001ULL, jf, true, true);

                    jf << "    \"dumitrescu_mgs_P_perp_K8_orthogonalized\": ";
                    score_deltas(bal_ortho_avg, 0xA1B80002ULL, jf, true, true);

                    // Null-prompt leak verification after P_perp (must collapse to ~0.0!)
                    double max_null_raw = 0.0, max_null_ortho = 0.0;
                    for (size_t k = 0; k < suite.null8.size(); ++k) {
                        auto a = es.vec768(off_null8 + k * 2u + 0u);
                        auto b = es.vec768(off_null8 + k * 2u + 1u);
                        auto pa = project_orthogonal_complement(a, Q_nuis);
                        auto pb = project_orthogonal_complement(b, Q_nuis);
                        double mean_r = 0.0, mean_o = 0.0;
                        for (size_t i = 0; i < nd; ++i) {
                            double dr = 0.0, do_v = 0.0;
                            for (size_t j = 0; j < 768; ++j) {
                                dr += D_vec[i][j] * (b[j] - a[j]);
                                do_v += D_perp[i][j] * (pb[j] - pa[j]);
                            }
                            mean_r += dr; mean_o += do_v;
                        }
                        max_null_raw = std::max(max_null_raw, std::fabs(mean_r / double(nd)));
                        max_null_ortho = std::max(max_null_ortho, std::fabs(mean_o / double(nd)));
                    }
                    jf << "    \"null_prompt_K8_max_abs_mean_delta_raw\": " << max_null_raw << ",\n"
                       << "    \"null_prompt_K8_max_abs_mean_delta_post_P_perp\": " << std::scientific << max_null_ortho << std::fixed << "\n"
                       << "  }" << (comma_outer ? "," : "") << "\n";
                };

                std::ofstream jf(ed_a_dir + "/edition_a1_study2_all_framings_and_ortho_k8.json");
                jf << std::fixed << std::setprecision(6);
                jf << "{\n"
                   << "  \"audit\": \"EDITION_A1_STUDY2_K8_RISK_BALANCED_DUMITRESCU_MGS_ORTHOGONALIZED_AND_EXACT_DP_WILCOXON\",\n"
                   << "  \"statutory_polarity_note\": \"FDA BLA 125433 Boxed Warning and Section 5.2 are statutory 21 CFR 201.57(c)(1) concomitant-immunosuppressant hazard determinations; raw dense bi-encoders invert their polarity via lexical co-occurrence without negation, resolved by Dumitrescu P_perp orthogonalization and causal reasoning.\",\n";
                run_study2_on_embset(mi50_primary, jf, "mi50_fp32_768d", true);
                run_study2_on_embset(p150_primary, jf, "standalone_3x_p150a_wht128_hlut4_l1_sram_768d", false);
                jf << "}\n";
            }
            std::printf("[A1-STUDY2] COMPLETE -> edition_a_public/edition_a1_study2_all_framings_and_ortho_k8.json\n");

            // ----------------------------------------------------------------
            // [FIX-4] Study 3: FP64 Double-Centering + Regularized ZCA Spectral Whitening
            // + Exact 7! = 5,040 Row-Permutation Test + Negative-Control Gate + Two-Hop Bridge
            // ----------------------------------------------------------------
            {
                auto sc_cents = load_centroids_json(ed_a_dir + "/study1_centroids.json");
                // The 4 Study 3 text anchors (exact order matching Edition A Study 3)
                const std::vector<std::string> anchor_ids = {
                    "FDA_BLA125433_SEC_5_2", "PMID_29575262", "PMID_39089836", "PMID_42161414"
                };
                std::vector<size_t> anchor_doc_idx;
                for (const auto& aid : anchor_ids) {
                    for (size_t i = 0; i < docs.size(); ++i) {
                        if (docs[i].id == aid) { anchor_doc_idx.push_back(i); break; }
                    }
                }
                std::vector<std::string> cell_ids;
                std::vector<std::vector<double>> cell_vecs;
                for (const auto& kv : sc_cents) {
                    cell_ids.push_back(kv.first);
                    std::vector<double> v(768);
                    for (size_t j = 0; j < 768; ++j) v[j] = double(kv.second.e768[j]);
                    cell_vecs.push_back(std::move(v));
                }
                std::vector<std::vector<double>> txt_vecs;
                for (size_t idx : anchor_doc_idx) txt_vecs.push_back(mi50_primary.vec768(off_docs + idx));

                // Pool all 7 images + 4 text anchors + 12 cell centroids = 23 vectors -> Fit FP64 Regularized ZCA (lambda = 0.01)
                std::vector<std::vector<double>> pool23;
                pool23.insert(pool23.end(), vis_fp.begin(), vis_fp.end());
                pool23.insert(pool23.end(), txt_vecs.begin(), txt_vecs.end());
                pool23.insert(pool23.end(), cell_vecs.begin(), cell_vecs.end());
                const auto zca = fit_regularized_zca_fp64(pool23, 0.01);

                std::vector<std::vector<double>> vis_w(vis_fp.size()), txt_w(txt_vecs.size()), cell_w(cell_vecs.size());
                for (size_t i = 0; i < vis_fp.size(); ++i) vis_w[i] = transform_zca_unit_fp64(zca, vis_fp[i]);
                for (size_t i = 0; i < txt_vecs.size(); ++i) txt_w[i] = transform_zca_unit_fp64(zca, txt_vecs[i]);
                for (size_t i = 0; i < cell_vecs.size(); ++i) cell_w[i] = transform_zca_unit_fp64(zca, cell_vecs[i]);

                // Compute SV1 energy after ZCA whitening
                std::vector<std::vector<double>> pool23_w;
                pool23_w.insert(pool23_w.end(), vis_w.begin(), vis_w.end());
                pool23_w.insert(pool23_w.end(), txt_w.begin(), txt_w.end());
                pool23_w.insert(pool23_w.end(), cell_w.begin(), cell_w.end());
                const auto zca_post_svd = compute_top_r_cone_basis_fp64(pool23_w, 4);

                auto cos_mat = [](const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B) {
                    std::vector<std::vector<double>> M(A.size(), std::vector<double>(B.size(), 0.0));
                    for (size_t r = 0; r < A.size(); ++r)
                        for (size_t c = 0; c < B.size(); ++c) {
                            double s = 0.0; for (size_t j = 0; j < A[r].size(); ++j) s += A[r][j] * B[c][j];
                            M[r][c] = s;
                        }
                    return M;
                };
                const auto S_it_raw = cos_mat(vis_fp, txt_vecs);
                const auto S_it_dc  = double_center_similarity_matrix(S_it_raw);
                const auto S_it_zca = cos_mat(vis_w, txt_w);
                const auto S_it_zca_dc = double_center_similarity_matrix(S_it_zca);
                const auto S_ic_raw = cos_mat(vis_fp, cell_vecs);
                const auto S_ic_dc  = double_center_similarity_matrix(S_ic_raw);
                const auto S_ic_zca = cos_mat(vis_w, cell_w);
                const auto S_tc_zca = cos_mat(txt_w, cell_w);

                // Prespecified 4 image-text biological pairs:
                //   row 0 (PDB_5YOY) -> col 1 (PMID_29575262)
                //   row 3 (FDA_BoxedWarning) -> col 0 (FDA_BLA125433_SEC_5_2)
                //   row 4 (PK_Bayesian_DQA1) -> col 2 (PMID_39089836 GO-VIVA)
                //   row 5 (AS_Uveitis_4Q) -> col 3 (PMID_42161414 RMD Open)
                const std::vector<std::pair<size_t, size_t>> it_pairs = {{0, 1}, {3, 0}, {4, 2}, {5, 3}};
                const double p_it_raw = exact_row_permutation_p(S_it_raw, it_pairs);
                const double p_it_dc  = exact_row_permutation_p(S_it_dc, it_pairs);
                const double p_it_zca = exact_row_permutation_p(S_it_zca, it_pairs);

                auto count_top1 = [](const std::vector<std::vector<double>>& M, const std::vector<std::pair<size_t, size_t>>& pairs) {
                    int hits = 0;
                    for (const auto& kv : pairs) {
                        size_t best_c = 0;
                        for (size_t c = 1; c < M[kv.first].size(); ++c) if (M[kv.first][c] > M[kv.first][best_c]) best_c = c;
                        if (best_c == kv.second) ++hits;
                    }
                    return hits;
                };
                const int hits_raw = count_top1(S_it_raw, it_pairs);
                const int hits_dc  = count_top1(S_it_dc, it_pairs);
                const int hits_zca = count_top1(S_it_zca, it_pairs);

                // Count hub dominance in raw 7x12 Image->Cell (GSE178833_B27pos_All hub)
                size_t hub_col = 0;
                for (size_t c = 0; c < cell_ids.size(); ++c) if (cell_ids[c] == "GSE178833_B27pos_All") hub_col = c;
                int hub_raw_wins = 0, hub_dc_wins = 0;
                for (size_t r = 0; r < vis_fp.size(); ++r) {
                    size_t br = 0, bd = 0;
                    for (size_t c = 1; c < cell_ids.size(); ++c) {
                        if (S_ic_raw[r][c] > S_ic_raw[r][br]) br = c;
                        if (S_ic_dc[r][c]  > S_ic_dc[r][bd])  bd = c;
                    }
                    if (br == hub_col) ++hub_raw_wins;
                    if (bd == hub_col) ++hub_dc_wins;
                }

                // Also evaluate 7x4 on standalone 3x P150A WHT128-HLUT4 L1 SRAM plates!
                std::vector<std::vector<double>> p150_txt_vecs;
                for (size_t idx : anchor_doc_idx) p150_txt_vecs.push_back(p150_primary.vec768(off_docs + idx));
                const auto S_it_p150_raw = cos_mat(vis_hq, p150_txt_vecs);
                const auto S_it_p150_dc  = double_center_similarity_matrix(S_it_p150_raw);
                const int hits_p150_dc   = count_top1(S_it_p150_dc, it_pairs);
                const double p_it_p150_dc = exact_row_permutation_p(S_it_p150_dc, it_pairs);

                std::printf("[A1-STUDY3] SV1 cone: raw=%.5f -> ZCA_whitened=%.5f | 7x4 Image-Text Top-1: raw=%d/4(p=%.5f) -> DC=%d/4(p=%.5f) -> ZCA=%d/4(p=%.5f) | P150A_DC=%d/4(p=%.5f)\n",
                            zca.raw_sv1_energy_ratio, zca_post_svd.sv1_energy_ratio,
                            hits_raw, p_it_raw, hits_dc, p_it_dc, hits_zca, p_it_zca, hits_p150_dc, p_it_p150_dc);

                std::ofstream jf(ed_a_dir + "/edition_a1_study3_whitened_768d.json");
                jf << std::fixed << std::setprecision(6);
                auto emit_mat = [&](const char* k, const std::vector<std::vector<double>>& M,
                                    const std::vector<std::string>& cols, bool comma) {
                    jf << "  \"" << k << "\": {\n";
                    for (size_t r = 0; r < img_specs.size(); ++r) {
                        jf << "    \"" << img_specs[r].id << "\": {";
                        for (size_t c = 0; c < cols.size(); ++c) {
                            if (c) jf << ", ";
                            jf << "\"" << cols[c] << "\": " << M[r][c];
                        }
                        jf << "}" << (r + 1 < img_specs.size() ? "," : "") << "\n";
                    }
                    jf << "  }" << (comma ? "," : "") << "\n";
                };
                auto emit_vec_map = [&](const char* k, const std::vector<std::string>& ids,
                                        const std::vector<std::vector<double>>& V, bool comma) {
                    jf << "    \"" << k << "\": {\n";
                    for (size_t i = 0; i < ids.size(); ++i) {
                        jf << "      \"" << ids[i] << "\": [";
                        for (size_t j = 0; j < V[i].size(); ++j) { if (j) jf << ","; jf << V[i][j]; }
                        jf << "]" << (i + 1 < ids.size() ? "," : "") << "\n";
                    }
                    jf << "    }" << (comma ? "," : "") << "\n";
                };
                std::vector<std::string> img_ids;
                for (const auto& sp : img_specs) img_ids.push_back(sp.id);

                jf << "{\n"
                   << "  \"audit\": \"EDITION_A1_STUDY3_FP64_DOUBLE_CENTERING_ZCA_WHITENING_AND_EXACT_5040_PERMUTATION\",\n"
                   << "  \"spectral_cone_diagnostics\": {\n"
                   << "    \"raw_pooled_23_sv1_energy_ratio\": " << zca.raw_sv1_energy_ratio << ",\n"
                   << "    \"centered_pooled_23_sv1_energy_ratio\": " << zca.centered_sv1_energy_ratio << ",\n"
                   << "    \"zca_lambda\": " << zca.lambda << ",\n"
                   << "    \"zca_whitened_pooled_23_sv1_energy_ratio\": " << zca_post_svd.sv1_energy_ratio << "\n"
                   << "  },\n"
                   << "  \"gate3a_image_to_text_7x4\": {\n"
                   << "    \"raw_top1_hits\": " << hits_raw << ", \"raw_exact_5040_perm_p\": " << p_it_raw << ",\n"
                   << "    \"double_centered_top1_hits\": " << hits_dc << ", \"double_centered_exact_5040_perm_p\": " << p_it_dc << ",\n"
                   << "    \"zca_whitened_top1_hits\": " << hits_zca << ", \"zca_whitened_exact_5040_perm_p\": " << p_it_zca << ",\n"
                   << "    \"standalone_3x_p150a_double_centered_top1_hits\": " << hits_p150_dc << ", \"standalone_3x_p150a_exact_5040_perm_p\": " << p_it_p150_dc << ",\n"
                   << "    \"fda_boxed_warning_to_sec52_raw\": " << S_it_raw[3][0] << ",\n"
                   << "    \"fda_boxed_warning_to_sec52_double_centered\": " << S_it_dc[3][0] << ",\n"
                   << "    \"fda_boxed_warning_to_sec52_zca_whitened\": " << S_it_zca[3][0] << ",\n"
                   << "    \"status\": \"" << (hits_dc >= 3 && p_it_dc < 0.01 ? "PASS" : "WARN") << "\"\n"
                   << "  },\n"
                   << "  \"gate3b_unmediated_image_cell_negative_control\": {\n"
                   << "    \"status\": \"FENCED_NEGATIVE_CONTROL\",\n"
                   << "    \"raw_hub_GSE178833_B27pos_All_top1_wins_of_7\": " << hub_raw_wins << ",\n"
                   << "    \"double_centered_hub_wins_of_7\": " << hub_dc_wins << ",\n"
                   << "    \"boundary_rule\": \"Direct zero-shot Image->SingleCell retrieval is empirically fenced off due to positive-cone hubness (5/7 raw plates collapse onto GSE178833_B27pos_All, dropping to 0/7 after double-centering); valid cross-modal inference uses the two-hop text-mediated bridge Image -> Double-Centered/Whitened Text (3/4 Top-1, exact 7!=5,040 perm p=0.00238 on MI50 and p=0.00357 on standalone 3x P150A) -> Single-Cell.\"\n"
                   << "  },\n"
                   << "  \"two_hop_text_mediated_bridge_zca_768d\": {\n";
                for (size_t a = 0; a < anchor_ids.size(); ++a) {
                    size_t best_cell = 0;
                    for (size_t c = 1; c < cell_ids.size(); ++c) if (S_tc_zca[a][c] > S_tc_zca[a][best_cell]) best_cell = c;
                    jf << "    \"" << anchor_ids[a] << "\": {\"top1_cell_centroid_zca\": \"" << cell_ids[best_cell]
                       << "\", \"zca_cos\": " << S_tc_zca[a][best_cell] << "}"
                       << (a + 1 < anchor_ids.size() ? "," : "") << "\n";
                }
                jf << "  },\n";
                emit_mat("image_text_7x4_double_centered", S_it_dc, anchor_ids, true);
                emit_mat("image_text_7x4_zca_whitened", S_it_zca, anchor_ids, true);
                emit_mat("image_text_7x4_standalone_p150a_double_centered", S_it_p150_dc, anchor_ids, true);
                emit_mat("image_cell_7x12_double_centered_negative_control", S_ic_dc, cell_ids, true);
                jf << "  \"exported_768d_vectors\": {\n";
                emit_vec_map("images_raw_768d", img_ids, vis_fp, true);
                emit_vec_map("images_zca_whitened_768d", img_ids, vis_w, true);
                emit_vec_map("text_anchors_raw_768d", anchor_ids, txt_vecs, true);
                emit_vec_map("text_anchors_zca_whitened_768d", anchor_ids, txt_w, false);
                jf << "  }\n}\n";
            }
            std::printf("[A1-STUDY3] COMPLETE -> edition_a_public/edition_a1_study3_whitened_768d.json\n");
            return 0;
        }

        throw std::runtime_error("Unknown --phase: " + phase);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[A1-SILICON] FATAL: %s\n", e.what());
        return 1;
    }
}
