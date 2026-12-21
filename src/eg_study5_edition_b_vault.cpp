// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Air-Gapped Local Vault Multimodal Synthesis Engine (Study 5, Edition B)
// Runs strictly locally (0 outbound sockets, 0 external OCR, 0 cloud calls) via MI50 FP32 or
// local 127.0.0.1:8058 daemon. All vault paths are supplied at runtime so source contains 0 PII.
#include "eg_image.hpp"
#include "eg_stats.hpp"
#include "hip_gfx906_fp32_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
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

struct BulletinAnchor {
    std::string id;
    std::string expected_tag; // substring matched against plate filename to score Recall@1
    std::string title;
    std::string text;
};

struct CentroidRec {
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
        r.e768 = parse_arr(q2, "emb768", lim);
        r.e512 = parse_arr(q2, "emb512", lim);
        r.e256 = parse_arr(q2, "emb256", lim);
        if (r.e768.size() == 768 && r.e512.size() == 512 && r.e256.size() == 256) out[name] = std::move(r);
        pos = q2 + 4;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string text_gguf   = "upstream/embeddinggemma-biomed-BF16.gguf";
    std::string mm_gguf     = "upstream/mmproj-embeddinggemma-biomed-BF16.gguf";
    std::string plates_dir  = "";
    std::string chart_md    = "";
    std::string cent_json   = "edition_a_public/study1_centroids.json";
    std::string out_json    = "";
    int device_id           = 0;
    int soft_tokens         = 560;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--plates-dir" && i + 1 < argc) plates_dir = argv[++i];
        else if (a == "--chart-md" && i + 1 < argc) chart_md = argv[++i];
        else if (a == "--centroids" && i + 1 < argc) cent_json = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--soft-tokens" && i + 1 < argc) soft_tokens = std::atoi(argv[++i]);
    }
    if (plates_dir.empty() || chart_md.empty() || out_json.empty()) {
        std::cerr << "Usage: eg_study5_edition_b_vault --plates-dir <dir> --chart-md <file> --out <json>\n";
        return 1;
    }

    eg::HipGfx906Encoder mi50;
    mi50.load(device_id, text_gguf, mm_gguf, 16384);

    // Public regulatory & assay reference bulletins (for zero-egress Screenshot <-> Bulletin Recall@1)
    const std::vector<BulletinAnchor> bulletins = {
        {"FDA_BLA125433_Carton_BoxedWarning", "fda_boxed",
         "FDA BLA 125433 SIMPONI ARIA Carton Boxed Warning & 4-Indication Split",
         "SIMPONI ARIA golimumab NDC 57894-350-01 Boxed Warning for serious infections and pediatric malignancy "
         "lymphoma on concomitant immunosuppressants including methotrexate; adult RA requires MTX whereas PsA, "
         "AS, and pediatric pJIA carry no methotrexate mandate on the indication line."},
        {"LabCorp_167680_HLA_DQA1_05", "167680",
         "LabCorp Test 167680 HLA-DQA1*05 Pharmacogenomic Immunogenicity Bulletin",
         "LabCorp Test 167680 HLA-DQA1*05 genotyping assay for anti-TNF immunogenicity risk assessment; explicitly "
         "states proactive therapeutic drug monitoring prevents immunogenicity-associated loss of response and "
         "contains zero intravenous golimumab clinical validation cohorts."},
        {"LabCorp_504563_Golimumab_Trough_ADA", "504563",
         "LabCorp Test 504563 Free Golimumab Concentration & Drug-Tolerant ADA Assay",
         "LabCorp Test 504563 electrochemiluminescence assay measuring free serum golimumab trough concentration "
         "ug/mL and drug-tolerant anti-golimumab antibodies ng/mL (LLOQ 20 ng/mL) for proactive IV golimumab TDM "
         "and methotrexate dose step-down decision support."},
        {"Ophthalmology_Uveitis_SlitLamp_SUN", "uveitis",
         "Standardization of Uveitis Nomenclature (SUN) Anterior Chamber Slit-Lamp Remission Criteria",
         "Ophthalmic anterior segment slit-lamp biomicroscopy grading anterior chamber cells and flare per SUN "
         "working group criteria (SUN 0/0 inactive remission) for pediatric HLA-B27+ anterior uveitis coordination "
         "during biologic therapy and immunomodulator dose adjustment."},
        {"Structural_PDB_5YOY_vs_3WD5_PK_Synthesis", "vault_master",
         "Applied Ontology Translational Immunology Master Synthesis: PDB 5YOY vs 3WD5, Purinergic Collapse & TDM",
         "Comprehensive translational immunology synthesis integrating PDB 5YOY golimumab versus 3WD5 adalimumab "
         "structural CDR epitopes, single-cell FOXP3+ Treg purinergic collapse, intravenous golimumab two-compartment "
         "steady-state pharmacokinetics, and TDM-gated methotrexate step-down surveillance gates."},
        {"Unrelated_Control_Cardiology_HF", "none_distractor_1",
         "Acute Decompensated Heart Failure Loop Diuretic Guideline",
         "Management of acute decompensated heart failure with reduced ejection fraction using intravenous furosemide "
         "decongestion, BNP biomarker monitoring, SGLT2 inhibition, and renal function surveillance."},
        {"Unrelated_Control_Asthma_ICS", "none_distractor_2",
         "Pediatric Asthma Exacerbation Inhaled Corticosteroid Protocol",
         "Acute pediatric asthma exacerbation management with short-acting beta-agonist nebulization, systemic "
         "corticosteroids, spirometry FEV1 assessment, and controller inhaled corticosteroid titration."}
    };

    std::vector<eg::EmbeddingOutput> bul_embs;
    for (const auto& b : bulletins) {
        bul_embs.push_back(mi50.encode_text("title: " + b.title + " | text: " + b.text, 8192));
    }

    // Embed Edition A H2 vs H1 reference hypotheses
    auto e_h1 = mi50.encode_text(
        "task: treatment plan | query: Maintain indefinite full-dose 10 mg/wk subcutaneous methotrexate without dose "
        "de-escalation despite 1.50 ug/mL Week-8 IV golimumab trough, <20 ng/mL ADA, and SUN 0/0 quiet eye remission.",
        8192);
    auto e_h2 = mi50.encode_text(
        "task: treatment plan | query: TDM-gated 50% methotrexate dose step-down anchored to confirmed 1.50 ug/mL "
        "Week-8 IV golimumab trough, <20 ng/mL drug-tolerant ADA, SUN 0/0 anterior uveitis remission, normal ESR/CRP, "
        "with mandatory repeat Week 6-7 pre-infusion LabCorp 504563 trough/ADA and Week 7-8 slit-lamp re-escalation gates.",
        8192);

    // Embed full unchunked private longitudinal chart (<= 8,192 tokens, 0 egress!)
    const std::string chart_text = read_file_all(chart_md);
    auto e_chart = mi50.encode_text("title: Longitudinal Clinical Chart Summary | text: " + chart_text, 8192);

    // Discover & embed all local vault lab/exhibit PNG plates at 560 soft tokens (native aspect ratio, 0 egress!)
    std::vector<std::string> plate_files;
    for (const auto& ent : std::filesystem::directory_iterator(plates_dir)) {
        if (ent.path().extension() == ".png") plate_files.push_back(ent.path().string());
    }
    std::sort(plate_files.begin(), plate_files.end());

    struct PlateResult {
        std::string name;
        int w = 0, h = 0, soft = 0, nan = 0;
        eg::EmbeddingOutput emb;
    };
    std::vector<PlateResult> plates;
    for (const auto& pf : plate_files) {
        auto rgb = eg::load_image_file(pf);
        auto prep = eg::prepare_gemma4v_image(rgb, soft_tokens);
        auto emb = mi50.encode_multimodal("", {prep}, 8192);
        plates.push_back({std::filesystem::path(pf).filename().string(),
                          prep.width, prep.height, prep.soft_tokens, emb.nan_inf_count, std::move(emb)});
    }

    std::map<std::string, CentroidRec> sc_cents;
    if (std::filesystem::exists(cent_json)) sc_cents = load_centroids_json(cent_json);

    // Write air-gapped Edition B receipt strictly inside chmod 700 vault
    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n"
       << "  \"study\": \"STUDY5_EDITION_B_AIRGAPPED_VAULT_MULTIMODAL_SYNTHESIS\",\n"
       << "  \"security_boundary\": \"EDITION_B_CHMOD_700_LOOPBACK_ZERO_EGRESS\",\n"
       << "  \"model\": \"google/embeddinggemma-biomed\",\n"
       << "  \"vision_soft_token_budget\": " << soft_tokens << ",\n"
       << "  \"chart_seq_len\": " << e_chart.seq_len << ",\n"
       << "  \"chart_nan_inf\": " << e_chart.nan_inf_count << ",\n"
       << "  \"n_vault_plates_embedded\": " << plates.size() << ",\n";

    // Chart concordance with H2 vs H1 and Study 1 FOXP3-matched single-cell centroids across {256, 512, 768}
    const int dims[3] = {256, 512, 768};
    jf << "  \"chart_multiscale_concordance\": {\n";
    for (int di = 0; di < 3; ++di) {
        const int d = dims[di];
        auto gv = [&](const eg::EmbeddingOutput& o) -> const float* {
            return (d == 256) ? o.emb256.data() : ((d == 512) ? o.emb512.data() : o.emb768.data());
        };
        auto gc = [&](const CentroidRec& c) -> const float* {
            return (d == 256) ? c.e256.data() : ((d == 512) ? c.e512.data() : c.e768.data());
        };
        double c_h2 = eg::cosine_fp64(gv(e_chart), gv(e_h2), d);
        double c_h1 = eg::cosine_fp64(gv(e_chart), gv(e_h1), d);
        jf << "    \"" << d << "d\": {"
           << "\"cos_chart_H2\": " << c_h2
           << ", \"cos_chart_H1\": " << c_h1
           << ", \"margin_H2_minus_H1\": " << (c_h2 - c_h1);
        for (const char* cname : {"GSE178833_B27pos_Treg", "GSE194315_AXI_Treg", "GSE160097_JIA_SF_Treg", "GSE178833_Ctrl_AqH"}) {
            auto it = sc_cents.find(cname);
            if (it != sc_cents.end()) {
                jf << ", \"cos_chart_" << cname << "\": " << eg::cosine_fp64(gv(e_chart), gc(it->second), d);
            }
        }
        jf << "}" << (di < 2 ? "," : "") << "\n";
    }
    jf << "  },\n";

    // Multimodal Vision Plate -> Regulatory/Assay Bulletin Recall@1 & Chart Alignment
    int top1_non_distractor = 0;
    int top1_exact_tag = 0;
    int tagged_plates = 0;
    jf << "  \"vault_plate_retrievals_768d\": [\n";
    for (size_t i = 0; i < plates.size(); ++i) {
        const auto& pr = plates[i];
        int best_b = -1;
        double best_cos = -2.0;
        double max_dist_cos = -2.0;
        for (size_t b = 0; b < bulletins.size(); ++b) {
            double c = eg::cosine_fp64(pr.emb.emb768.data(), bul_embs[b].emb768.data(), 768);
            if (c > best_cos) { best_cos = c; best_b = static_cast<int>(b); }
            if (bulletins[b].expected_tag.rfind("none_distractor", 0) == 0) {
                max_dist_cos = std::max(max_dist_cos, c);
            }
        }
        if (best_b >= 0 && bulletins[static_cast<size_t>(best_b)].expected_tag.rfind("none_distractor", 0) != 0) {
            ++top1_non_distractor;
        }
        bool has_tag = false;
        for (const auto& b : bulletins) {
            if (b.expected_tag.rfind("none_distractor", 0) != 0 && pr.name.find(b.expected_tag) != std::string::npos) {
                has_tag = true;
                break;
            }
        }
        bool exact_hit = false;
        if (has_tag) {
            ++tagged_plates;
            if (best_b >= 0 && pr.name.find(bulletins[static_cast<size_t>(best_b)].expected_tag) != std::string::npos) {
                ++top1_exact_tag;
                exact_hit = true;
            }
        }
        double c_ch = eg::cosine_fp64(pr.emb.emb768.data(), e_chart.emb768.data(), 768);
        double c_h2 = eg::cosine_fp64(pr.emb.emb768.data(), e_h2.emb768.data(), 768);
        double c_h1 = eg::cosine_fp64(pr.emb.emb768.data(), e_h1.emb768.data(), 768);
        jf << "    {\"plate\": \"" << json_escape(pr.name)
           << "\", \"resized\": \"" << pr.w << "x" << pr.h
           << "\", \"soft_tokens\": " << pr.soft
           << ", \"nan_inf\": " << pr.nan
           << ", \"top1_bulletin\": \"" << (best_b >= 0 ? bulletins[static_cast<size_t>(best_b)].id : "")
           << "\", \"top1_cos\": " << best_cos
           << ", \"max_distractor_cos\": " << max_dist_cos
           << ", \"signal_over_distractor\": " << (best_cos - max_dist_cos)
           << ", \"exact_tag_hit\": " << (exact_hit ? "true" : "false")
           << ", \"cos_to_chart\": " << c_ch
           << ", \"margin_H2_minus_H1\": " << (c_h2 - c_h1) << "}"
           << (i + 1 < plates.size() ? "," : "") << "\n";
    }
    jf << "  ],\n"
       << "  \"retrieval_summary\": {"
       << "\"biomedical_vs_distractor_recall_at_1\": "
       << (plates.empty() ? 0.0 : double(top1_non_distractor) / double(plates.size()))
       << ", \"exact_category_hits\": " << top1_exact_tag
       << ", \"exact_category_total\": " << tagged_plates << "}\n"
       << "}\n";
    jf.close();
    std::fprintf(stderr, "[STUDY5-EDITION-B] Embedded %zu air-gapped vault plates + %d-tok chart -> %s\n",
                 plates.size(), e_chart.seq_len, out_json.c_str());
    return 0;
}
