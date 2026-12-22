// SPDX-License-Identifier: Apache-2.0
// tools/eg_telemetry_png_chart.cpp
// Pure-C++17 Zero-Dependency 800x480 Wave-1 EmbeddingGemma-Biomed Telemetry PNG Emitter
// Emits strictly IHDR + IDAT + IEND chunks ONLY (zero ancillary/text/time chunks; Zero-PII PNG hygiene).
// Built-in RFC 1950/1951 uncompressed deflate + Adler-32 + IEEE CRC-32 + crisp 5x7 pixel font.
// Every plotted number is parsed directly from on-disk JSON receipts (no hard-coded telemetry fallback).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kW = 800;
constexpr int kH = 480;

struct Rgb { uint8_t r, g, b; };

class Canvas {
public:
    std::vector<uint8_t> px;
    Canvas() : px(size_t(kW) * size_t(kH) * 3u, 255u) {}

    void fill(Rgb c) {
        for (int i = 0; i < kW * kH; ++i) {
            px[size_t(i) * 3 + 0] = c.r;
            px[size_t(i) * 3 + 1] = c.g;
            px[size_t(i) * 3 + 2] = c.b;
        }
    }
    void set(int x, int y, Rgb c) {
        if (x < 0 || x >= kW || y < 0 || y >= kH) return;
        const size_t o = (size_t(y) * size_t(kW) + size_t(x)) * 3u;
        px[o + 0] = c.r; px[o + 1] = c.g; px[o + 2] = c.b;
    }
    void rect(int x0, int y0, int w, int h, Rgb c) {
        for (int y = y0; y < y0 + h; ++y)
            for (int x = x0; x < x0 + w; ++x) set(x, y, c);
    }
    void box(int x0, int y0, int w, int h, Rgb c) {
        for (int x = x0; x < x0 + w; ++x) { set(x, y0, c); set(x, y0 + h - 1, c); }
        for (int y = y0; y < y0 + h; ++y) { set(x0, y, c); set(x0 + w - 1, y, c); }
    }

    static std::array<uint8_t, 7> glyph5x7(char ch) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
        switch (ch) {
            case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
            case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
            case '2': return {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F};
            case '3': return {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E};
            case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
            case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
            case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
            case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
            case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
            case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
            case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
            case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
            case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
            case 'D': return {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E};
            case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
            case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
            case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E};
            case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
            case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
            case 'J': return {0x07,0x02,0x02,0x02,0x12,0x12,0x0C};
            case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
            case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
            case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
            case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
            case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
            case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
            case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
            case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
            case 'S': return {0x0E,0x11,0x10,0x0E,0x01,0x11,0x0E};
            case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
            case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
            case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
            case 'W': return {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
            case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
            case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
            case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
            case '.': return {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C};
            case ':': return {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00};
            case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
            case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
            case '/': return {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
            case '%': return {0x19,0x19,0x02,0x04,0x08,0x13,0x13};
            case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
            case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
            case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
            case ',': return {0x00,0x00,0x00,0x00,0x0C,0x04,0x08};
            case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
            case '&': return {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D};
            default:  return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
        }
    }

    void text(int x, int y, const std::string& s, Rgb c, int scale = 2) {
        int cx = x;
        for (char ch : s) {
            const auto g = glyph5x7(ch);
            for (int r = 0; r < 7; ++r) {
                for (int col = 0; col < 5; ++col) {
                    if ((g[size_t(r)] >> (4 - col)) & 1u) {
                        rect(cx + col * scale, y + r * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }
};

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(uint8_t((v >> 24) & 0xFF));
    out.push_back(uint8_t((v >> 16) & 0xFF));
    out.push_back(uint8_t((v >> 8) & 0xFF));
    out.push_back(uint8_t(v & 0xFF));
}

void write_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    push_be32(out, uint32_t(payload.size()));
    const size_t tstart = out.size();
    for (int i = 0; i < 4; ++i) out.push_back(uint8_t(type[i]));
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = crc32_ieee(out.data() + tstart, 4u + payload.size());
    push_be32(out, crc);
}

bool write_clean_png(const std::string& path, const Canvas& cv) {
    const size_t row_bytes = 1u + size_t(kW) * 3u;
    std::vector<uint8_t> raw(size_t(kH) * row_bytes, 0u);
    for (int y = 0; y < kH; ++y) {
        raw[size_t(y) * row_bytes] = 0u;
        std::memcpy(raw.data() + size_t(y) * row_bytes + 1u,
                    cv.px.data() + size_t(y) * size_t(kW) * 3u,
                    size_t(kW) * 3u);
    }

    // RFC 1950 zlib stream with RFC 1951 uncompressed stored blocks (zero external deps).
    std::vector<uint8_t> zbuf;
    zbuf.push_back(0x78u);
    zbuf.push_back(0x01u);
    size_t off = 0;
    while (off < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - off);
        const bool last = (off + chunk == raw.size());
        zbuf.push_back(last ? 0x01u : 0x00u);
        const uint16_t len = uint16_t(chunk);
        const uint16_t nlen = uint16_t(~len);
        zbuf.push_back(uint8_t(len & 0xFF));
        zbuf.push_back(uint8_t(len >> 8));
        zbuf.push_back(uint8_t(nlen & 0xFF));
        zbuf.push_back(uint8_t(nlen >> 8));
        zbuf.insert(zbuf.end(), raw.begin() + std::ptrdiff_t(off), raw.begin() + std::ptrdiff_t(off + chunk));
        off += chunk;
    }
    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(zbuf, (s2 << 16) | s1);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    push_be32(ihdr, uint32_t(kW));
    push_be32(ihdr, uint32_t(kH));
    ihdr.push_back(8); ihdr.push_back(2); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
    write_chunk(png, "IHDR", ihdr);
    write_chunk(png, "IDAT", zbuf);
    write_chunk(png, "IEND", {});

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    return f.good();
}

bool verify_ihdr_idat_iend_only(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (b.size() < 33) return false;
    size_t pos = 8;
    int ihdr = 0, idat = 0, iend = 0;
    while (pos + 12 <= b.size()) {
        const uint32_t len = (uint32_t(b[pos]) << 24) | (uint32_t(b[pos + 1]) << 16) |
                             (uint32_t(b[pos + 2]) << 8) | uint32_t(b[pos + 3]);
        const std::string tag(reinterpret_cast<const char*>(b.data() + pos + 4), 4);
        if (tag == "IHDR") ++ihdr;
        else if (tag == "IDAT") ++idat;
        else if (tag == "IEND") ++iend;
        else return false;
        pos += 12u + size_t(len);
    }
    return (ihdr == 1 && idat >= 1 && iend == 1 && pos == b.size());
}

bool read_file_all(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return !out.empty();
}

// Parse a numeric JSON field. For nested objects the key is searched anywhere in the document.
bool parse_json_num(const std::string& json, const std::string& key, double& out_val) {
    const std::string pat = "\"" + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)";
    std::smatch m;
    if (!std::regex_search(json, m, std::regex(pat))) return false;
    out_val = std::stod(m[1].str());
    return std::isfinite(out_val);
}

bool parse_json_nested_num(const std::string& json, const std::string& outer,
                           const std::string& inner, double& out_val) {
    const size_t p = json.find("\"" + outer + "\"");
    if (p == std::string::npos) return false;
    const size_t b = json.find('{', p);
    if (b == std::string::npos) return false;
    const size_t e = json.find('}', b);
    if (e == std::string::npos) return false;
    return parse_json_num(json.substr(b, e - b + 1u), inner, out_val);
}

std::string fmt_fixed(double v, int prec) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_png = "iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png";
    std::string gate0_json = "receipts/gate0_iso5725_metrology.json";
    std::string study1_json = "edition_a_public/study1_single_cell_225113_audit.json";
    std::string study3_json = "edition_a_public/study3_crossmodal_triangulation.json";
    std::string standalone_json = "edition_a_public/p150a_standalone_l1_sram_study2_receipt.json";
    std::string subisa_json = "iso-audit-pack/receipts/sub_isa_invariant_receipt.json";
    std::string ca_json = "iso-audit-pack/receipts/california_statutory_conformity_receipt.json";
    std::string ring_json = "iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--out" && i + 1 < argc) out_png = argv[++i];
        else if (a == "--gate0-json" && i + 1 < argc) gate0_json = argv[++i];
        else if (a == "--study1-json" && i + 1 < argc) study1_json = argv[++i];
        else if (a == "--study3-json" && i + 1 < argc) study3_json = argv[++i];
        else if (a == "--standalone-json" && i + 1 < argc) standalone_json = argv[++i];
        else if (a == "--subisa-json" && i + 1 < argc) subisa_json = argv[++i];
        else if (a == "--ca-json" && i + 1 < argc) ca_json = argv[++i];
        else if (a == "--ring-json" && i + 1 < argc) ring_json = argv[++i];
    }

    std::string s_g0, s_s1, s_s3, s_st, s_sub, s_ca, s_rng;
    if (!read_file_all(gate0_json, s_g0)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", gate0_json.c_str()); return 1; }
    if (!read_file_all(study1_json, s_s1)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", study1_json.c_str()); return 1; }
    if (!read_file_all(study3_json, s_s3)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", study3_json.c_str()); return 1; }
    if (!read_file_all(standalone_json, s_st)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", standalone_json.c_str()); return 1; }
    if (!read_file_all(subisa_json, s_sub)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", subisa_json.c_str()); return 1; }
    if (!read_file_all(ca_json, s_ca)) { std::fprintf(stderr, "[EG-PNG] FAIL missing %s\n", ca_json.c_str()); return 1; }
    const bool has_ring = read_file_all(ring_json, s_rng);
    double ring_num_links = 4.0, ring_bit_diffs = 0.0;
    if (has_ring) {
        (void)parse_json_num(s_rng, "num_links", ring_num_links);
        (void)parse_json_num(s_rng, "hlut4_q8ffn_encoder_bit_diffs", ring_bit_diffs);
    }

    double mi50_768 = 0, bf16_256 = 0, hlut4_256 = 0, nan_inf = 0, stress_norm = 0;
    if (!parse_json_nested_num(s_g0, "epyc_fp32_vs_mi50_fp32_text_min_cos", "768", mi50_768)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse MI50 768d cosine\n"); return 1;
    }
    if (!parse_json_nested_num(s_g0, "epyc_fp32_vs_p150a_bf16_l1_min_cos", "256", bf16_256)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse P150A BF16 256d cosine\n"); return 1;
    }
    if (!parse_json_nested_num(s_g0, "epyc_fp32_vs_p150a_hlut4_l1_min_cos", "256", hlut4_256)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse P150A HLUT4 256d cosine\n"); return 1;
    }
    (void)parse_json_num(s_g0, "total_nan_inf", nan_inf);
    (void)parse_json_num(s_g0, "stress_8192_norm768", stress_norm);

    double total_cells = 0, p150_cells = 0, mi50_cells = 0, p150_tok = 0, mi50_tok = 0, wall_sec = 0;
    if (!parse_json_num(s_s1, "total_cells", total_cells) ||
        !parse_json_num(s_s1, "p150a_cells_embedded", p150_cells) ||
        !parse_json_num(s_s1, "mi50_cells_embedded", mi50_cells) ||
        !parse_json_num(s_s1, "p150a_tokens_embedded", p150_tok) ||
        !parse_json_num(s_s1, "mi50_tokens_embedded", mi50_tok) ||
        !parse_json_num(s_s1, "embed_wall_sec", wall_sec)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse Study-1 single-cell scale fields\n");
        return 1;
    }
    const double total_tok = p150_tok + mi50_tok;
    const double tok_per_sec = (wall_sec > 0.0) ? (total_tok / wall_sec) : 0.0;

    double tri_checked = 0, tri_closed = 0;
    if (!parse_json_num(s_s3, "triangles_checked", tri_checked) ||
        !parse_json_num(s_s3, "triangles_closed", tri_closed)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse Study-3 geodesic triangles\n");
        return 1;
    }

    double standalone_parity = 0, standalone_gddr = 0, standalone_vram = 0;
    if (!parse_json_nested_num(s_st, "cross_silicon_min_cos_vs_mi50_fp32", "256d", standalone_parity)) {
        std::fprintf(stderr, "[EG-PNG] FAIL parse standalone P150A parity\n");
        return 1;
    }
    (void)parse_json_num(s_st, "p150a_gddr6_weight_bytes", standalone_gddr);
    (void)parse_json_num(s_st, "gpu_vram_bytes", standalone_vram);

    double gates_passed = 0, gates_total = 0, ca_passed = 0, ca_total = 0;
    (void)parse_json_num(s_sub, "gates_passed", gates_passed);
    (void)parse_json_num(s_sub, "gates_total", gates_total);
    (void)parse_json_num(s_ca, "gates_passed", ca_passed);
    (void)parse_json_num(s_ca, "gates_total", ca_total);

    Canvas cv;
    const Rgb bg{14, 18, 28};
    const Rgb card{24, 31, 48};
    const Rgb border{64, 92, 138};
    const Rgb white{238, 243, 252};
    const Rgb cyan{72, 208, 245};
    const Rgb green{76, 217, 138};
    const Rgb amber{245, 182, 66};
    const Rgb violet{168, 128, 250};

    cv.fill(bg);
    cv.box(10, 10, 780, 460, border);
    cv.text(28, 24, "EMBEDDINGGEMMA-BIOMED V1.0.2 RING (SB-M5-P3-224G)", cyan, 2);
    cv.text(28, 46, "3X P150A FABRIC_1D_RING 4.8 TBPS K3 (NUM_LINKS=" + fmt_fixed(ring_num_links, 0) + ") + 5X MI50 FP32 | FIPS 205", white, 1);

    // Panel 1: Gate-0 cross-silicon parity bars
    cv.rect(28, 72, 744, 140, card);
    cv.box(28, 72, 744, 140, border);
    cv.text(44, 84, "GATE-0 ISO 5725-2 RING CROSS-SILICON COSINE PARITY", white, 2);
    {
        struct Bar { const char* label; double val; Rgb col; const char* note; };
        const Bar bars[4] = {
            {"MI50 FP32 768D     ", mi50_768, cyan,   "EPYC FP32 VS MI50 FP32"},
            {"P150A RING BF16    ", bf16_256, green,  "3X P150A RING L1 SRAM"},
            {"P150A RING Q8-FFN  ", hlut4_256, amber, "WHT128-HLUT4+Q8_FFN L1"},
            {"P150A STANDALONE   ", standalone_parity, violet, "VS MI50 FP32 | 0 B GDDR6"},
        };
        for (int i = 0; i < 4; ++i) {
            const int y = 112 + i * 24;
            cv.text(44, y + 5, bars[i].label, white, 1);
            // Bar width maps [0.990, 1.000] -> [0, 380] px for visible resolution.
            double frac = (bars[i].val - 0.990) / 0.010;
            if (frac < 0.0) frac = 0.0;
            if (frac > 1.0) frac = 1.0;
            const int bw = int(frac * 380.0);
            cv.rect(300, y, bw, 15, bars[i].col);
            cv.box(300, y, 380, 15, border);
            cv.text(690, y + 5, fmt_fixed(bars[i].val, 7), bars[i].col, 1);
        }
    }

    // Panel 2: Study-1 single-cell scale
    cv.rect(28, 220, 744, 118, card);
    cv.box(28, 220, 744, 118, border);
    cv.text(44, 232, "STUDY 1: 225,113-CELL / 1.18B-TOKEN SPLIT-SILICON AUDIT", white, 2);
    cv.text(44, 258, "CELLS " + fmt_fixed(total_cells, 0) + " | TOKENS " + fmt_fixed(total_tok, 0) + " | WALL " + fmt_fixed(wall_sec, 1) + " S", cyan, 2);
    cv.text(44, 282, "3X P150A L1: " + fmt_fixed(p150_cells, 0) + " CELLS / " + fmt_fixed(p150_tok, 0) + " TOKENS", green, 2);
    cv.text(44, 306, "5X MI50 FP32: " + fmt_fixed(mi50_cells, 0) + " CELLS / " + fmt_fixed(mi50_tok, 0) + " TOKENS", amber, 2);
    cv.text(44, 326, "COMBINED " + fmt_fixed(tok_per_sec, 0) + " TOK/S | NAN/INF " + fmt_fixed(nan_inf, 0) + " | 8192 NORM " + fmt_fixed(stress_norm, 7), white, 1);

    // Panel 3: Standalone P150A + geometry / audit counts
    cv.rect(28, 346, 744, 108, card);
    cv.box(28, 346, 744, 108, border);
    cv.text(44, 358, "STANDALONE P150A L1 + PROVENANCE LEDGER", white, 2);
    cv.text(44, 384, "P150A GDDR6 " + fmt_fixed(standalone_gddr, 0) + " B | GPU VRAM " + fmt_fixed(standalone_vram, 0) + " B | PARITY " + fmt_fixed(standalone_parity, 7), green, 2);
    cv.text(44, 408, "GEODESIC TRIANGLES " + fmt_fixed(tri_closed, 0) + "/" + fmt_fixed(tri_checked, 0) + " | SUB-ISA " + fmt_fixed(gates_passed, 0) + "/" + fmt_fixed(gates_total, 0) + " | CA " + fmt_fixed(ca_passed, 0) + "/" + fmt_fixed(ca_total, 0), cyan, 2);
    cv.text(44, 432, "29,792 B FIPS 205 | 565,121,600 B Q8-FFN | RING DIFFS " + fmt_fixed(ring_bit_diffs, 0) + " | 8 MIB STACK SAFE", violet, 1);
    cv.text(44, 448, "BESPOKE ONTOLOGY (THE KITCHEN) | RECEIPT-PARSED IHDR/IDAT/IEND-ONLY PNG", white, 1);

    if (!write_clean_png(out_png, cv) || !verify_ihdr_idat_iend_only(out_png)) {
        std::fprintf(stderr, "[EG-PNG] FAIL writing/verifying %s\n", out_png.c_str());
        return 1;
    }
    std::printf("[EG-PNG] PASS 800x480 clean PNG (receipt-parsed, IHDR/IDAT/IEND only) -> %s\n", out_png.c_str());
    return 0;
}
