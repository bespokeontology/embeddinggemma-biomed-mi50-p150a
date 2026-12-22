# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / gfx906 HIP / Blackhole P150A C++20 TT-Metalium Build & 22-Standard ISO Audit System
# Model: google/embeddinggemma-biomed (Zero Python, Zero FP16 Activations, 4-Item Minimal-SOUP, PIE+Full RELRO+NX)

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

# Reproducible-build timestamp pin (SHA-512(Build_1) == SHA-512(Build_2)).
export SOURCE_DATE_EPOCH := 1765152000

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS := -std=c++17 -O3 -march=native -fopenmp -pthread -fPIE \
            -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
TOOL_CXXFLAGS := -std=c++17 -O3 -pthread -fPIE \
                 -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument $(PREFIX_MAP)
PIE_LD   := -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1
LDFLAGS  := $(PIE_LD) -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lz -fopenmp -pthread -lrt
NOZ_LD   := $(PIE_LD) -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/eg_tokenizer.o \
             $(BUILD)/sc_canonical_serializer.o \
             $(BUILD)/eg_cpu_fp32_encoder.o \
             $(BUILD)/hip_gfx906_fp32_encoder.o

SC1_OBJS  := $(BUILD)/eg_tokenizer.o \
             $(BUILD)/sc_canonical_serializer.o \
             $(BUILD)/hip_gfx906_fp32_encoder.o

PROD_BINS := $(BIN)/eg_inspect \
             $(BIN)/eg_gate0_metrology \
             $(BIN)/embeddinggemma_biomed_fe \
             $(BIN)/eg_study1_single_cell \
             $(BIN)/eg_studies234_multimodal \
             $(BIN)/eg_study5_edition_b_vault \
             $(BIN)/eg_edition_a1_silicon_runner \
             $(BIN)/eg_zero_pii_verifier

TOOL_BINS := $(BIN)/eg_export_hlut4_safetensors \
             $(BIN)/eg_sub_isa_verifier \
             $(BIN)/eg_edition_a1_kolmogorov_dumitrescu_remediation \
             $(BIN)/iso_evidence_verifier \
             $(BIN)/kolmogorov_dumitrescu_metrology_verifier \
             $(BIN)/iso_tensor_merkle_slhdsa \
             $(BIN)/california_statutory_verifier \
             $(BIN)/iso_conformance_pdf \
             $(BIN)/ernie55_sanitize_session \
             $(BIN)/eg_session_to_md \
             $(BIN)/iso_release_gate \
             $(BIN)/eg_code_guards_test \
             $(BIN)/eg_telemetry_png_chart \
             $(BIN)/eg_card_emitter \
             $(BIN)/eg_empirical_distribution_export \
             $(BIN)/eg_export_tokenizer_json

.PHONY: all tools p150 prep-tool audit-gfx906 california-audit iso-evidence repro-check clean

all: $(PROD_BINS) $(TOOL_BINS)

tools: $(TOOL_BINS)

p150:
	./scripts/build_p150.sh

prep-tool: $(BIN)/eg_prep_sc_dataset

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/eg_tokenizer.o: src/eg_tokenizer.cpp src/eg_tokenizer.hpp src/eg_gguf.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/sc_canonical_serializer.o: src/sc_canonical_serializer.cpp src/sc_canonical_serializer.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/eg_cpu_fp32_encoder.o: src/eg_cpu_fp32_encoder.cpp src/eg_cpu_fp32_encoder.hpp src/eg_hlut4.hpp src/eg_image.hpp src/eg_stats.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

$(BUILD)/hip_gfx906_fp32_encoder.o: src/hip_gfx906_fp32_encoder.hip src/hip_gfx906_fp32_encoder.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -I/opt/rocm/include -Isrc -c $< -o $@

$(BIN)/eg_inspect: src/eg_inspect.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD)

$(BIN)/eg_zero_pii_verifier: src/eg_zero_pii_verifier.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD)

$(BIN)/eg_prep_sc_dataset: src/eg_prep_sc_dataset.cpp $(BUILD)/eg_tokenizer.o $(BUILD)/sc_canonical_serializer.o | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/eg_tokenizer.o $(BUILD)/sc_canonical_serializer.o -o $@ $(PIE_LD) -lz -ldl -fopenmp -pthread

$(BIN)/eg_gate0_metrology: src/eg_gate0_metrology.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN)/embeddinggemma_biomed_fe: src/embeddinggemma_biomed_fe.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN)/eg_study1_single_cell: src/eg_study1_single_cell.cpp $(SC1_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(SC1_OBJS) -o $@ $(NOZ_LD)

$(BIN)/eg_studies234_multimodal: src/eg_studies234_multimodal.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN)/eg_study5_edition_b_vault: src/eg_study5_edition_b_vault.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN)/eg_edition_a1_silicon_runner: src/eg_edition_a1_silicon_runner.cpp src/eg_edition_a1_remediation.hpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(CORE_OBJS) -o $@ $(LDFLAGS)

$(BIN)/eg_export_hlut4_safetensors: tools/eg_export_hlut4_safetensors.cpp src/eg_gguf.hpp src/eg_hlut4.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -fopenmp -pthread

$(BIN)/eg_sub_isa_verifier: tools/eg_sub_isa_verifier.cpp $(BUILD)/sc_canonical_serializer.o src/eg_hlut4.hpp src/eg_stats.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< $(BUILD)/sc_canonical_serializer.o -o $@ $(PIE_LD) -pthread

$(BIN)/eg_edition_a1_kolmogorov_dumitrescu_remediation: tools/eg_edition_a1_kolmogorov_dumitrescu_remediation.cpp src/eg_edition_a1_remediation.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

$(BIN)/iso_evidence_verifier: tools/iso_evidence_verifier.cpp src/fips205_slh_dsa_sha2_256s.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

$(BIN)/kolmogorov_dumitrescu_metrology_verifier: tools/kolmogorov_dumitrescu_metrology_verifier.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/iso_tensor_merkle_slhdsa: tools/iso_tensor_merkle_slhdsa.cpp src/fips205_slh_dsa_sha2_256s.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

$(BIN)/california_statutory_verifier: tools/california_statutory_verifier.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -lz -pthread

$(BIN)/iso_conformance_pdf: tools/iso_conformance_pdf.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/ernie55_sanitize_session: tools/ernie55_sanitize_session.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_session_to_md: tools/eg_session_to_md.cpp src/eg_json.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

$(BIN)/iso_release_gate: tools/iso_release_gate.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_code_guards_test: tools/eg_code_guards_test.cpp src/eg_http_guards.hpp src/eg_stats.hpp src/eg_tokenizer.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_telemetry_png_chart: tools/eg_telemetry_png_chart.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_card_emitter: tools/eg_card_emitter.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_empirical_distribution_export: tools/eg_empirical_distribution_export.cpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) $< -o $@ $(PIE_LD) -pthread

$(BIN)/eg_export_tokenizer_json: tools/eg_export_tokenizer_json.cpp src/eg_gguf.hpp | $(BIN)
	$(CXX) $(TOOL_CXXFLAGS) -Isrc $< -o $@ $(PIE_LD) -pthread

audit-gfx906:
	@mkdir -p iso-audit-pack/receipts
	$(HIPCC) $(HIPFLAGS) -I/opt/rocm/include -Isrc -S src/hip_gfx906_fp32_encoder.hip -o $(BUILD)/hip_gfx906_audit.s
	@nonzero=$$(grep -E '\.private_segment_fixed_size:' $(BUILD)/hip_gfx906_audit.s | grep -v ': 0$$' | wc -l); \
	total=$$(grep -c '\.private_segment_fixed_size:' $(BUILD)/hip_gfx906_audit.s); \
	echo "[AUDIT-GFX906] kernels=$$total nonzero_scratch=$$nonzero"; \
	test "$$nonzero" -eq 0 && test "$$total" -ge 14
	@rm -f $(BUILD)/hip_gfx906_audit.s $(BUILD)/hip_gfx906_audit-hip-amdgcn-amd-amdhsa-gfx906.s

california-audit: $(BIN)/california_statutory_verifier
	$(BIN)/california_statutory_verifier \
	  --doc iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md \
	  --iso-receipt iso-audit-pack/receipts/iso_technical_evidence_receipt.json \
	  --dhf-zip iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-v102-ring-sanitized.zip \
	  --require-dhf-zip \
	  --json iso-audit-pack/receipts/california_statutory_conformity_receipt.json

repro-check:
	@set -e; \
	mkdir -p /dev/shm/eg_repro_a /dev/shm/eg_repro_b; \
	for t in iso_evidence_verifier kolmogorov_dumitrescu_metrology_verifier iso_conformance_pdf eg_sub_isa_verifier eg_edition_a1_kolmogorov_dumitrescu_remediation eg_code_guards_test eg_telemetry_png_chart eg_card_emitter eg_empirical_distribution_export eg_export_tokenizer_json iso_release_gate ernie55_sanitize_session eg_zero_pii_verifier; do \
	  src="tools/$$t.cpp"; extra=""; \
	  if [ "$$t" = "eg_zero_pii_verifier" ]; then src="src/$$t.cpp"; fi; \
	  if [ "$$t" = "eg_sub_isa_verifier" ]; then extra="$(BUILD)/sc_canonical_serializer.o"; fi; \
	  $(CXX) $(TOOL_CXXFLAGS) -Isrc $$src $$extra -o /dev/shm/eg_repro_a/$$t $(PIE_LD) -pthread; \
	  $(CXX) $(TOOL_CXXFLAGS) -Isrc $$src $$extra -o /dev/shm/eg_repro_b/$$t $(PIE_LD) -pthread; \
	  ha=$$(sha512sum /dev/shm/eg_repro_a/$$t | awk '{print $$1}'); \
	  hb=$$(sha512sum /dev/shm/eg_repro_b/$$t | awk '{print $$1}'); \
	  test "$$ha" = "$$hb"; \
	  echo "[REPRO-CHECK PASS] $$t SHA512(Build_A)==SHA512(Build_B)=$$ha"; \
	done; \
	rm -rf /dev/shm/eg_repro_a /dev/shm/eg_repro_b

iso-evidence: all audit-gfx906 repro-check
	@mkdir -p iso-audit-pack/receipts iso-audit-pack/artifacts iso-audit-pack/dhf
	$(BIN)/eg_code_guards_test --json iso-audit-pack/receipts/eg_code_guards_receipt.json
	$(BIN)/eg_edition_a1_kolmogorov_dumitrescu_remediation --json iso-audit-pack/receipts/edition_a1_remediation_gates_receipt.json
	$(BIN)/eg_empirical_distribution_export \
	  --gate0 receipts/gate0_iso5725_metrology.json \
	  --study2 edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json \
	  --standalone edition_a_public/p150a_standalone_l1_sram_study2_receipt.json \
	  --out receipts/real_empirical_distribution.json
	$(BIN)/eg_sub_isa_verifier \
	  --safetensors $${ST_PATH:-/dev/shm/eg_hf_stage/embeddinggemma-biomed-wht128-hlut4-q8.safetensors} \
	  --gate0 receipts/gate0_iso5725_metrology.json \
	  --hip-src src/hip_gfx906_fp32_encoder.hip \
	  --json iso-audit-pack/receipts/sub_isa_invariant_receipt.json
	$(BIN)/kolmogorov_dumitrescu_metrology_verifier \
	  --binding-file receipts/gate0_iso5725_metrology.json \
	  --real-empirical receipts/real_empirical_distribution.json \
	  --sub-isa-receipt iso-audit-pack/receipts/sub_isa_invariant_receipt.json \
	  --json iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json
	$(BIN)/iso_conformance_pdf --pages 4 --out iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf
	$(BIN)/eg_telemetry_png_chart \
	  --ring-json iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json \
	  --out iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png
	$(BIN)/california_statutory_verifier --verify-sb942 \
	  iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg \
	  > iso-audit-pack/receipts/sb942_offline_verify_receipt.json
	$(BIN)/iso_tensor_merkle_slhdsa \
	  --dataset embeddinggemma_biomed_wht128_hlut4_q8=$${ST_PATH:-/dev/shm/eg_hf_stage/embeddinggemma-biomed-wht128-hlut4-q8.safetensors} \
	  --dataset canonical_genes=$${CANON_PATH:-/dev/shm/eg_hf_stage/canonical_genes.tsv} \
	  --dataset wht128_hlut4_pack_manifest=$${META_MANIFEST_PATH:-/dev/shm/eg_hf_stage/meta/wht128_hlut4_pack_manifest.json} \
	  --fault-inject wht128_hlut4_1bit=$${ST_PATH:-/dev/shm/eg_hf_stage/embeddinggemma-biomed-wht128-hlut4-q8.safetensors} \
	  --json iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json \
	  --slhdsa-out iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json.slhdsa
	$(BIN)/iso_evidence_verifier \
	  --elf $(BIN)/embeddinggemma_biomed_fe \
	  --elf $(BIN)/p150_embeddinggemma_l1 \
	  --elf $(BIN)/eg_gate0_metrology \
	  --elf $(BIN)/eg_study1_single_cell \
	  --elf $(BIN)/eg_studies234_multimodal \
	  --elf $(BIN)/eg_study5_edition_b_vault \
	  --elf $(BIN)/eg_edition_a1_silicon_runner \
	  --elf $(BIN)/eg_zero_pii_verifier \
	  --elf $(BIN)/eg_export_hlut4_safetensors \
	  --elf $(BIN)/eg_sub_isa_verifier \
	  --elf $(BIN)/eg_edition_a1_kolmogorov_dumitrescu_remediation \
	  --elf $(BIN)/iso_evidence_verifier \
	  --elf $(BIN)/kolmogorov_dumitrescu_metrology_verifier \
	  --elf $(BIN)/iso_tensor_merkle_slhdsa \
	  --elf $(BIN)/california_statutory_verifier \
	  --elf $(BIN)/iso_conformance_pdf \
	  --elf $(BIN)/ernie55_sanitize_session \
	  --elf $(BIN)/eg_session_to_md \
	  --elf $(BIN)/iso_release_gate \
	  --elf $(BIN)/eg_code_guards_test \
	  --elf $(BIN)/eg_telemetry_png_chart \
	  --elf $(BIN)/eg_card_emitter \
	  --elf $(BIN)/eg_empirical_distribution_export \
	  --elf $(BIN)/eg_export_tokenizer_json \
	  --ssh-conf iso-audit-pack/ssh/99-pq-only.conf \
	  --sbom iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json \
	  --json iso-audit-pack/receipts/iso_technical_evidence_receipt.json
	$(MAKE) california-audit
	$(BIN)/iso_evidence_verifier \
	  --elf $(BIN)/embeddinggemma_biomed_fe \
	  --elf $(BIN)/p150_embeddinggemma_l1 \
	  --elf $(BIN)/eg_gate0_metrology \
	  --elf $(BIN)/eg_study1_single_cell \
	  --elf $(BIN)/eg_studies234_multimodal \
	  --elf $(BIN)/eg_study5_edition_b_vault \
	  --elf $(BIN)/eg_edition_a1_silicon_runner \
	  --elf $(BIN)/eg_zero_pii_verifier \
	  --elf $(BIN)/eg_export_hlut4_safetensors \
	  --elf $(BIN)/eg_sub_isa_verifier \
	  --elf $(BIN)/eg_edition_a1_kolmogorov_dumitrescu_remediation \
	  --elf $(BIN)/iso_evidence_verifier \
	  --elf $(BIN)/kolmogorov_dumitrescu_metrology_verifier \
	  --elf $(BIN)/iso_tensor_merkle_slhdsa \
	  --elf $(BIN)/california_statutory_verifier \
	  --elf $(BIN)/iso_conformance_pdf \
	  --elf $(BIN)/ernie55_sanitize_session \
	  --elf $(BIN)/eg_session_to_md \
	  --elf $(BIN)/iso_release_gate \
	  --elf $(BIN)/eg_code_guards_test \
	  --elf $(BIN)/eg_telemetry_png_chart \
	  --elf $(BIN)/eg_card_emitter \
	  --elf $(BIN)/eg_empirical_distribution_export \
	  --elf $(BIN)/eg_export_tokenizer_json \
	  --hash-file iso-audit-pack/SOA_ISO27001_42001_IEC62304.md \
	  --hash-file iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md \
	  --hash-file iso-audit-pack/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	  --hash-file iso-audit-pack/V102_TP3_RING_ISO_AUDIT_REPORT.md \
	  --hash-file iso-audit-pack/ssh/99-pq-only.conf \
	  --hash-file iso-audit-pack/systemd/bespoke-zero-egress.service \
	  --hash-file iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf \
	  --hash-file iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png \
	  --hash-file iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-sanitized.zip \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-replay.md \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-manifest.json \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-v102-ring-sanitized.zip \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-v102-ring-replay.md \
	  --hash-file iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-v102-ring-manifest.json \
	  --hash-file iso-audit-pack/dhf/eg_8accel_1p18B_live_console_sanitized.log \
	  --hash-file iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json \
	  --hash-file iso-audit-pack/receipts/sub_isa_invariant_receipt.json \
	  --hash-file iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json \
	  --hash-file iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json \
	  --hash-file iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json.slhdsa \
	  --hash-file iso-audit-pack/receipts/california_statutory_conformity_receipt.json \
	  --hash-file iso-audit-pack/receipts/sb942_offline_verify_receipt.json \
	  --hash-file iso-audit-pack/receipts/eg_code_guards_receipt.json \
	  --hash-file iso-audit-pack/receipts/edition_a1_remediation_gates_receipt.json \
	  --hash-file iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json \
	  --hash-file receipts/gate0_iso5725_metrology.json \
	  --hash-file receipts/real_empirical_distribution.json \
	  --hash-file receipts/fe_8058_ca_statutory_live_check.json \
	  --hash-file edition_a_public/study1_single_cell_225113_audit.json \
	  --hash-file edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json \
	  --hash-file edition_a_public/p150a_standalone_l1_sram_study2_receipt.json \
	  --hash-file edition_a_public/study3_crossmodal_triangulation.json \
	  --hash-file edition_a_public/study4_cellgemma_counterfactual_audit.json \
	  --hash-file edition_a_public/pk_clearance_sensitivity_week16.json \
	  --hash-file edition_a_public/edition_a1_hlut4_tail_parity_p150a_vs_mi50.json \
	  --hash-file edition_a_public/edition_a1_study1_depth_batch_npm1_audit.json \
	  --hash-file edition_a_public/edition_a1_study2_all_framings_and_ortho_k8.json \
	  --hash-file edition_a_public/edition_a1_study3_whitened_768d.json \
	  --hash-file edition_a_public/edition_a1_study4_onmanifold_and_pk4gate.json \
	  --hash-file edition_a_public/edition_a_csw_synthesis.md \
	  --hash-file edition_a_public/edition_a1_round2_closure_report.md \
	  --hash-file edition_a_public/edition_a1_round2_readjudication.md \
	  --hash-file edition_a_public/csw_upload_manifest.json \
	  --hash-file docs/embeddinggemma_biomed_kolmogorov_matryoshka_study_monograph.pdf \
	  --hash-file docs/embeddinggemma_biomed_edition_a1_csw_adversarial_peer_review_dossier.pdf \
	  --hash-file docs/embeddinggemma_biomed_edition_a1_round2_closure_and_readjudication_dossier.pdf \
	  --hash-file GEMINI.md \
	  --ssh-conf iso-audit-pack/ssh/99-pq-only.conf \
	  --sbom iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json \
	  --json iso-audit-pack/receipts/iso_technical_evidence_receipt.json \
	  --sha512sums iso-audit-pack/receipts/SHA512SUMS.txt \
	  --slhdsa-out iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa
	$(BIN)/iso_evidence_verifier --verify-slhdsa \
	  iso-audit-pack/receipts/SHA512SUMS.txt \
	  iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa

verify-slhdsa-negative:
	@set -e; \
	cp iso-audit-pack/receipts/SHA512SUMS.txt /dev/shm/eg_sums_tamper.txt; \
	printf 'X' >> /dev/shm/eg_sums_tamper.txt; \
	if $(BIN)/iso_evidence_verifier --verify-slhdsa /dev/shm/eg_sums_tamper.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa >/dev/null 2>&1; then \
	  echo "[NEGATIVE-FAIL] tampered SHA512SUMS accepted"; exit 1; \
	else echo "[NEGATIVE-PASS] 1-byte tampered SHA512SUMS rejected"; fi; \
	rm -f /dev/shm/eg_sums_tamper.txt

clean:
	rm -rf $(BUILD)/*.o
