# LaMa Kernel Build — Lean → Slang → CPU / SPIR-V cross-compilation
#
# Pipeline:
#   1. `lake exe emit_shaders` (Lean 4) emits .slang source.
#   2. `slangc -target cpp`   produces CPU-testable C++.
#   3. `slangc -target spirv` produces .spv for Vulkan.
#
# Prerequisite: Slang toolchain at ../TOOL_cloth_dynamics/bin/.slang/

REPO_ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SLANG_DIR  := $(REPO_ROOT)/../TOOL_cloth_dynamics/bin/.slang
SLANGC     := $(SLANG_DIR)/bin/slangc
LEAN_DIR   := $(REPO_ROOT)/lean
BUILD      := $(REPO_ROOT)/build

CXX        ?= clang++
CXXFLAGS   ?= -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter

KERNELS    := lama_maskblend

.PHONY: all test spirv lean-setup clean

all: test spirv

# ---- Step 1: Lean → .slang emission --------------------------------

lean-setup:
	@cd $(LEAN_DIR) && lake update >/dev/null 2>&1 || true

$(BUILD)/%.slang: lean-setup
	@mkdir -p $(BUILD)
	cd $(LEAN_DIR) && lake exe emit_shaders $(BUILD) >/dev/null

# ---- Step 2a: CPU validation path (-target cpp) ---------------------

test: $(BUILD)/lama_kernel_test
	@echo "=== CPU validation harness ==="
	$(BUILD)/lama_kernel_test

$(BUILD)/%_emit.cpp: $(BUILD)/%.slang
	$(SLANGC) -target cpp -stage compute -entry main -o $@ $<

$(BUILD)/lama_kernel_test: $(REPO_ROOT)/tests/lama_kernel_test.cpp \
                           $(BUILD)/lama_maskblend_emit.cpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD) -I$(SLANG_DIR)/include -o $@ $<

# ---- Step 2b: Vulkan GPU path (-target spirv) -----------------------

spirv: $(BUILD)/lama_maskblend.spv
	@echo "=== SPIR-V module ready ==="
	@ls -l $^

$(BUILD)/%.spv: $(BUILD)/%.slang
	@mkdir -p $(BUILD)
	$(SLANGC) -target spirv -stage compute -entry main -o $@ $<

# ---- Utilities ------------------------------------------------------

clean:
	rm -rf $(BUILD)
