# LaMa / TinyGrad Micro-Op Formalization Context

## Current State (2026-05-21 13:55 UTC)

### Completed Today

- [x] **Cleanup** — Removed 3,764 macOS resource fork files (`._*`, `.DS_Store`, etc.) from repo
- [x] **Lean dependency fix** — LeanSlang package re-cloned after git safe.directory issue
- [x] **Lean toolchain upgrade** — `leanprover/lean4:v4.29.1` → `nightly-2026-05-21` (v4.31.0)
- [x] **Missing FFI symbols fixed** — 13 custom `@[extern]` functions in `TinyGrad.UOps.lean` (`lean_float_to_int`, `lean_int_to_float`, `lean_float_log2`, `lean_float_sin`, `lean_float_sqrt`, `lean_float_trunc`, `lean_float_floor`, `lean_float_pow`, `lean_int_xor`, `lean_int_and`, `lean_int_or`, `lean_int_shl`, `lean_int_shr`) have C stubs in `kernel/lean/c/tinygrad_stubs.c` linked into `emit_shaders` via `lakefile.lean`
- [x] **Slang toolchain replaced** — macOS arm64 `slangc` → Windows x64 `slangc` v2026.8.1 from shader-slang releases
- [x] **`lake build`** — passes 11 jobs (LeanSlang + LamaKernel + TinyGrad.UOps)
- [x] **`lake exe emit_shaders`** — emits `lama_maskblend.slang` and `lama_conv2d.slang` to `kernel/build/`
- [x] **`slangc -target cpp`** — generates `lama_maskblend_emit.cpp`, `lama_conv2d_emit.cpp`
- [x] **`slangc -target spirv`** — generates `lama_maskblend.spv`, `lama_conv2d.spv`
- [x] **CPU test harness** — `lama_kernel_test.exe` built and passes (`lama_maskblend: PASS`)
- [x] **UOp taxonomy** — `TinyGrad/UOps.lean` has 107 constructors covering all tinygrad ops

### In Progress

- [ ] LaMa model architecture in tinygrad (FFC U-Net, ~30M params)
- [ ] `big-lama.safetensors` loader and weight injection
- [ ] UOp graph capture from tinygrad scheduler (full forward pass)
- [ ] UOp → Lean 4 bridge (serializer from tinygrad runtime to Lean constructors)
- [ ] Per-kernel correctness proofs (`native_decide` for fixed inputs)

### Remaining (Research-Scale)

- [ ] Complete LaMa kernel suite (~50–100 kernels vs. current 2)
- [ ] Symbolic equivalence checking between tinygrad and Slang outputs
- [ ] Tensor-level scheduler proofs connected to micro-op semantics
- [ ] Verified lowering pipeline: safetensors → tinygrad → UOp graph → Lean → Slang → SPIR-V

### Files

| File | Description |
|------|-------------|
| `kernel/lean/TinyGrad/UOps.lean` | Auto-generated formalized ops library (1,762 lines, 107 constructors) |
| `kernel/gen_uop_formalization.py` | Generator script — reads tinygrad source, emits Lean |
| `kernel/lean/c/tinygrad_stubs.c` | C FFI stubs for missing Lean runtime symbols |
| `kernel/lean/lakefile.lean` | Lean package config — links stubs into emit_shaders |
| `kernel/lean/EmitShaders.lean` | Shader emission entry point |
| `kernel/lean/LamaKernel/MaskBlend.lean` | Hand-written mask-blend kernel |
| `kernel/lean/LamaKernel/Conv2d.lean` | Hand-written conv2d kernel |
| `kernel/build/lama_maskblend.slang` | Emitted Slang source |
| `kernel/build/lama_maskblend.spv` | SPIR-V binary (GPU-ready) |
| `kernel/build/lama_maskblend_emit.cpp` | C++ CPU emit |
| `kernel/tests/lama_kernel_test.cpp` | CPU validation harness |

### Commands

```bash
# Lean build
cd D:/incoming/lama/kernel/lean
lake build

# Emit shaders
cd D:/incoming/lama/kernel/lean
lake exe emit_shaders ../build

# Slang cross-compile
cd D:/incoming/lama/kernel
../TOOL_cloth_dynamics/bin/.slang/bin/slangc.exe -target cpp -stage compute -entry main -o build/lama_maskblend_emit.cpp build/lama_maskblend.slang
../TOOL_cloth_dynamics/bin/.slang/bin/slangc.exe -target spirv -stage compute -entry main -o build/lama_maskblend.spv build/lama_maskblend.slang

# CPU test
clang++ -std=c++17 -O2 -Ibuild -I../TOOL_cloth_dynamics/bin/.slang/include -o build/lama_kernel_test tests/lama_kernel_test.cpp
build/lama_kernel_test
```

## Architecture

```
tinygrad/uop/__init__.py  →  gen_uop_formalization.py  →  lean/TinyGrad/UOps.lean
        (Python source)            (parser + emitter)            (Lean 4 verified taxonomy)

lean/TinyGrad/UOps.lean  +  LamaKernel/*.lean  →  lake exe emit_shaders  →  build/*.slang
                                                    ↓
                                            slangc -target {cpp,spirv}
                                                    ↓
                                            {*_emit.cpp, *.spv}
```

## Environment Notes

- **Lean toolchain**: `leanprover/lean4:nightly-2026-05-21` (v4.31.0) — required for missing float/int runtime primitives
- **Slang**: v2026.8.1 Windows x64 in `TOOL_cloth_dynamics/bin/.slang/`
- **Windows C compiler**: `clang` from llvm-mingw (scoop)
- **Python**: `uv`-managed venv at `.venv-fresh/` (system Python 3.14.4). Original `.venv311/` is broken (macOS symlink artifacts + `PYTHONHOME` pointing to corrupted cpython-3.11)

## Milestones

| Milestone | Scope | Estimate |
|-----------|-------|----------|
| M0 | tinygrad UOp capture proof-of-concept (small model) | Hours |
| M1 | LaMa architecture definition in tinygrad | Days |
| M2 | UOp → Lean bridge | 1–2 weeks |
| M3 | Full kernel suite in Lean → Slang | Weeks |
| M4 | End-to-end verified pipeline | Months |

## Immediate Next Step

Decide which milestone to target. M0 is executable today (UOp capture from a tinygrad model). M1–M4 require sustained engineering.
