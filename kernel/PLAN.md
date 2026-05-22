# LaMa Full GPU Inference — Project Plan

## Three Separate Workstreams

### Workstream A: LaMa Model Port to Tinygrad

Port the FFC-LaMa generator from PyTorch to tinygrad Tensor ops and verify weight loading from the pretrained `big-lama` checkpoint.

### Workstream B: Slang/Vulkan Backend for Tinygrad

Add a new device backend to tinygrad that emits Slang shaders, compiles them to SPIR-V, and dispatches on Vulkan (MoltenVK on macOS, native Vulkan on Linux).

### Workstream C: Lean 4 Micro-Op Formalization

Formalize the complete tinygrad UOp instruction set in Lean 4 to enable verified shader emission. Every op that the scheduler can generate must have a formal semantics and a validated Slang lowering.

These are independent projects. The LaMa port targets any tinygrad device (CPU, METAL, future VULKAN). The Slang backend adds a new device option to tinygrad. The Lean formalization adds a verified correctness layer beneath both.

---

## Workstream A: LaMa Model Port

### Architecture (from checkpoint analysis)

The `big-lama` checkpoint has 18 ResNet blocks (not 9) and uses ratio_gin=0.75 for the global branch after the first few layers.

```
Input: [1, 4, H, W]  (RGB + mask)

1. ReflectionPad2d(3)
2. FFC_BN_ACT(4 → 64, k=7, ratio_gin=0, ratio_gout=0)     -- only local branch
3. Downsample x3:                                          -- only local branch
     FFC_BN_ACT(64 → 128, stride=2, ratio_gout=0)
     FFC_BN_ACT(128 → 256, stride=2, ratio_gout=0)
     FFC_BN_ACT(256 → 512, stride=2)                       -- transitions to global
4. ResNet blocks x18:                                      -- 75% global channels
     FFCResnetBlock(512) with SpectralTransform
5. ConcatTupleLayer (merge local + global)
6. Upsample x3:
     ConvTranspose2d(512 → 256) + BN + ReLU
     ConvTranspose2d(256 → 128) + BN + ReLU
     ConvTranspose2d(128 → 64)  + BN + ReLU
7. ReflectionPad2d(3) + Conv2d(64 → 3, k=7) + Sigmoid

Output: [1, 3, H, W]
```

### Key Implementation Notes

- `SpectralTransform` contains `conv1 → bn → relu → (FFT → conv1x1 → bn → relu → IFFT) → conv2`
- `FourierUnit` implements FFT/IFFT via `numpy.fft.rfftn` / `irfftn` (CPU fallback)
- Checkpoint uses `nn.Sequential([conv, bn])` in PyTorch; our port uses flat attributes `conv1_0`, `conv1_1`
- State-dict remapping strips `generator.` prefix and replaces `.0. → _0.`, `.1. → _1.`

### Files

| File                              | Description                              |
| --------------------------------- | ---------------------------------------- |
| `tinygrad_slang/lama_tinygrad.py` | Model implementation                     |
| `big-lama.safetensors`            | Pretrained weights (~194MB, 989 tensors) |

### Status

- **COMPLETE.** All weight loading mismatches resolved; 989 tensors load cleanly into the tinygrad nn module tree.
- CPU forward pass verified for shape correctness: output `[1, 3, 256, 256]` with sigmoid bounds `[0, 1]`.
- FFT global path implemented and integrated into `FFCResnetBlock`.

### Remaining Tasks

- [ ] Native FFT op for GPU dispatch (currently numpy CPU fallback)
- [ ] Quantitative pixel-level comparison against PyTorch reference on a real image

---

## Workstream B: Slang/Vulkan Backend for Tinygrad

### Architecture

```
PyTorch model / tinygrad program
         |
         v
   tinygrad scheduler + UOp graph
         |
         v
   SlangRenderer -> .slang compute shader
         |
         v
   SlangCompiler (slangc -target spirv -stage compute)
         |
         v
   SPIR-V binary -> VulkanProgram -> vkQueueSubmit
```

### Components

| Component        | File                                 | Status                                   |
| ---------------- | ------------------------------------ | ---------------------------------------- |
| VulkanDevice     | `tinygrad/runtime/ops_vulkan.py`     | **DONE** — registered as `Device.VULKAN` |
| SlangRenderer    | `tinygrad_slang/renderer.py`         | **DONE** — CStyleLanguage subclass       |
| SlangCompiler    | `tinygrad_slang/compiler.py`         | **DONE** — wraps `slangc` CLI            |
| Vulkan bindings  | `tinygrad_slang/vulkan/bindings.py`  | **DONE** — ctypes MoltenVK loader        |
| Vulkan allocator | `tinygrad_slang/vulkan/allocator.py` | **DONE** — host-visible + device-local   |
| Vulkan program   | `tinygrad_slang/vulkan/program.py`   | **DONE** — pipeline + descriptor set     |

### Verified

- `Device['VULKAN']` opens MoltenVK on macOS
- `SlangRenderer` instantiates and produces Slang source
- `SlangCompiler` compiles `.slang` to SPIR-V (1132 bytes on test kernel)
- End-to-end scheduler → SPIR-V → GPU dispatch tested successfully
- First Tensor op (`Tensor([1,2,3]) * 2`) executes on `Device.VULKAN`

### Remaining Tasks

- [ ] Linux validation with native Vulkan loader
- [ ] Performance tuning (descriptor set caching, pipeline caching)

---

## Workstream C: Lean 4 Micro-Op Formalization

### Goal

Formalize every UOp that tinygrad's scheduler can emit, so that Slang shader generation is backed by a verified reference semantics. Any kernel dispatched through the Vulkan backend can be checked against its formal specification.

### Source-Driven Generation

The formalization is auto-generated from the upstream `tinygrad/uop/__init__.py` source. Re-running the generator propagates any upstream changes.

```
tinygrad/uop/__init__.py  →  gen_uop_formalization.py  →  lean/TinyGrad/UOps.lean
        (Python source)            (parser + emitter)        (Lean 4 verified lib)
```

### What Is Formalized

| Layer | Contents |
|-------|----------|
| **UOp inductive type** | 93 constructors — every op in the tinygrad IR |
| **Category predicates** | 15 Boolean classifiers (`is_unary`, `is_binary`, `is_commutative`, `is_associative`, `is_idempotent`, `is_comparison`, `is_elementwise`, `is_movement`, `is_buffer`, `is_irreducible`, `is_unsafe_pad`, `is_broadcastable`, `is_alu`, `is_defines`, `is_ternary`) |
| **Semantics** | `evalUnary`, `evalBinary`, `evalTernary` — reference implementations over `Float` and `Int` |
| **Float/Int stubs** | 12 `@[extern]` opaque declarations for primitives not in Lean 4 core (`floatLog2`, `floatSin`, `floatSqrt`, `floatToInt`, `intXor`, `intShl`, etc.) |
| **Verified properties** | `evalBinary_add_1_2`, `evalBinary_mul_1_2`, `toSlangOp_add_correct` — proven by `rfl` |
| **Slang emission** | `toSlangOp` maps every math UOp to its Slang/HLSL operator/intrinsic string |
| **Memory model** | `Buffer α`, `uload`, `ustore`, `aligned`, `List.setD`, `List.prod` |
| **Control flow** | `LoopNest`, `barrier_sem` |
| **Movement ops** | `reshape`, `permute`, `expand` (with shape invariants) |
| **Reduce ops** | `reduceDim` |

### Files

| File | Description |
|------|-------------|
| `kernel/gen_uop_formalization.py` | Python generator — reads tinygrad source, emits Lean 4 |
| `kernel/lean/TinyGrad/UOps.lean` | Auto-generated formalization library (~1,770 lines) |
| `kernel/lean/TinyGrad.lean` | Re-export root module |
| `kernel/lean/context.md` | Session context for handoff |

### Build Status

- `lake build TinyGrad` — **PASS** ✔ (223ms, 2.3MB `.olean`)
- `lake build emit_shaders TinyGrad` — **PASS** ✔ (23 jobs)
- `EmitShaders.lean` imports `TinyGrad.UOps` — wired into shader emission pipeline

### Remaining Tasks

- [ ] Implement FFI shims for the 12 `@[extern]` float/int stubs so `native_decide` can execute them
- [ ] Extend proofs to cover associativity (`add_assoc`, `mul_assoc`) and distributivity
- [ ] Add per-kernel correctness proofs (conv2d, maskblend) using `native_decide`
- [ ] Connect tensor-level scheduler invariants to the micro-op semantics
- [ ] Formalize WMMA/SHAPED_WMMA tensor-core paths
- [ ] Add `native_decide` proofs that emitted Slang matches formal semantics for full kernels

---

## Project TODO

### LaMa Model Port (Workstream A)

- [x] Port FFC architecture to tinygrad ops
- [x] Implement FourierUnit with numpy FFT fallback
- [x] Match checkpoint architecture (18 blocks, ratio=0.75)
- [x] State-dict key remapping for Sequential layers
- [x] Fix remaining weight loading shape mismatches
- [x] CPU inference forward pass verified
- [ ] Native FFT op for GPU dispatch
- [ ] Pixel-level comparison against PyTorch reference on real image

### Slang/Vulkan Backend (Workstream B)

- [x] Implement VulkanDevice, SlangRenderer, SlangCompiler
- [x] Register `Device.VULKAN` in tinygrad
- [x] Fix macOS ARM64 ctypes/lib FFI issues
- [x] Run first Tensor op on Vulkan device
- [x] End-to-end test: tinygrad scheduler -> SPIR-V -> GPU dispatch
- [ ] Linux Vulkan validation
- [ ] Performance tuning (descriptor/pipeline caching)

### Lean 4 Micro-Op Formalization (Workstream C)

- [x] Create source-driven generator (`gen_uop_formalization.py`)
- [x] Parse all 93 UOps from `tinygrad/uop/__init__.py`
- [x] Parse all 14 `GroupOp` categories
- [x] Emit inductive `UOp` type with 93 constructors
- [x] Emit 15 category predicate functions
- [x] Emit `evalUnary`, `evalBinary`, `evalTernary` reference semantics
- [x] Emit `@[extern]` stubs for missing Float/Int primitives
- [x] Emit Slang emission mapping (`toSlangOp`)
- [x] Emit memory model (`Buffer`, `uload`, `ustore`)
- [x] Emit control flow (`LoopNest`, `barrier_sem`)
- [x] Emit movement ops (`reshape`, `permute`, `expand`)
- [x] Emit reduce ops (`reduceDim`)
- [x] Verify `lake build TinyGrad` compiles clean
- [x] Wire `TinyGrad.UOps` into `EmitShaders.lean`
- [ ] Implement FFI shims for float/int externs
- [ ] Prove associativity/distributivity theorems
- [ ] Prove per-kernel correctness (conv2d, maskblend)
- [ ] Formalize WMMA tensor-core paths

### Product & UI

- [ ] Alpha inpaint UI (Dear ImGui + Vulkan + stb_image)
- [ ] Cross-platform GUI

### Infrastructure

- [ ] Linux deployment pipeline

### Completed

- [x] ~~Slang technique (DiffCloth/AVBD pipeline)~~ — Replicated at `/Users/ernest.lee/Desktop/lama/kernel/`
