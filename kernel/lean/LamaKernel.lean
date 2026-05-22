import LamaKernel.MaskBlend
import LamaKernel.Conv2d

/-! `# LamaKernel` — Slang shader codegen umbrella for LaMa inpainting kernels

Each submodule produces a `LeanSlang.SlangShaderModule` for one GPU
kernel. Pinned `native_decide` fixtures assert emission text against a
hand-checked reference per kernel.

Layout convention: every kernel module exports

- `shader   : SlangShaderModule`
- `expected : String`
- two `example` lemmas: `emit shader = expected` and
  `shader.entryPointName = "main"`.
-/
