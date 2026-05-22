import LamaKernel.MaskBlend
import LamaKernel.Conv2d
import LeanSlang
import TinyGrad.UOps

/-! `# EmitShaders` — Lake executable dumping LaMa kernels to disk

For each `LamaKernel.*` shader module, writes the emitted Slang source
to `<outDir>/<name>.slang`. Used as input to slangc for syntactic /
semantic validation and cross-compilation.

Usage:
    lake exe emit_shaders /path/to/output/dir
-/

open LamaKernel.MaskBlend
open LamaKernel.Conv2d
open LeanSlang

private def kernels : List (String × SlangShaderModule) :=
  [ ("lama_maskblend", LamaKernel.MaskBlend.shader)
  , ("lama_conv2d",    LamaKernel.Conv2d.shader)
  ]

def main (args : List String) : IO UInt32 := do
  let outDir := args.headD "."
  IO.FS.createDirAll outDir
  for (name, m) in kernels do
    let path := outDir ++ "/" ++ name ++ ".slang"
    IO.FS.writeFile path (LeanSlang.emit m ++ "\n")
    IO.println s!"wrote {path}"
  return 0
