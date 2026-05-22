import Lake
open Lake DSL

package LamaKernel where

require LeanSlang from git
  "https://github.com/V-Sekai-fire/lean-slang.git" @ "v0.0.5"

@[default_target] lean_lib LamaKernel where

lean_lib TinyGrad where

lean_exe emit_shaders where
  root := `EmitShaders
  moreLinkArgs := #[
    "D:/incoming/lama/kernel/lean/c/tinygrad_stubs.o"
  ]
