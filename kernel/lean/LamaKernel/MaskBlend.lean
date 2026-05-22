import LeanSlang

/-! `# LamaKernel.MaskBlend` — LaMa inpainting core primitive

Masked RGBA blend: composite source pixels over a fill background using
a per-pixel mask (0 = hole, 1 = keep). One thread per pixel.

This is the atomic operation every LaMa-style pipeline dispatches per
tile before running the FFC-based restoration network.

Bindings (set 0):

  0  StructuredBuffer<float4>   srcRGBA    length = W*H
  1  StructuredBuffer<float>    mask       length = W*H
  2  RWStructuredBuffer<float4> outRGBA    length = W*H

Push constants (via vk::push_constant):

  uint2 imageSize
  float3 fillColor

Host dispatches ceil(W/8) × ceil(H/8) × 1 work groups of 8×8×1.
-/

namespace LamaKernel.MaskBlend

open LeanSlang

/-- Masked blend kernel as a Slang shader module. -/
def shader : SlangShaderModule :=
  let f4 : SlangType := .vec .float 4
  let f3 : SlangType := .vec .float 3
  let f  : SlangType := .scalar .float
  let u  : SlangType := .scalar .uint
  let u2 : SlangType := .vec .uint 2
  let bnd (n : Nat) (name : String) (t : SlangType) : SlangBinding :=
    { name := name, type := t, semantic := Semantic.none
    , binding := some n, space := some 0 }
  let body : List SlangStmt :=
    [ .declInit u2 "gid" (.var "tid")
    , .ifNoElse (.bin "||"
        (.bin ">=" (.member (.var "gid") "x") (.member (.member (.var "params") "imageSize") "x"))
        (.bin ">=" (.member (.var "gid") "y") (.member (.member (.var "params") "imageSize") "y"))
      ) [.retVoid]
    , .declInit u "idx"
        (.bin "+" (.bin "*" (.member (.var "gid") "y") (.member (.member (.var "params") "imageSize") "x"))
                  (.member (.var "gid") "x"))
    , .declInit f4 "src"  (.index (.var "srcRGBA") (.var "idx"))
    , .declInit f  "m"    (.index (.var "mask") (.var "idx"))
    , .declInit f4 "fill"
        (.call "float4"
          [ .member (.member (.var "params") "fillColor") "x"
          , .member (.member (.var "params") "fillColor") "y"
          , .member (.member (.var "params") "fillColor") "z"
          , .litFloat 1.0 ])
    , .assign (.index (.var "outRGBA") (.var "idx"))
        (.call "lerp" [.var "fill", .var "src", .var "m"])
    ]
  { globals :=
      [ bnd 0 "srcRGBA"  (.roBuf f4)
      , bnd 1 "mask"     (.roBuf f)
      , bnd 2 "outRGBA"  (.rwBuf f4)
      , bnd 3 "params"   (.const "Params")
      ]
  , structs :=
      [ { name := "Params"
        , fields :=
            [ { name := "imageSize", type := u2 }
            , { name := "fillColor", type := f3 }
            ] } ]
  , functions := [{
      attrs  := [.shaderCompute, .numthreads 8 8 1]
    , name   := "main"
    , params := [{ name := "tid", type := u2
                 , semantic := Semantic.svDispatchThreadId
                 , binding := none, space := none }]
    , body   := body
    }] }

/-- Pinned reference emission. `native_decide` guards against drift
    in `LeanSlang.Emit`. Update in lockstep with the kernel definition. -/
def expected : String :=
"struct Params {
  uint2 imageSize;
  float3 fillColor;
};

[[vk::binding(0, 0)]]
StructuredBuffer<float4> srcRGBA;
[[vk::binding(1, 0)]]
StructuredBuffer<float> mask;
[[vk::binding(2, 0)]]
RWStructuredBuffer<float4> outRGBA;
[[vk::binding(3, 0)]]
ConstantBuffer<Params> params;

[shader(\"compute\")] [numthreads(8, 8, 1)]
void main(uint2 tid : SV_DispatchThreadID) {
  uint2 gid = tid;
  if (((gid.x >= params.imageSize.x) || (gid.y >= params.imageSize.y))) {
    return;
  }
  uint idx = ((gid.y * params.imageSize.x) + gid.x);
  float4 src = srcRGBA[idx];
  float m = mask[idx];
  float4 fill = float4(params.fillColor.x, params.fillColor.y, params.fillColor.z, 1.000000);
  outRGBA[idx] = lerp(fill, src, m);
}"

/- The pretty-printer matches the pinned reference. -/
example : LeanSlang.emit shader = expected := by native_decide

/-- Entry point is `main`. -/
example : shader.entryPointName = "main" := by native_decide

end LamaKernel.MaskBlend
