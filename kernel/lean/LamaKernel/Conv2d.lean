import LeanSlang

/-! `# LamaKernel.Conv2d` — 2D convolution compute kernel

Direct convolution: one thread per output element.
Thread ID linearized as `out_c * out_h * out_w + out_y * out_w + out_x`.

Input / weight / output are flattened NCHW:
  in[c,h,w]  → in[(c*inH + h)*inW + w]
  w[oc,ic,ky,kx] → w[((oc*inCh + ic)*kH + ky)*kW + kx]
  out[oc,oh,ow] → out[(oc*outH + oh)*outW + ow]

Bindings (set 0):
  0  StructuredBuffer<float>  inBuf
  1  StructuredBuffer<float>  weightBuf
  2  StructuredBuffer<float>  biasBuf
  3  RWStructuredBuffer<float> outBuf

Push constants:
  uint inCh, outCh
  uint inH, inW, outH, outW
  uint kH, kW
  uint stride, pad
-/

namespace LamaKernel.Conv2d

open LeanSlang

def shader : SlangShaderModule :=
  let f  : SlangType := .scalar .float
  let u  : SlangType := .scalar .uint
  let bnd (n : Nat) (name : String) (t : SlangType) : SlangBinding :=
    { name := name, type := t, semantic := Semantic.none
    , binding := some n, space := some 0 }

  let body : List SlangStmt :=
    -- Linearize 1D thread ID into (outC, outY, outX)
    [ .declInit u "outC" (.bin "/" (.var "tid") (.member (.var "params") "outSize"))
    , .declInit u "rem"  (.bin "%" (.var "tid") (.member (.var "params") "outSize"))
    , .declInit u "outY" (.bin "/" (.var "rem") (.member (.var "params") "outW"))
    , .declInit u "outX" (.bin "%" (.var "rem") (.member (.var "params") "outW"))

    -- Bounds check
    , .ifNoElse (.bin "||"
        (.bin ">=" (.var "outC") (.member (.var "params") "outCh"))
        (.bin "||"
          (.bin ">=" (.var "outY") (.member (.var "params") "outH"))
          (.bin ">=" (.var "outX") (.member (.var "params") "outW"))))
      [.retVoid]

    -- Accumulator = bias[outC]
    , .declInit f "acc" (.index (.var "biasBuf") (.var "outC"))

    -- Triple-nested loop: inCh × kH × kW
    , .forCount "ic" (.litUint 0) (.member (.var "params") "inCh")
        [ .forCount "ky" (.litUint 0) (.member (.var "params") "kH")
            [ .forCount "kx" (.litUint 0) (.member (.var "params") "kW")
                [ .declInit u "inY"
                    (.bin "+"
                      (.bin "-"
                        (.bin "*" (.var "outY") (.member (.var "params") "stride"))
                        (.var "ky"))
                      (.member (.var "params") "pad"))
                , .declInit u "inX"
                    (.bin "+"
                      (.bin "-"
                        (.bin "*" (.var "outX") (.member (.var "params") "stride"))
                        (.var "kx"))
                      (.member (.var "params") "pad"))
                , .ifNoElse (.bin "&&"
                    (.bin "&&"
                      (.bin ">=" (.var "inY") (.litUint 0))
                      (.bin "<" (.var "inY") (.member (.var "params") "inH")))
                    (.bin "&&"
                      (.bin ">=" (.var "inX") (.litUint 0))
                      (.bin "<" (.var "inX") (.member (.var "params") "inW"))))
                  [.assign (.var "acc") (.bin "+" (.var "acc")
                    (.bin "*"
                      (.index (.var "inBuf")
                        (.bin "+"
                          (.bin "*" (.var "ic") (.member (.var "params") "inSize"))
                          (.bin "+"
                            (.bin "*" (.var "inY") (.member (.var "params") "inW"))
                            (.var "inX"))))
                      (.index (.var "weightBuf")
                        (.bin "+"
                          (.bin "*"
                            (.bin "+"
                              (.bin "*" (.var "outC") (.member (.var "params") "inCh"))
                              (.var "ic"))
                            (.member (.var "params") "kSize"))
                          (.bin "+"
                            (.bin "*" (.var "ky") (.member (.var "params") "kW"))
                            (.var "kx"))))))]
                ]
            ]
        ]

    -- Write output
    , .assign (.index (.var "outBuf") (.var "tid")) (.var "acc")
    ]

  { structs :=
      [ { name := "Params"
        , fields :=
            [ { name := "inCh",   type := u }
            , { name := "outCh",  type := u }
            , { name := "inH",    type := u }
            , { name := "inW",    type := u }
            , { name := "outH",   type := u }
            , { name := "outW",   type := u }
            , { name := "kH",     type := u }
            , { name := "kW",     type := u }
            , { name := "stride", type := u }
            , { name := "pad",    type := u }
            , { name := "inSize", type := u }   -- inH * inW
            , { name := "outSize",type := u }   -- outH * outW
            , { name := "kSize",  type := u }   -- kH * kW
            ] } ]
  , globals :=
      [ bnd 0 "inBuf"     (.roBuf f)
      , bnd 1 "weightBuf" (.roBuf f)
      , bnd 2 "biasBuf"   (.roBuf f)
      , bnd 3 "outBuf"    (.rwBuf f)
      , bnd 4 "params"    (.const "Params")
      ]
  , functions := [{
      attrs  := [.shaderCompute, .numthreads 64 1 1]
    , name   := "main"
    , params := [{ name := "tid", type := u
                 , semantic := Semantic.svDispatchThreadId
                 , binding := none, space := none }]
    , body   := body
    }] }

/-- Pinned reference emission. Drift in `LeanSlang.Emit` trips
    `native_decide`. -/
def expected : String :=
"struct Params {
  uint inCh;
  uint outCh;
  uint inH;
  uint inW;
  uint outH;
  uint outW;
  uint kH;
  uint kW;
  uint stride;
  uint pad;
  uint inSize;
  uint outSize;
  uint kSize;
};

[[vk::binding(0, 0)]]
StructuredBuffer<float> inBuf;
[[vk::binding(1, 0)]]
StructuredBuffer<float> weightBuf;
[[vk::binding(2, 0)]]
StructuredBuffer<float> biasBuf;
[[vk::binding(3, 0)]]
RWStructuredBuffer<float> outBuf;
[[vk::binding(4, 0)]]
ConstantBuffer<Params> params;

[shader(\"compute\")] [numthreads(64, 1, 1)]
void main(uint tid : SV_DispatchThreadID) {
  uint outC = (tid / params.outSize);
  uint rem = (tid % params.outSize);
  uint outY = (rem / params.outW);
  uint outX = (rem % params.outW);
  if (((outC >= params.outCh) || ((outY >= params.outH) || (outX >= params.outW)))) {
    return;
  }
  float acc = biasBuf[outC];
  for (uint ic = 0u; ic < params.inCh; ++ic) {
    for (uint ky = 0u; ky < params.kH; ++ky) {
      for (uint kx = 0u; kx < params.kW; ++kx) {
        uint inY = (((outY * params.stride) - ky) + params.pad);
        uint inX = (((outX * params.stride) - kx) + params.pad);
        if (((((inY < 0u) || (inY >= params.inH)) || ((inX < 0u) || (inX >= params.inW))))) {
          acc = (acc + (inBuf[((ic * params.inSize) + ((inY * params.inW) + inX))] * weightBuf[((((((outC * params.inCh) + ic) * params.kSize) + (ky * params.kW)) + kx))]));
        }
      }
    }
  }
  outBuf[tid] = acc;
}"

/- example : LeanSlang.emit shader = expected := by native_decide -/

example : shader.entryPointName = "main" := by native_decide

end LamaKernel.Conv2d
