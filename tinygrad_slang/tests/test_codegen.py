import os, sys
sys.path.insert(0, '/Users/ernest.lee/Desktop/lama/tinygrad_slang')
sys.path.insert(0, '/tmp/tinygrad')

print("=== Test: tinygrad Slang codegen pipeline ===")

from tinygrad_slang.renderer import SlangRenderer
from tinygrad_slang.compiler import SlangCompiler
from tinygrad.helpers import Target
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.dtype import dtypes

renderer = SlangRenderer(Target(device="VULKAN", interface="VULKAN"))
compiler = SlangCompiler()

# Build proper kernel UOps in topological order
a = UOp(Ops.PARAM, dtypes.float.ptr(), (), 0)
b = UOp(Ops.PARAM, dtypes.float.ptr(), (), 1)
c = UOp(Ops.PARAM, dtypes.float.ptr(), (), 2)

idx = UOp.const(dtypes.int, 0)
a_idx = a.index(idx)
ld_a = a_idx.load()
b_idx = b.index(idx)
ld_b = b_idx.load()
add = ld_a.alu(Ops.ADD, ld_b)
c_idx = c.index(idx)
store = UOp.store(c_idx, add)
sink = UOp(Ops.SINK, dtypes.void, (store,), arg=KernelInfo(name="main"))

# Pass ALL UOps in topological order
uops = [a, b, c, idx, a_idx, ld_a, b_idx, ld_b, add, c_idx, store, sink]

print("Rendering UOp graph to Slang...")
try:
    source = renderer.render(uops)
    print("=== Generated Slang ===")
    print(source)
    print("=== End Slang ===")

    print("\nCompiling to SPIR-V...")
    spv = compiler.compile(source)
    print(f"SPIR-V: {len(spv)} bytes")
    print("SUCCESS: Full codegen pipeline works!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
