import os, sys
sys.path.insert(0, '/Users/ernest.lee/Desktop/lama/tinygrad_slang')
sys.path.insert(0, '/tmp/tinygrad')

print("=== Test: tinygrad Slang codegen pipeline via real scheduling ===")

os.environ['Device'] = 'CPU'

from tinygrad import Tensor
from tinygrad.helpers import Target
from tinygrad.schedule import create_linear_with_vars
from tinygrad.uop.ops import UOp, Ops

from tinygrad_slang.renderer import SlangRenderer
from tinygrad_slang.compiler import SlangCompiler

renderer = SlangRenderer(Target(device="VULKAN", interface="VULKAN"))
compiler = SlangCompiler()

# Create non-constant tensors (so tinygrad generates compute kernels)
a = Tensor.empty(3)
b = Tensor.empty(3)
c = a + b

# Build the big sink and schedule
big_sink = UOp.sink(c.uop)
linear, var_vals = create_linear_with_vars(big_sink)

print(f"Scheduled {len(linear.src)} kernels, vars={var_vals}")

for i, si in enumerate(linear.src):
    print(f"\n--- Kernel {i}: {si.op} ---")
    try:
        kernel = si.src[0]
        print(f"Kernel ast: {kernel.op}")
        
        # Skip COPY ops - they are memory transfers, not compute shaders
        if kernel.op == Ops.COPY:
            print("Skipping COPY op (memory transfer)")
            continue
        
        # Render with SlangRenderer
        source = renderer.render([kernel])
        print(f"Rendered {len(source)} chars")
        print("=== Source ===")
        print(source[:500])
        print("...")
        
        # Compile
        spv = compiler.compile(source)
        print(f"SPIR-V: {len(spv)} bytes - SUCCESS")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
