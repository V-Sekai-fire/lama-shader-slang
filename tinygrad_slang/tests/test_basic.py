import os, sys
sys.path.insert(0, '/Users/ernest.lee/Desktop/lama/tinygrad_slang')
sys.path.insert(0, '/tmp/tinygrad')

# Test 1: Slang compiler standalone
print("=== Test 1: SlangCompiler ===")
from tinygrad_slang.compiler import SlangCompiler
comp = SlangCompiler()
slang_src = """
struct Params {
  uint n;
};
[[vk::binding(0, 0)]] RWStructuredBuffer<float> a;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> b;
[[vk::push_constant]] ConstantBuffer<Params> params;
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  uint i = tid.x;
  if (i >= params.n) return;
  b[i] = a[i] * 2.0;
}
"""
try:
  spv = comp.compile(slang_src)
  print(f"Compiled SPIR-V: {len(spv)} bytes")
except Exception as e:
  print(f"Compiler error: {e}")

# Test 2: SlangRenderer on a simple kernel
print("\n=== Test 2: SlangRenderer ===")
from tinygrad_slang.renderer import SlangRenderer
from tinygrad.helpers import Target

renderer = SlangRenderer(Target(device="VULKAN", interface="VULKAN"))
print(f"Renderer: {renderer}")

# Test 3: Vulkan device initialization (may fail without MoltenVK)
print("\n=== Test 3: VulkanDevice ===")
try:
  from tinygrad_slang.vulkan.device import VulkanDevice
  dev = VulkanDevice("0")
  print(f"Vulkan device initialized: {dev.dev_props.deviceName.decode()}")
except Exception as e:
  print(f"Vulkan init failed (expected on macOS without MoltenVK): {e}")
