from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite
from tinygrad.uop.ops import Ops, UOp, PatternMatcher, UPat
from tinygrad.helpers import Target
from tinygrad.dtype import dtypes, DType, PtrDType, AddrSpace

class SlangRenderer(CStyleLanguage):
  """Renderer targeting Slang shading language for Vulkan/SPIR-V compute."""

  # Vulkan compute limits
  global_max = (0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF)
  local_max = (1024, 1024, 64)
  shared_max = 65536  # Vulkan maxComputeSharedMemorySize minimum

  # Slang language syntax
  kernel_typedef = '[shader("compute")]\n[numthreads({launch_bounds})]\nvoid'
  buffer_prefix = '[[vk::binding({binding}, 0)]]\n'
  smem_align = ''
  smem_prefix = 'groupshared '
  smem_prefix_for_cast = True
  arg_int_prefix = 'uint'
  barrier = 'GroupMemoryBarrierWithGroupSync();'
  float4 = 'float4'
  float4_style = ('(', ')')
  code_for_workitem = {
    'g': lambda x: f"((tid / uint3({','.join(['1' if i==int(x) else 'params.lsz_'+chr(120+i) for i in range(3)])})).{chr(120+int(x))}",
    'l': lambda x: f"(tid % uint3({','.join(['params.lsz_'+chr(120+i) if i<=int(x) else '1' for i in range(3)])})).{chr(120+int(x))}",
    'i': lambda x: f"tid.{chr(120+int(x))}"
  }
  type_map = {
    dtypes.bool: 'bool',
    dtypes.int8: 'int8_t',
    dtypes.uint8: 'uint8_t',
    dtypes.int16: 'int16_t',
    dtypes.uint16: 'uint16_t',
    dtypes.int32: 'int',
    dtypes.uint32: 'uint',
    dtypes.int64: 'int64_t',
    dtypes.uint64: 'uint64_t',
    dtypes.float16: 'half',
    dtypes.bfloat16: 'bfloat16',
    dtypes.float32: 'float',
    dtypes.float64: 'double',
  }

  # Slang built-ins
  code_for_op = {
    **CStyleLanguage.code_for_op,
    Ops.SQRT: lambda x, dtype: f"sqrt({x})",
    Ops.SIN: lambda x, dtype: f"sin({x})",
    Ops.EXP2: lambda x, dtype: f"exp2({x})",
    Ops.LOG2: lambda x, dtype: f"log2({x})",
  }

  string_rewrite = PatternMatcher([
    (UPat(Ops.BITCAST, name="x"),
     lambda ctx, x: f"as_type<{ctx.render_dtype(x.dtype)}>({ctx[x.src[0]]})"),
    (UPat(Ops.CONST, dtype=dtypes.bfloat16, name="x"),
     lambda ctx, x: f"bfloat16({x.arg})"),
  ]) + base_rewrite

  def __init__(self, target: Target):
    super().__init__(target)
    from tinygrad_slang.compiler import SlangCompiler
    self.compiler = SlangCompiler()

  def render_kernel(self, function_name: str, kernel: list[str], bufs: list[tuple[str, tuple[DType, bool]]],
                    uops: list[UOp], prefix=None) -> str:
    # Generate Slang compute shader with Vulkan bindings
    prg = []

    # Push constants struct for launch dimensions
    lsz = {'x': 1, 'y': 1, 'z': 1}
    for u in uops:
      if u.op is Ops.SPECIAL and u.arg[0] == 'l':
        lsz[chr(120 + u.arg[-1])] = u.src[0].vmax
    launch_bounds = f"{lsz['x']}, {lsz['y']}, {lsz['z']}"

    # Push constant params struct
    prg.append("struct PushConstants {")
    for dim in ['x', 'y', 'z']:
      prg.append(f"  uint lsz_{dim};")
    prg.append("};")
    prg.append("[[vk::push_constant]] ConstantBuffer<PushConstants> params;")
    prg.append("")

    # Buffer declarations with vk::binding
    for i, (name, (dtype, mutable)) in enumerate(bufs):
      if isinstance(dtype, PtrDType):
        elem_type = self.render_dtype(dtype.base)
        if mutable:
          prg.append(f'[[vk::binding({i}, 0)]] RWStructuredBuffer<{elem_type}> {name};')
        else:
          prg.append(f'[[vk::binding({i}, 0)]] StructuredBuffer<{elem_type}> {name};')
      else:
        prg.append(f'[[vk::binding({i}, 0)]] {self.render_dtype(dtype)} {name};')
    prg.append("")

    # Kernel entry point
    prg.append(f'[shader("compute")]')
    prg.append(f'[numthreads({launch_bounds})]')
    prg.append(f'void {function_name}(uint3 tid : SV_DispatchThreadID) {{')
    prg.extend(['  ' + line for line in kernel])
    prg.append('}')

    return '\n'.join(prg)

  def render_dtype(self, dt: DType, mutable: bool = True) -> str:
    if isinstance(dt, PtrDType):
      prefix = ""
      if dt.addrspace == AddrSpace.LOCAL and self.smem_prefix_for_cast:
        prefix = self.smem_prefix
      return prefix + self.render_dtype(dt.base) + "*"
    if dt.count > 1:
      scalar = self.type_map.get(dt.scalar(), dt.scalar().name)
      return f"{scalar}{dt.count}"
    return self.type_map.get(dt, dt.name)

  def supported_dtypes(self) -> set[DType]:
    # Slang supports all standard types except fp8 (needs explicit emulation)
    return {d for d in super().supported_dtypes() if d not in dtypes.fp8s}
