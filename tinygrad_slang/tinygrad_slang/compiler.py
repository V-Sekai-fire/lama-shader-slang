import os, subprocess, tempfile, pathlib
from tinygrad.device import Compiler

class SlangCompiler(Compiler):
  """Compiler invoking slangc to compile Slang source to SPIR-V."""

  def __init__(self, slangc_path: str | None = None):
    super().__init__("compile_slang")
    # Default: use the slangc from the sibling TOOL_cloth_dynamics project
    if slangc_path is None:
      repo_root = pathlib.Path(__file__).parent.parent.parent
      slangc_path = str(repo_root / "TOOL_cloth_dynamics" / "bin" / ".slang" / "bin" / "slangc")
    self.slangc = slangc_path

  def compile(self, src: str) -> bytes:
    """Compile Slang source to SPIR-V binary."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.slang', delete=False) as f:
      f.write(src)
      src_path = f.name
    try:
      spv_path = src_path.replace('.slang', '.spv')
      cmd = [
        self.slangc,
        '-target', 'spirv',
        '-stage', 'compute',
        '-entry', 'main',
        '-o', spv_path,
        src_path
      ]
      result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
      if result.returncode != 0:
        # Try to include useful error info
        err = result.stderr or result.stdout
        raise RuntimeError(f"slangc failed:\n{err}\n\nSource:\n{src}")
      with open(spv_path, 'rb') as f:
        return f.read()
    finally:
      os.unlink(src_path)
      if os.path.exists(spv_path):
        os.unlink(spv_path)
