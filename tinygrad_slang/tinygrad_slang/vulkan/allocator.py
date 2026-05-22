import ctypes
from typing import Optional
from tinygrad.device import LRUAllocator
from tinygrad.helpers import round_up
from tinygrad_slang.vulkan.bindings import (
  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
  VkBufferCreateInfo, VkMemoryAllocateInfo, VkBuffer, VkDeviceMemory,
)

class VulkanBuffer:
  def __init__(self, device, size: int, buffer: VkBuffer, mem: VkDeviceMemory, host_ptr: Optional[int]):
    self.device = device
    self.size = size
    self.buffer = buffer
    self.mem = mem
    self.host_ptr = host_ptr  # ctypes c_void_p if host-visible

  def copyin(self, data: bytes, offset: int = 0):
    if self.host_ptr:
      ctypes.memmove(self.host_ptr.value + offset, data, len(data))
    else:
      raise NotImplementedError("Device-local buffer copyin requires staging")

  def copyout(self, size: int, offset: int = 0) -> bytes:
    if self.host_ptr:
      buf = (ctypes.c_byte * size)()
      ctypes.memmove(buf, self.host_ptr.value + offset, size)
      return bytes(buf)
    else:
      raise NotImplementedError("Device-local buffer copyout requires staging")

class VulkanAllocator(LRUAllocator):
  def __init__(self, device):
    self.device = device
    super().__init__(16 << 20)  # 16MB cache

  def _alloc(self, size: int, options):
    # Allocate buffer
    usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
    if options.host:
      usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT

    buf_info = VkBufferCreateInfo(
      sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, pNext=None, flags=0,
      size=size, usage=usage, sharingMode=0, queueFamilyIndexCount=0, pQueueFamilyIndices=None,
    )
    buf = VkBuffer()
    r = self.device._create_buffer(self.device.device, ctypes.pointer(buf_info), None, ctypes.pointer(buf))
    if r != 0:
      raise RuntimeError(f"vkCreateBuffer failed: {r}")

    # Get memory requirements
    mem_reqs = VkMemoryRequirements()
    self.device._get_buffer_mem_reqs(self.device.device, buf, ctypes.pointer(mem_reqs))

    # Pick memory type
    if options.host:
      props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    else:
      props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT

    mem_type = self.device.get_memory_type_index(mem_reqs.memoryTypeBits, props)
    if mem_type < 0 and options.host:
      # Fallback: host-visible not available, use device-local + staging
      props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
      mem_type = self.device.get_memory_type_index(mem_reqs.memoryTypeBits, props)
      options.host = False

    # Allocate memory
    alloc_info = VkMemoryAllocateInfo(
      sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pNext=None,
      allocationSize=mem_reqs.size, memoryTypeIndex=mem_type,
    )
    mem = VkDeviceMemory()
    r = self.device._allocate_memory(self.device.device, ctypes.pointer(alloc_info), None, ctypes.pointer(mem))
    if r != 0:
      self.device._destroy_buffer(self.device.device, buf, None)
      raise RuntimeError(f"vkAllocateMemory failed: {r}")

    # Bind
    r = self.device._bind_buffer_memory(self.device.device, buf, mem, 0)
    if r != 0:
      self.device._free_memory(self.device.device, mem, None)
      self.device._destroy_buffer(self.device.device, buf, None)
      raise RuntimeError(f"vkBindBufferMemory failed: {r}")

    # Map if host-visible
    host_ptr = None
    if options.host:
      ptr = ctypes.c_void_p()
      r = self.device._map_memory(self.device.device, mem, 0, size, 0, ctypes.pointer(ptr))
      if r != 0:
        self.device._free_memory(self.device.device, mem, None)
        self.device._destroy_buffer(self.device.device, buf, None)
        raise RuntimeError(f"vkMapMemory failed: {r}")
      host_ptr = ptr

    return VulkanBuffer(self.device, size, buf, mem, host_ptr)

  def _free(self, buf: VulkanBuffer, options):
    if buf.host_ptr:
      self.device._unmap_memory(self.device.device, buf.mem)
    self.device._destroy_buffer(self.device.device, buf.buffer, None)
    self.device._free_memory(self.device.device, buf.mem, None)

  def copyin(self, dest: VulkanBuffer, src: memoryview):
    if dest.host_ptr:
      ctypes.memmove(dest.host_ptr.value, src, len(src))
    else:
      # Staging path
      staging = self._alloc(len(src), type('Options', (), {'host': True})())
      ctypes.memmove(staging.host_ptr.value, src, len(src))
      # TODO: cmd copy buffer
      self._free(staging, type('Options', (), {'host': True})())

  def copyout(self, dest: memoryview, src: VulkanBuffer):
    if src.host_ptr:
      ctypes.memmove(dest, src.host_ptr.value, len(dest))
    else:
      raise NotImplementedError("Device-local buffer copyout requires staging")
