import functools, ctypes, os
from typing import Optional
from tinygrad.helpers import DEBUG
from tinygrad_slang.vulkan.bindings import (
  VkInstance, VkPhysicalDevice, VkDevice, VkQueue, VkCommandPool, VkCommandBuffer,
  VkBuffer, VkDeviceMemory, VkDescriptorSetLayout, VkPipelineLayout, VkPipeline,
  VkDescriptorPool, VkDescriptorSet, VkFence,
  VK_SUCCESS, VK_NULL_HANDLE, VK_QUEUE_COMPUTE_BIT,
  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
  VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  VK_PIPELINE_BIND_POINT_COMPUTE,
  VK_STRUCTURE_TYPE_APPLICATION_INFO, VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
  VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
  VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
  VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
  VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
  VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
  VK_API_VERSION_1_2,
  VkApplicationInfo, VkInstanceCreateInfo, VkDeviceCreateInfo, VkDeviceQueueCreateInfo,
  VkBufferCreateInfo, VkMemoryAllocateInfo, VkMemoryRequirements,
  VkCommandPoolCreateInfo, VkCommandBufferAllocateInfo,
  VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
  VkPipelineLayoutCreateInfo, VkComputePipelineCreateInfo,
  VkShaderModuleCreateInfo, VkDescriptorPoolCreateInfo, VkDescriptorPoolSize,
  VkDescriptorSetAllocateInfo, VkWriteDescriptorSet, VkFenceCreateInfo,
  VkBufferMemoryBarrier, VkPhysicalDeviceProperties, VkPhysicalDeviceMemoryProperties,
  VkQueueFamilyProperties,
  vkCreateInstance, vkEnumeratePhysicalDevices,
  vkGetPhysicalDeviceProperties, vkGetPhysicalDeviceMemoryProperties,
  vkGetPhysicalDeviceQueueFamilyProperties,
  get_device_table,
)

# --- Helper to create ctypes function wrappers from raw pointers ---
class _VkFn:
  def __init__(self, ptr, argtypes, restype):
    proto = ctypes.CFUNCTYPE(restype, *argtypes)
    self.fn = proto(ptr)
  def __call__(self, *args):
    return self.fn(*args)

def make_fn(ptr, argtypes, restype):
  return _VkFn(ptr, argtypes, restype).fn

class VulkanDevice:
  """Raw Vulkan device manager (not a tinygrad Compiled device)."""
  def __init__(self, device: str = ""):
    # Create Vulkan instance
    app_info = VkApplicationInfo(
      sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
      pNext=None,
      pApplicationName=b"tinygrad_slang",
      applicationVersion=0,
      pEngineName=b"tinygrad",
      engineVersion=0,
      apiVersion=VK_API_VERSION_1_2,
    )
    create_info = VkInstanceCreateInfo(
      sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      pNext=None, flags=0,
      pApplicationInfo=ctypes.pointer(app_info),
      enabledLayerCount=0, ppEnabledLayerNames=None,
      enabledExtensionCount=0, ppEnabledExtensionNames=None,
    )
    self.instance = VkInstance()
    r = vkCreateInstance(ctypes.pointer(create_info), None, ctypes.pointer(self.instance))
    if r != VK_SUCCESS:
      raise RuntimeError(f"vkCreateInstance failed: {r}")

    # Enumerate physical devices and pick best GPU
    count = ctypes.c_uint32(0)
    vkEnumeratePhysicalDevices(self.instance, ctypes.pointer(count), None)
    if count.value == 0:
      raise RuntimeError("No Vulkan physical devices found")

    devices = (VkPhysicalDevice * count.value)()
    vkEnumeratePhysicalDevices(self.instance, ctypes.pointer(count), devices)

    # Select device with compute queue
    self.physical_device = None
    self.queue_family_index = -1
    for pdev in devices:
      props = VkQueueFamilyProperties * 8
      qf_count = ctypes.c_uint32(0)
      vkGetPhysicalDeviceQueueFamilyProperties(pdev, ctypes.pointer(qf_count), None)
      qf_props = (VkQueueFamilyProperties * qf_count.value)()
      vkGetPhysicalDeviceQueueFamilyProperties(pdev, ctypes.pointer(qf_count), qf_props)
      for i, qf in enumerate(qf_props):
        if qf.queueFlags & VK_QUEUE_COMPUTE_BIT:
          self.physical_device = pdev
          self.queue_family_index = i
          break
      if self.physical_device is not None:
        break

    if self.physical_device is None:
      raise RuntimeError("No Vulkan device with compute queue found")

    self.dev_props = VkPhysicalDeviceProperties()
    vkGetPhysicalDeviceProperties(self.physical_device, ctypes.pointer(self.dev_props))
    if DEBUG >= 1:
      print(f"Vulkan device: {self.dev_props.deviceName.decode()}")

    self.mem_props = VkPhysicalDeviceMemoryProperties()
    vkGetPhysicalDeviceMemoryProperties(self.physical_device, ctypes.pointer(self.mem_props))

    # Build function table
    self._tbl = get_device_table(self.instance, None)  # pass None for device, we'll use instance-level functions
    # Wrap key functions using c_void_p for all pointer args to avoid libffi struct issues on macOS ARM64
    CVP = ctypes.c_void_p
    self._create_device = make_fn(self._tbl["vkCreateDevice"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_device = make_fn(self._tbl["vkDestroyDevice"],
      [CVP, CVP], None)
    self._get_device_queue = make_fn(self._tbl["vkGetDeviceQueue"],
      [CVP, ctypes.c_uint32, ctypes.c_uint32, CVP], None)
    self._create_buffer = make_fn(self._tbl["vkCreateBuffer"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_buffer = make_fn(self._tbl["vkDestroyBuffer"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._get_buffer_mem_reqs = make_fn(self._tbl["vkGetBufferMemoryRequirements"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._allocate_memory = make_fn(self._tbl["vkAllocateMemory"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._free_memory = make_fn(self._tbl["vkFreeMemory"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._bind_buffer_memory = make_fn(self._tbl["vkBindBufferMemory"],
      [CVP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64], ctypes.c_int32)
    self._map_memory = make_fn(self._tbl["vkMapMemory"],
      [CVP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, CVP], ctypes.c_int32)
    self._unmap_memory = make_fn(self._tbl["vkUnmapMemory"],
      [CVP, ctypes.c_uint64], None)
    self._create_shader_module = make_fn(self._tbl["vkCreateShaderModule"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_shader_module = make_fn(self._tbl["vkDestroyShaderModule"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._create_desc_set_layout = make_fn(self._tbl["vkCreateDescriptorSetLayout"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_desc_set_layout = make_fn(self._tbl["vkDestroyDescriptorSetLayout"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._create_pipeline_layout = make_fn(self._tbl["vkCreatePipelineLayout"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_pipeline_layout = make_fn(self._tbl["vkDestroyPipelineLayout"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._create_compute_pipelines = make_fn(self._tbl["vkCreateComputePipelines"],
      [CVP, ctypes.c_uint64, ctypes.c_uint32, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_pipeline = make_fn(self._tbl["vkDestroyPipeline"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._create_command_pool = make_fn(self._tbl["vkCreateCommandPool"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_command_pool = make_fn(self._tbl["vkDestroyCommandPool"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._allocate_command_buffers = make_fn(self._tbl["vkAllocateCommandBuffers"],
      [CVP, CVP, CVP], ctypes.c_int32)
    self._free_command_buffers = make_fn(self._tbl["vkFreeCommandBuffers"],
      [CVP, ctypes.c_uint64, ctypes.c_uint32, CVP], None)
    self._begin_command_buffer = make_fn(self._tbl["vkBeginCommandBuffer"],
      [CVP, CVP], ctypes.c_int32)
    self._end_command_buffer = make_fn(self._tbl["vkEndCommandBuffer"],
      [CVP], ctypes.c_int32)
    self._cmd_bind_pipeline = make_fn(self._tbl["vkCmdBindPipeline"],
      [CVP, ctypes.c_uint32, ctypes.c_uint64], None)
    self._cmd_bind_desc_sets = make_fn(self._tbl["vkCmdBindDescriptorSets"],
      [CVP, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, CVP,
       ctypes.c_uint32, CVP], None)
    self._cmd_dispatch = make_fn(self._tbl["vkCmdDispatch"],
      [CVP, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32], None)
    self._cmd_pipeline_barrier = make_fn(self._tbl["vkCmdPipelineBarrier"],
      [CVP, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, CVP,
       ctypes.c_uint32, CVP, ctypes.c_uint32, CVP], None)
    self._queue_submit = make_fn(self._tbl["vkQueueSubmit"],
      [CVP, ctypes.c_uint32, CVP, ctypes.c_uint64], ctypes.c_int32)
    self._queue_wait_idle = make_fn(self._tbl["vkQueueWaitIdle"],
      [CVP], ctypes.c_int32)
    self._create_fence = make_fn(self._tbl["vkCreateFence"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_fence = make_fn(self._tbl["vkDestroyFence"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._wait_for_fences = make_fn(self._tbl["vkWaitForFences"],
      [CVP, ctypes.c_uint32, CVP, ctypes.c_uint32, ctypes.c_uint64], ctypes.c_int32)
    self._reset_fences = make_fn(self._tbl["vkResetFences"],
      [CVP, ctypes.c_uint32, CVP], ctypes.c_int32)
    self._create_desc_pool = make_fn(self._tbl["vkCreateDescriptorPool"],
      [CVP, CVP, CVP, CVP], ctypes.c_int32)
    self._destroy_desc_pool = make_fn(self._tbl["vkDestroyDescriptorPool"],
      [CVP, ctypes.c_uint64, CVP], None)
    self._allocate_desc_sets = make_fn(self._tbl["vkAllocateDescriptorSets"],
      [CVP, CVP, CVP], ctypes.c_int32)
    self._update_desc_sets = make_fn(self._tbl["vkUpdateDescriptorSets"],
      [CVP, ctypes.c_uint32, CVP, ctypes.c_uint32, CVP], None)

    # Create logical device
    queue_priority = ctypes.c_float(1.0)
    queue_create_info = VkDeviceQueueCreateInfo(
      sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, pNext=None, flags=0,
      queueFamilyIndex=self.queue_family_index, queueCount=1,
      pQueuePriorities=ctypes.pointer(queue_priority),
    )
    device_create_info = VkDeviceCreateInfo(
      sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext=None, flags=0,
      queueCreateInfoCount=1,
      pQueueCreateInfos=ctypes.pointer(queue_create_info),
      enabledLayerCount=0, ppEnabledLayerNames=None,
      enabledExtensionCount=0, ppEnabledExtensionNames=None,
      pEnabledFeatures=None,
    )
    self.device = VkDevice()
    r = self._create_device(self.physical_device, ctypes.pointer(device_create_info), None, ctypes.pointer(self.device))
    if r != VK_SUCCESS:
      raise RuntimeError(f"vkCreateDevice failed: {r}")

    # Get queue
    self.queue = VkQueue()
    self._get_device_queue(self.device, self.queue_family_index, 0, ctypes.pointer(self.queue))

    # Create command pool
    pool_info = VkCommandPoolCreateInfo(
      sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, pNext=None,
      flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      queueFamilyIndex=self.queue_family_index,
    )
    self.command_pool = VkCommandPool()
    r = self._create_command_pool(self.device, ctypes.pointer(pool_info), None, ctypes.pointer(self.command_pool))
    if r != VK_SUCCESS:
      raise RuntimeError(f"vkCreateCommandPool failed: {r}")

    # Allocator and program imports (available for the outer tinygrad device)
    from tinygrad_slang.vulkan.allocator import VulkanAllocator
    from tinygrad_slang.vulkan.program import VulkanProgram
    from tinygrad_slang.renderer import SlangRenderer
    self.allocator_cls = VulkanAllocator
    self.program_cls = VulkanProgram
    self.renderer_cls = SlangRenderer

  def get_memory_type_index(self, type_bits: int, properties: int) -> int:
    for i in range(self.mem_props.memoryTypeCount):
      if (type_bits & (1 << i)) and (self.mem_props.memoryTypes[i].propertyFlags & properties) == properties:
        return i
    raise RuntimeError(f"No memory type found for bits={type_bits} props={properties}")

  def synchronize(self):
    self._queue_wait_idle(self.queue)

  def __del__(self):
    if hasattr(self, '_destroy_command_pool') and hasattr(self, 'command_pool'):
      self._destroy_command_pool(self.device, self.command_pool, None)
    if hasattr(self, '_destroy_device') and hasattr(self, 'device'):
      self._destroy_device(self.device, None)
