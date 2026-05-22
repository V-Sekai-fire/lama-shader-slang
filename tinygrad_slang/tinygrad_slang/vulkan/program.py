import ctypes
from typing import List
from tinygrad_slang.vulkan.bindings import (
  VK_SHADER_STAGE_COMPUTE_BIT, VK_PIPELINE_BIND_POINT_COMPUTE,
  VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
  VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
  VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
  VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
  VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
  VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
  VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
  VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  VK_COMMAND_BUFFER_LEVEL_PRIMARY,
  VK_NULL_HANDLE,
  VkShaderModuleCreateInfo, VkComputePipelineCreateInfo,
  VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo,
  VkPipelineLayoutCreateInfo, VkDescriptorPoolSize, VkDescriptorPoolCreateInfo,
  VkDescriptorSetAllocateInfo, VkWriteDescriptorSet, VkFenceCreateInfo,
  VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkSubmitInfo,
  VkCommandBuffer, VkDescriptorSet, VkPipeline,
  VkPipelineLayout, VkDescriptorSetLayout, VkFence, VkShaderModule,
  VkDescriptorPool,
)

class VulkanProgram:
  def __init__(self, device, name: str, lib: bytes, **kwargs):
    self.device = device
    self.name = name
    self.lib = lib

    # Create shader module from SPIR-V
    spv_data = (ctypes.c_uint32 * (len(lib) // 4)).from_buffer_copy(lib)
    sm_info = VkShaderModuleCreateInfo(
      sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, pNext=None, flags=0,
      codeSize=len(lib), pCode=ctypes.addressof(spv_data),
    )
    self.shader_module = VkShaderModule()
    r = device._create_shader_module(device.device, ctypes.pointer(sm_info), None, ctypes.pointer(self.shader_module))
    if r != 0:
      raise RuntimeError(f"vkCreateShaderModule failed: {r}")

    # Descriptor set layout - generic with up to 16 storage buffers
    bindings = (VkDescriptorSetLayoutBinding * 16)()
    for i in range(16):
      bindings[i] = VkDescriptorSetLayoutBinding(
        binding=i, descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1, stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,
        pImmutableSamplers=None,
      )

    dsl_info = VkDescriptorSetLayoutCreateInfo(
      sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext=None, flags=0,
      bindingCount=16, pBindings=bindings,
    )
    self.desc_set_layout = VkDescriptorSetLayout()
    r = device._create_desc_set_layout(device.device, ctypes.pointer(dsl_info), None, ctypes.pointer(self.desc_set_layout))
    if r != 0:
      raise RuntimeError(f"vkCreateDescriptorSetLayout failed: {r}")

    # Pipeline layout
    pl_info = VkPipelineLayoutCreateInfo(
      sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, pNext=None, flags=0,
      setLayoutCount=1, pSetLayouts=ctypes.pointer(self.desc_set_layout),
      pushConstantRangeCount=0, pPushConstantRanges=None,
    )
    self.pipeline_layout = VkPipelineLayout()
    r = device._create_pipeline_layout(device.device, ctypes.pointer(pl_info), None, ctypes.pointer(self.pipeline_layout))
    if r != 0:
      raise RuntimeError(f"vkCreatePipelineLayout failed: {r}")

    # Compute pipeline
    stage = VkComputePipelineCreateInfo.VkPipelineShaderStageCreateInfo(
      sType=18,  # VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
      pNext=None, flags=0,
      stage=VK_SHADER_STAGE_COMPUTE_BIT, module=self.shader_module,
      pName=b"main", pSpecializationInfo=None,
    )
    cp_info = VkComputePipelineCreateInfo(
      sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, pNext=None, flags=0,
      stage=stage, layout=self.pipeline_layout,
      basePipelineHandle=VK_NULL_HANDLE, basePipelineIndex=-1,
    )
    self.pipeline = VkPipeline()
    r = device._create_compute_pipelines(device.device, VK_NULL_HANDLE, 1, ctypes.pointer(cp_info), None, ctypes.pointer(self.pipeline))
    if r != 0:
      raise RuntimeError(f"vkCreateComputePipelines failed: {r}")

    # Descriptor pool
    pool_sizes = (VkDescriptorPoolSize * 1)()
    pool_sizes[0] = VkDescriptorPoolSize(type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=16)
    dp_info = VkDescriptorPoolCreateInfo(
      sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, pNext=None, flags=0,
      maxSets=1, poolSizeCount=1, pPoolSizes=pool_sizes,
    )
    self.desc_pool = VkDescriptorPool()
    r = device._create_desc_pool(device.device, ctypes.pointer(dp_info), None, ctypes.pointer(self.desc_pool))
    if r != 0:
      raise RuntimeError(f"vkCreateDescriptorPool failed: {r}")

    # Fence for synchronization
    fence_info = VkFenceCreateInfo(sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext=None, flags=0)
    self.fence = VkFence()
    r = device._create_fence(device.device, ctypes.pointer(fence_info), None, ctypes.pointer(self.fence))
    if r != 0:
      raise RuntimeError(f"vkCreateFence failed: {r}")

    self.first_run = True

  def __call__(self, *bufs, global_size: tuple[int, int, int] = (1, 1, 1), local_size: tuple[int, int, int] = (1, 1, 1), vals: tuple[int, ...] = (), wait=False, **kw):
    # Allocate command buffer
    alloc_info = VkCommandBufferAllocateInfo(
      sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, pNext=None,
      commandPool=self.device.command_pool, level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      commandBufferCount=1,
    )
    cmd_buf = VkCommandBuffer()
    r = self.device._allocate_command_buffers(self.device.device, ctypes.pointer(alloc_info), ctypes.pointer(cmd_buf))
    if r != 0:
      raise RuntimeError(f"vkAllocateCommandBuffers failed: {r}")

    # Allocate descriptor set
    ds_alloc = VkDescriptorSetAllocateInfo(
      sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pNext=None,
      descriptorPool=self.desc_pool, descriptorSetCount=1,
      pSetLayouts=ctypes.pointer(self.desc_set_layout),
    )
    desc_set = VkDescriptorSet()
    r = self.device._allocate_desc_sets(self.device.device, ctypes.pointer(ds_alloc), ctypes.pointer(desc_set))
    if r != 0:
      raise RuntimeError(f"vkAllocateDescriptorSets failed: {r}")

    # Write descriptor sets for each buffer
    writes = []
    for i, buf in enumerate(bufs):
      if buf is None:
        continue
      # Handle both VulkanBuffer and raw buffer objects
      if hasattr(buf, 'buffer'):
        vk_buf = buf.buffer
      else:
        vk_buf = buf
      db_info = VkWriteDescriptorSet.VkDescriptorBufferInfo(buffer=vk_buf, offset=0, range=buf.size if hasattr(buf, 'size') else 0)
      write = VkWriteDescriptorSet(
        sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, pNext=None,
        dstSet=desc_set, dstBinding=i, dstArrayElement=0,
        descriptorCount=1, descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        pImageInfo=None, pBufferInfo=ctypes.pointer(db_info), pTexelBufferView=None,
      )
      writes.append(write)

    if writes:
      writes_arr = (VkWriteDescriptorSet * len(writes))()
      for i, w in enumerate(writes):
        writes_arr[i] = w
      self.device._update_desc_sets(self.device.device, len(writes), writes_arr, 0, None)

    # Begin command buffer
    begin_info = VkCommandBufferBeginInfo(
      sType=42,  # VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
      pNext=None, flags=0, pInheritanceInfo=None,
    )
    r = self.device._begin_command_buffer(cmd_buf, ctypes.pointer(begin_info))
    if r != 0:
      raise RuntimeError(f"vkBeginCommandBuffer failed: {r}")

    # Bind pipeline and descriptors
    self.device._cmd_bind_pipeline(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
    self.device._cmd_bind_desc_sets(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline_layout,
      0, 1, ctypes.pointer(desc_set), 0, None)

    # Dispatch
    self.device._cmd_dispatch(cmd_buf, global_size[0], global_size[1], global_size[2])

    # End command buffer
    r = self.device._end_command_buffer(cmd_buf)
    if r != 0:
      raise RuntimeError(f"vkEndCommandBuffer failed: {r}")

    # Submit
    submit_info = VkSubmitInfo(
      sType=4,  # VK_STRUCTURE_TYPE_SUBMIT_INFO
      pNext=None,
      waitSemaphoreCount=0, pWaitSemaphores=None, pWaitDstStageMask=None,
      commandBufferCount=1, pCommandBuffers=ctypes.pointer(cmd_buf),
      signalSemaphoreCount=0, pSignalSemaphores=None,
    )
    r = self.device._queue_submit(self.device.queue, 1, ctypes.pointer(submit_info), self.fence)
    if r != 0:
      raise RuntimeError(f"vkQueueSubmit failed: {r}")

    if wait:
      r = self.device._wait_for_fences(self.device.device, 1, ctypes.pointer(self.fence), 1, ctypes.c_uint64(0xFFFFFFFFFFFFFFFF))
      if r != 0:
        raise RuntimeError(f"vkWaitForFences failed: {r}")
      self.device._reset_fences(self.device.device, 1, ctypes.pointer(self.fence))

    # Free command buffer
    self.device._free_command_buffers(self.device.device, self.device.command_pool, 1, ctypes.pointer(cmd_buf))

    self.first_run = False
    return 0.0
