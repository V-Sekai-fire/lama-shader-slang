import ctypes, ctypes.util
from typing import Any

# Load Vulkan loader
_vk_path = ctypes.util.find_library("vulkan") or ctypes.util.find_library("MoltenVK")
if _vk_path is None:
  import sys, os
  if sys.platform == "darwin":
    # Search common MoltenVK locations on macOS
    _candidates = [
      "/opt/homebrew/lib/libMoltenVK.dylib",
      "/usr/local/lib/libMoltenVK.dylib",
      os.path.expanduser("~/VulkanSDK/macOS/lib/libMoltenVK.dylib"),
    ]
    _vk_path = next((p for p in _candidates if os.path.exists(p)), None)
    if _vk_path is None:
      _vk_path = "libMoltenVK.dylib"
  else:
    _vk_path = "libvulkan.so.1"
_vk_lib = ctypes.CDLL(_vk_path)

# --- Basic types ---
c_void_p = ctypes.c_void_p
c_uint32 = ctypes.c_uint32
c_int32 = ctypes.c_int32
c_uint64 = ctypes.c_uint64
c_size_t = ctypes.c_size_t

VK_DEFINE_HANDLE = lambda name: type(name, (ctypes.Structure,), {})
VK_DEFINE_NON_DISPATCHABLE_HANDLE = lambda name: ctypes.c_uint64

# Use c_void_p for dispatchable handles to avoid libffi struct issues on macOS ARM64
VkInstance = c_void_p
VkPhysicalDevice = c_void_p
VkDevice = c_void_p
VkQueue = c_void_p
VkCommandPool = c_uint64
VkCommandBuffer = c_void_p
VkBuffer = c_uint64
VkDeviceMemory = c_uint64
VkShaderModule = c_uint64
VkDescriptorSetLayout = c_uint64
VkPipelineLayout = c_uint64
VkPipeline = c_uint64
VkDescriptorPool = c_uint64
VkDescriptorSet = c_uint64
VkFence = c_uint64
VkSemaphore = c_uint64

VK_SUCCESS = 0
VK_ERROR_INITIALIZATION_FAILED = -3
VK_ERROR_EXTENSION_NOT_PRESENT = -7
VK_ERROR_FEATURE_NOT_PRESENT = -8
VK_ERROR_OUT_OF_DEVICE_MEMORY = -6
VK_ERROR_OUT_OF_HOST_MEMORY = -1
VK_NULL_HANDLE = 0

# --- Enums ---
VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 2
VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 3
VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12
VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30
VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29
VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16
VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39
VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40
VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 50
VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34
VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES = 1000207001
VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO = 1000207002
VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO = 1000207003
VK_STRUCTURE_TYPE_MEMORY_BARRIER = 6
VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER = 17

VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 1
VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 2

VK_QUEUE_COMPUTE_BIT = 0x00000002
VK_QUEUE_GRAPHICS_BIT = 0x00000001
VK_QUEUE_TRANSFER_BIT = 0x00000004

VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004
VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008

VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020
VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT = 0x00000010
VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001
VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002
VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000

VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020

VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6

VK_PIPELINE_STAGE_TRANSFER_BIT = 0x00001000
VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800
VK_ACCESS_TRANSFER_WRITE_BIT = 0x00000800
VK_ACCESS_TRANSFER_READ_BIT = 0x00004000
VK_ACCESS_SHADER_WRITE_BIT = 0x00000040
VK_ACCESS_SHADER_READ_BIT = 0x00000020

VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002

VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 0x00000001

VK_PIPELINE_BIND_POINT_COMPUTE = 1

VK_FENCE_CREATE_SIGNALED_BIT = 0x00000001

VK_API_VERSION_1_0 = 0x00400000
VK_API_VERSION_1_1 = 0x00401000
VK_API_VERSION_1_2 = 0x00402000

# --- Structures ---
class VkApplicationInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("pApplicationName", ctypes.c_char_p), ("applicationVersion", c_uint32),
    ("pEngineName", ctypes.c_char_p), ("engineVersion", c_uint32),
    ("apiVersion", c_uint32),
  ]

class VkInstanceCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("flags", c_uint32),
    ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
    ("enabledLayerCount", c_uint32),
    ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
    ("enabledExtensionCount", c_uint32),
    ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
  ]

class VkPhysicalDeviceProperties(ctypes.Structure):
  _fields_ = [
    ("apiVersion", c_uint32), ("driverVersion", c_uint32), ("vendorID", c_uint32), ("deviceID", c_uint32),
    ("deviceType", c_uint32),
    ("deviceName", ctypes.c_char * 256),
    ("pipelineCacheUUID", ctypes.c_ubyte * 16),
    ("limits", ctypes.c_ubyte * 256),  # VkPhysicalDeviceLimits ~ 256 bytes
    ("sparseProperties", ctypes.c_ubyte * 28),  # VkPhysicalDeviceSparseProperties
  ]

class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
  class VkMemoryType(ctypes.Structure):
    _fields_ = [("propertyFlags", c_uint32), ("heapIndex", c_uint32)]
  class VkMemoryHeap(ctypes.Structure):
    _fields_ = [("size", c_uint64), ("flags", c_uint32)]
  _fields_ = [
    ("memoryTypeCount", c_uint32),
    ("memoryTypes", VkMemoryType * 32),
    ("memoryHeapCount", c_uint32),
    ("memoryHeaps", VkMemoryHeap * 16),
  ]

class VkQueueFamilyProperties(ctypes.Structure):
  _fields_ = [
    ("queueFlags", c_uint32), ("queueCount", c_uint32), ("timestampValidBits", c_uint32),
    ("minImageTransferGranularity", ctypes.c_ubyte * 12),
  ]

class VkDeviceQueueCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("queueFamilyIndex", c_uint32), ("queueCount", c_uint32),
    ("pQueuePriorities", ctypes.POINTER(ctypes.c_float)),
  ]

class VkPhysicalDeviceFeatures(ctypes.Structure):
  _fields_ = [(name, ctypes.c_uint32) for name in [
    "robustBufferAccess", "fullDrawIndexUint32", "imageCubeArray", "independentBlend",
    "geometryShader", "tessellationShader", "sampleRateShading", "dualSrcBlend",
    "logicOp", "multiDrawIndirect", "drawIndirectFirstInstance", "depthClamp",
    "depthBiasClamp", "fillModeNonSolid", "wideLines", "largePoints",
    "alphaToOne", "multiViewport", "samplerAnisotropy", "textureCompressionETC2",
    "textureCompressionASTC_LDR", "textureCompressionBC", "occlusionQueryPrecise",
    "pipelineStatisticsQuery", "vertexPipelineStoresAndAtomics", "fragmentStoresAndAtomics",
    "shaderTessellationAndGeometryPointSize", "shaderImageGatherExtended", "shaderStorageImageExtendedFormats",
    "shaderStorageImageMultisample", "shaderStorageImageReadWithoutFormat", "shaderStorageImageWriteWithoutFormat",
    "shaderUniformBufferArrayDynamicIndexing", "shaderSampledImageArrayDynamicIndexing", "shaderStorageBufferArrayDynamicIndexing",
    "shaderStorageImageArrayDynamicIndexing", "shaderClipDistance", "shaderCullDistance", "shaderFloat64",
    "shaderInt64", "shaderInt16", "shaderResourceResidency", "shaderResourceMinLod", "sparseBinding",
    "sparseResidencyBuffer", "sparseResidencyImage2D", "sparseResidencyImage3D", "sparseResidency2Samples",
    "sparseResidency4Samples", "sparseResidency8Samples", "sparseResidency16Samples", "sparseResidencyAliased",
    "variableMultisampleRate", "inheritedQueries",
  ]]

class VkDeviceCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("queueCreateInfoCount", c_uint32),
    ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
    ("enabledLayerCount", c_uint32),
    ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
    ("enabledExtensionCount", c_uint32),
    ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
    ("pEnabledFeatures", ctypes.POINTER(VkPhysicalDeviceFeatures)),
  ]

class VkBufferCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("size", c_uint64), ("usage", c_uint32), ("sharingMode", c_uint32),
    ("queueFamilyIndexCount", c_uint32),
    ("pQueueFamilyIndices", ctypes.POINTER(c_uint32)),
  ]

class VkMemoryRequirements(ctypes.Structure):
  _fields_ = [
    ("size", c_uint64), ("alignment", c_uint64), ("memoryTypeBits", c_uint32),
  ]

class VkMemoryAllocateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("allocationSize", c_uint64), ("memoryTypeIndex", c_uint32),
  ]

class VkDescriptorSetLayoutBinding(ctypes.Structure):
  _fields_ = [
    ("binding", c_uint32), ("descriptorType", c_uint32), ("descriptorCount", c_uint32),
    ("stageFlags", c_uint32), ("pImmutableSamplers", c_void_p),
  ]

class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("bindingCount", c_uint32),
    ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding)),
  ]

class VkPipelineLayoutCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("setLayoutCount", c_uint32),
    ("pSetLayouts", ctypes.POINTER(VkDescriptorSetLayout)),
    ("pushConstantRangeCount", c_uint32),
    ("pPushConstantRanges", c_void_p),
  ]

class VkShaderModuleCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("codeSize", c_size_t), ("pCode", ctypes.c_void_p),
  ]

class VkComputePipelineCreateInfo(ctypes.Structure):
  class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [
      ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
      ("stage", c_uint32), ("module", VkShaderModule),
      ("pName", ctypes.c_char_p), ("pSpecializationInfo", c_void_p),
    ]
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("stage", VkPipelineShaderStageCreateInfo),
    ("layout", VkPipelineLayout), ("basePipelineHandle", VkPipeline),
    ("basePipelineIndex", c_int32),
  ]

class VkCommandPoolCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("queueFamilyIndex", c_uint32),
  ]

class VkCommandBufferAllocateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("commandPool", VkCommandPool), ("level", c_uint32),
    ("commandBufferCount", c_uint32),
  ]

class VkDescriptorPoolSize(ctypes.Structure):
  _fields_ = [
    ("type", c_uint32), ("descriptorCount", c_uint32),
  ]

class VkDescriptorPoolCreateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
    ("maxSets", c_uint32), ("poolSizeCount", c_uint32),
    ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize)),
  ]

class VkDescriptorSetAllocateInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("descriptorPool", VkDescriptorPool),
    ("descriptorSetCount", c_uint32),
    ("pSetLayouts", ctypes.POINTER(VkDescriptorSetLayout)),
  ]

class VkWriteDescriptorSet(ctypes.Structure):
  class VkDescriptorBufferInfo(ctypes.Structure):
    _fields_ = [("buffer", VkBuffer), ("offset", c_uint64), ("range", c_uint64)]
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("dstSet", VkDescriptorSet), ("dstBinding", c_uint32), ("dstArrayElement", c_uint32),
    ("descriptorCount", c_uint32), ("descriptorType", c_uint32),
    ("pImageInfo", c_void_p), ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
    ("pTexelBufferView", c_void_p),
  ]

class VkFenceCreateInfo(ctypes.Structure):
  _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32)]

class VkCommandBufferBeginInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("pInheritanceInfo", c_void_p),
  ]

class VkSubmitInfo(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("waitSemaphoreCount", c_uint32), ("pWaitSemaphores", ctypes.POINTER(VkSemaphore)),
    ("pWaitDstStageMask", ctypes.POINTER(c_uint32)),
    ("commandBufferCount", c_uint32), ("pCommandBuffers", ctypes.POINTER(VkCommandBuffer)),
    ("signalSemaphoreCount", c_uint32), ("pSignalSemaphores", ctypes.POINTER(VkSemaphore)),
  ]

class VkBufferMemoryBarrier(ctypes.Structure):
  _fields_ = [
    ("sType", c_uint32), ("pNext", c_void_p),
    ("srcAccessMask", c_uint32), ("dstAccessMask", c_uint32),
    ("srcQueueFamilyIndex", c_uint32), ("dstQueueFamilyIndex", c_uint32),
    ("buffer", VkBuffer), ("offset", c_uint64), ("size", c_uint64),
  ]

# --- Function prototypes ---
# Global level
vkCreateInstance = _vk_lib.vkCreateInstance
vkCreateInstance.argtypes = [ctypes.POINTER(VkInstanceCreateInfo), c_void_p, ctypes.POINTER(VkInstance)]
vkCreateInstance.restype = c_int32

vkEnumeratePhysicalDevices = _vk_lib.vkEnumeratePhysicalDevices
vkEnumeratePhysicalDevices.argtypes = [VkInstance, ctypes.POINTER(c_uint32), ctypes.POINTER(VkPhysicalDevice)]
vkEnumeratePhysicalDevices.restype = c_int32

vkGetPhysicalDeviceProperties = _vk_lib.vkGetPhysicalDeviceProperties
vkGetPhysicalDeviceProperties.argtypes = [VkPhysicalDevice, ctypes.POINTER(VkPhysicalDeviceProperties)]
vkGetPhysicalDeviceProperties.restype = None

vkGetPhysicalDeviceMemoryProperties = _vk_lib.vkGetPhysicalDeviceMemoryProperties
vkGetPhysicalDeviceMemoryProperties.argtypes = [VkPhysicalDevice, ctypes.POINTER(VkPhysicalDeviceMemoryProperties)]
vkGetPhysicalDeviceMemoryProperties.restype = None

vkGetPhysicalDeviceQueueFamilyProperties = _vk_lib.vkGetPhysicalDeviceQueueFamilyProperties
vkGetPhysicalDeviceQueueFamilyProperties.argtypes = [VkPhysicalDevice, ctypes.POINTER(c_uint32), ctypes.POINTER(VkQueueFamilyProperties)]
vkGetPhysicalDeviceQueueFamilyProperties.restype = None

def _get_instance_proc_addr(instance, name):
  fn = _vk_lib.vkGetInstanceProcAddr(instance, name.encode())
  if fn is None:
    raise RuntimeError(f"vkGetInstanceProcAddr returned NULL for {name}")
  return fn

def get_device_table(instance, device):
  """Returns a dict of Vulkan device-level function pointers."""
  gipa = _vk_lib.vkGetInstanceProcAddr
  gipa.restype = c_void_p
  gipa.argtypes = [VkInstance, ctypes.c_char_p]

  dpa_name = gipa(instance, b"vkGetDeviceProcAddr")
  if not dpa_name:
    raise RuntimeError("vkGetDeviceProcAddr not found")

  # We can't easily cast to a function pointer via ctypes without knowing the signature,
  # so instead we'll use vkGetInstanceProcAddr for all known device functions.
  # This works because vkGetInstanceProcAddr can return device-level functions too.

  tbl = {}
  names = [
    "vkCreateDevice", "vkDestroyDevice", "vkGetDeviceQueue",
    "vkCreateBuffer", "vkDestroyBuffer", "vkGetBufferMemoryRequirements",
    "vkAllocateMemory", "vkFreeMemory", "vkBindBufferMemory", "vkMapMemory", "vkUnmapMemory", "vkFlushMappedMemoryRanges", "vkInvalidateMappedMemoryRanges",
    "vkCreateShaderModule", "vkDestroyShaderModule",
    "vkCreateDescriptorSetLayout", "vkDestroyDescriptorSetLayout",
    "vkCreatePipelineLayout", "vkDestroyPipelineLayout",
    "vkCreateComputePipelines", "vkDestroyPipeline",
    "vkCreateCommandPool", "vkDestroyCommandPool", "vkAllocateCommandBuffers", "vkFreeCommandBuffers", "vkResetCommandBuffer",
    "vkCreateDescriptorPool", "vkDestroyDescriptorPool", "vkAllocateDescriptorSets", "vkFreeDescriptorSets",
    "vkUpdateDescriptorSets",
    "vkCreateFence", "vkDestroyFence", "vkWaitForFences", "vkResetFences",
    "vkBeginCommandBuffer", "vkEndCommandBuffer",
    "vkCmdBindPipeline", "vkCmdBindDescriptorSets", "vkCmdDispatch",
    "vkCmdPipelineBarrier", "vkQueueSubmit", "vkQueueWaitIdle",
    "vkDeviceWaitIdle",
  ]
  for n in names:
    fn_ptr = gipa(instance, n.encode())
    if fn_ptr:
      tbl[n] = fn_ptr
  return tbl
