// vbrotli host runtime: small Vulkan error-checking helpers (private to src/host).
#pragma once

#include "vk_context.h"

namespace vbr {

// Human-readable name for a VkResult ("VK_ERROR_DEVICE_LOST", ...).
const char* result_name(VkResult result);

// Throws VulkanError whose what() contains the call name and the VkResult name.
void throw_vulkan_error(VkResult result, const char* call);

inline void check(VkResult result, const char* call) {
  if (result != VK_SUCCESS) throw_vulkan_error(result, call);
}

}  // namespace vbr