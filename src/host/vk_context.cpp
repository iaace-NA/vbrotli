// vbrotli host runtime: headless Vulkan 1.3 compute context. See vk_context.h for the contract.
#include "vk_context.h"

#include "staging_ring.h"
#include "vk_util.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include <unistd.h>  // getpid (pipeline cache temporary file)

#ifndef VBR_SHADER_DIR
#define VBR_SHADER_DIR ""
#endif

#ifdef VBR_EMBED_SHADERS
// Build-time embedded SPIR-V (CMake option VBR_EMBED_SHADERS: generated embedded_spv.S +
// embedded_spv_table.cpp, one entry per shader registered with vbr_add_shaders()).
struct VbrEmbeddedSpv {
  const char* name;  // file name, e.g. "bitpack.spv"
  const unsigned char* begin;
  const unsigned char* end;
};
extern "C" const VbrEmbeddedSpv vbr_embedded_spv[];
extern "C" const unsigned vbr_embedded_spv_count;
#endif

namespace vbr {
namespace {

constexpr uint32_t kApiVersion = VK_MAKE_VERSION(1, 3, 0);
constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
constexpr uint64_t kMiB = 1024ull * 1024ull;

// VBR_MAX_VRAM_MB: device-memory cap in decimal MiB. Unset, empty or 0 = no cap (returns 0).
uint64_t read_memory_budget_bytes() {
  const char* env = std::getenv("VBR_MAX_VRAM_MB");
  if (env == nullptr || *env == '\0') return 0;
  return std::strtoull(env, nullptr, 10) * kMiB;
}

// Budget-violation message, shared by every allocation site.
[[noreturn]] void throw_budget_exceeded(uint64_t requested_bytes, uint64_t in_use_bytes,
                                        uint64_t cap_bytes) {
  throw std::runtime_error("VBR_MAX_VRAM_MB budget exceeded: requested " +
                           std::to_string(requested_bytes / kMiB) + " MiB, in use " +
                           std::to_string(in_use_bytes / kMiB) + " MiB, cap " +
                           std::to_string(cap_bytes / kMiB) + " MiB");
}

constexpr VkSubgroupFeatureFlags kRequiredSubgroupOps =
    VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
    VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;

bool has_instance_extension(const char* name) {
  uint32_t count = 0;
  if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS) return false;
  std::vector<VkExtensionProperties> exts(count);
  if (count != 0 &&
      vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data()) != VK_SUCCESS) {
    return false;
  }
  for (const VkExtensionProperties& e : exts) {
    if (std::strcmp(e.extensionName, name) == 0) return true;
  }
  return false;
}

bool has_device_extension(VkPhysicalDevice physical_device, const char* name) {
  uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, nullptr) !=
      VK_SUCCESS) {
    return false;
  }
  std::vector<VkExtensionProperties> exts(count);
  if (count != 0 &&
      vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, exts.data()) !=
          VK_SUCCESS) {
    return false;
  }
  for (const VkExtensionProperties& e : exts) {
    if (std::strcmp(e.extensionName, name) == 0) return true;
  }
  return false;
}

// Sum of DEVICE_LOCAL heap sizes (a heap counted once even if it hosts several types).
VkDeviceSize device_local_bytes(VkPhysicalDevice physical_device) {
  VkPhysicalDeviceMemoryProperties memory{};
  vkGetPhysicalDeviceMemoryProperties(physical_device, &memory);
  VkDeviceSize total = 0;
  for (uint32_t heap = 0; heap < memory.memoryHeapCount; ++heap) {
    for (uint32_t type = 0; type < memory.memoryTypeCount; ++type) {
      if (memory.memoryTypes[type].heapIndex == heap &&
          (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
        total += memory.memoryHeaps[heap].size;
        break;
      }
    }
  }
  return total;
}

// Subgroup support: VkPhysicalDeviceVulkan11Properties carries subgroupSize /
// subgroupSupportedStages / subgroupSupportedOperations; VkPhysicalDeviceVulkan13Properties
// carries min/max subgroup size. Both are chained into VkPhysicalDeviceProperties2.
struct SubgroupInfo {
  VkPhysicalDeviceVulkan11Properties properties_11{};
  VkPhysicalDeviceVulkan13Properties properties_13{};
};

SubgroupInfo query_subgroup_info(VkPhysicalDevice physical_device) {
  SubgroupInfo info;
  info.properties_11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
  info.properties_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
  info.properties_11.pNext = &info.properties_13;
  VkPhysicalDeviceProperties2 properties_2{};
  properties_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  properties_2.pNext = &info.properties_11;
  vkGetPhysicalDeviceProperties2(physical_device, &properties_2);
  return info;
}

std::vector<VkQueueFamilyProperties> query_families(VkPhysicalDevice physical_device) {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  if (count != 0) vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, families.data());
  return families;
}

// Picks the compute queue family: prefer COMPUTE without GRAPHICS, fall back to any COMPUTE.
// Returns UINT32_MAX if the device has no compute family.
uint32_t pick_compute_family(const std::vector<VkQueueFamilyProperties>& families) {
  int fallback = -1;
  for (size_t i = 0; i < families.size(); ++i) {
    const VkQueueFlags flags = families[i].queueFlags;
    if ((flags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
    if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0) return static_cast<uint32_t>(i);
    if (fallback < 0) fallback = static_cast<int>(i);
  }
  return fallback >= 0 ? static_cast<uint32_t>(fallback) : UINT32_MAX;
}

struct Candidate {
  VkPhysicalDevice handle = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties properties{};
  std::vector<std::string> missing;
  VkDeviceSize device_local = 0;
  uint32_t queue_family = UINT32_MAX;
};

void evaluate_candidate(VkPhysicalDevice physical_device, Candidate& candidate) {
  candidate.handle = physical_device;
  vkGetPhysicalDeviceProperties(physical_device, &candidate.properties);

  VkPhysicalDeviceVulkan11Features features_11{};
  features_11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  VkPhysicalDeviceVulkan12Features features_12{};
  features_12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  VkPhysicalDeviceVulkan13Features features_13{};
  features_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  features_11.pNext = &features_12;
  features_12.pNext = &features_13;
  VkPhysicalDeviceFeatures2 features_2{};
  features_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features_2.pNext = &features_11;
  vkGetPhysicalDeviceFeatures2(physical_device, &features_2);

  auto need = [&](bool ok, const char* what) {
    if (!ok) candidate.missing.emplace_back(what);
  };
  need(candidate.properties.apiVersion >= kApiVersion, "Vulkan 1.3 core");
  need(features_2.features.shaderInt64, "shaderInt64");
  need(features_2.features.shaderInt16, "shaderInt16");
  need(features_11.storageBuffer16BitAccess, "storageBuffer16BitAccess (Vulkan 1.1)");
  need(features_12.bufferDeviceAddress, "bufferDeviceAddress (Vulkan 1.2)");
  need(features_12.timelineSemaphore, "timelineSemaphore (Vulkan 1.2)");
  need(features_12.shaderInt8, "shaderInt8 (Vulkan 1.2)");
  need(features_12.storageBuffer8BitAccess, "storageBuffer8BitAccess (Vulkan 1.2)");
  need(features_12.scalarBlockLayout, "scalarBlockLayout (Vulkan 1.2)");
  need(features_13.synchronization2, "synchronization2 (Vulkan 1.3)");
  need(features_13.maintenance4, "maintenance4 (Vulkan 1.3)");
  need(features_13.subgroupSizeControl, "subgroupSizeControl (Vulkan 1.3)");
  need(features_13.computeFullSubgroups, "computeFullSubgroups (Vulkan 1.3)");

  const std::vector<VkQueueFamilyProperties> families = query_families(physical_device);
  candidate.queue_family = pick_compute_family(families);
  if (candidate.queue_family == UINT32_MAX) {
    candidate.missing.emplace_back("queue family with VK_QUEUE_COMPUTE_BIT");
  } else {
    const SubgroupInfo subgroup = query_subgroup_info(physical_device);
    const VkSubgroupFeatureFlags ops = subgroup.properties_11.subgroupSupportedOperations;
    need((ops & kRequiredSubgroupOps) == kRequiredSubgroupOps,
         "subgroup operations {BASIC, VOTE, ARITHMETIC, BALLOT, SHUFFLE, SHUFFLE_RELATIVE}");
    need((subgroup.properties_11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0,
         "subgroup support in COMPUTE stage");
  }

  candidate.device_local = device_local_bytes(physical_device);
}

// DISCRETE > INTEGRATED > VIRTUAL > CPU, then largest DEVICE_LOCAL heap.
// (Raw VkPhysicalDeviceType values are NOT ordered by preference: OTHER=0, INTEGRATED=1,
// DISCRETE=2, VIRTUAL=3, CPU=4 — so rank explicitly.)
int device_type_rank(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
    default: return 0;
  }
}

bool better_candidate(const Candidate& a, const Candidate& b) {
  const int rank_a = device_type_rank(a.properties.deviceType);
  const int rank_b = device_type_rank(b.properties.deviceType);
  if (rank_a != rank_b) return rank_a > rank_b;
  return a.device_local > b.device_local;
}

std::string describe_candidates(const std::vector<Candidate>& candidates) {
  std::string message = "no Vulkan device meets the vbrotli requirements:";
  for (const Candidate& candidate : candidates) {
    message += "\n  " + std::string(candidate.properties.deviceName) + ": ";
    if (candidate.missing.empty()) {
      message += "(meets requirements but was not selected)";
    } else {
      for (size_t i = 0; i < candidate.missing.size(); ++i) {
        message += (i == 0 ? "" : ", ");
        message += "missing " + candidate.missing[i];
      }
    }
  }
  return message;
}

VkPhysicalDevice select_device(VkInstance instance, const ContextOptions& opts) {
  uint32_t count = 0;
  check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
  if (count == 0) throw std::runtime_error("no Vulkan physical devices found");
  std::vector<VkPhysicalDevice> devices(count);
  check(vkEnumeratePhysicalDevices(instance, &count, devices.data()),
        "vkEnumeratePhysicalDevices");

  int forced = opts.device_index;
  if (const char* env = std::getenv("VBR_DEVICE_INDEX"); env != nullptr && *env != '\0') {
    forced = std::atoi(env);
  }

  std::vector<Candidate> candidates(devices.size());
  if (forced >= 0) {
    if (static_cast<size_t>(forced) >= devices.size()) {
      throw std::runtime_error("device index " + std::to_string(forced) +
                               " out of range (only " + std::to_string(devices.size()) +
                               " device(s) visible)");
    }
    evaluate_candidate(devices[static_cast<size_t>(forced)], candidates[static_cast<size_t>(forced)]);
    const Candidate& candidate = candidates[static_cast<size_t>(forced)];
    if (!candidate.missing.empty()) {
      std::string message = "forced device " + std::string(candidate.properties.deviceName) +
                            " does not meet the requirements:";
      for (const std::string& missing : candidate.missing) message += "\n  missing " + missing;
      throw std::runtime_error(message);
    }
    return candidate.handle;
  }

  for (size_t i = 0; i < devices.size(); ++i) evaluate_candidate(devices[i], candidates[i]);

  const Candidate* best = nullptr;
  for (const Candidate& candidate : candidates) {
    if (!candidate.missing.empty()) continue;
    if (best == nullptr || better_candidate(candidate, *best)) best = &candidate;
  }
  if (best == nullptr) throw std::runtime_error(describe_candidates(candidates));
  return best->handle;
}

// Builds the device feature-enable chain with exactly the required features.
void build_required_features(VkPhysicalDeviceFeatures2& features_2,
                             VkPhysicalDeviceVulkan11Features& features_11,
                             VkPhysicalDeviceVulkan12Features& features_12,
                             VkPhysicalDeviceVulkan13Features& features_13) {
  features_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features_11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  features_12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  features_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

  features_2.features.shaderInt64 = VK_TRUE;
  features_2.features.shaderInt16 = VK_TRUE;
  features_11.storageBuffer16BitAccess = VK_TRUE;
  features_12.bufferDeviceAddress = VK_TRUE;
  features_12.timelineSemaphore = VK_TRUE;
  features_12.shaderInt8 = VK_TRUE;
  features_12.storageBuffer8BitAccess = VK_TRUE;
  features_12.scalarBlockLayout = VK_TRUE;
  features_13.synchronization2 = VK_TRUE;
  features_13.maintenance4 = VK_TRUE;
  features_13.subgroupSizeControl = VK_TRUE;
  features_13.computeFullSubgroups = VK_TRUE;

  features_2.pNext = &features_11;
  features_11.pNext = &features_12;
  features_12.pNext = &features_13;
}

// User-data for the debug messenger callback (kept out of Context::Impl's private layout).
struct ValidationState {
  uint32_t errors = 0;
};

VKAPI_ATTR VkBool32 VKAPI_CALL debug_messenger_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user_data) {
  auto* state = static_cast<ValidationState*>(user_data);
  if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    std::fprintf(stderr, "[validation %s] %s\n",
                 severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT ? "error" : "warning",
                 data->pMessage != nullptr ? data->pMessage : "(null)");
  }
  if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    ++state->errors;
  }
  return VK_FALSE;
}

VkDeviceAddress buffer_device_address(VkDevice device, VkBuffer buffer) {
  VkBufferDeviceAddressInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  info.buffer = buffer;
  const VkDeviceAddress address = vkGetBufferDeviceAddress(device, &info);
  if (address == 0) {
    throw VulkanError(VK_ERROR_INITIALIZATION_FAILED, "vkGetBufferDeviceAddress returned 0");
  }
  return address;
}

Buffer allocate_buffer(VkDevice device, VmaAllocator allocator, VkDeviceSize size,
                       VkBufferUsageFlags usage, const VmaAllocationCreateInfo& alloc_info) {
  if (size == 0) throw std::invalid_argument("buffer size must be > 0");

  VkBufferCreateInfo buffer_info{};
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.size = size;
  buffer_info.usage = usage;
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationInfo vma_info{};
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation allocation = VK_NULL_HANDLE;
  const VkResult result =
      vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &buffer, &allocation, &vma_info);
  if (result != VK_SUCCESS) {
    throw VulkanError(result,
                      std::string("vmaCreateBuffer failed: ") + result_name(result));
  }

  Buffer out;
  out.buffer = buffer;
  out.allocation = allocation;
  out.size = size;
  out.address = buffer_device_address(device, buffer);
  out.mapped = vma_info.pMappedData;
  return out;
}

// Embedded copy of `path`'s file name, or false (not embedded / embedding off).
bool read_embedded_spirv([[maybe_unused]] const std::string& path,
                         [[maybe_unused]] std::vector<uint32_t>& code) {
#ifdef VBR_EMBED_SHADERS
  const std::string name = std::filesystem::path(path).filename().string();
  for (unsigned i = 0; i < vbr_embedded_spv_count; ++i) {
    const VbrEmbeddedSpv& e = vbr_embedded_spv[i];
    if (name != e.name) continue;
    const size_t bytes = static_cast<size_t>(e.end - e.begin);
    if (bytes % 4 != 0) throw std::runtime_error("embedded SPIR-V size is not a multiple of 4: " + name);
    code.resize(bytes / 4);
    std::memcpy(code.data(), e.begin, bytes);
    return true;
  }
#endif
  return false;
}

std::vector<uint32_t> read_spirv(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    std::vector<uint32_t> code;
    if (read_embedded_spirv(path, code)) return code;
    throw std::runtime_error("cannot open SPIR-V file: " + path +
                             " (shader directory: set VBR_SHADER_DIR, or install the shaders next to "
                             "the executable in shaders/ or ../share/vbrotli/shaders/)");
  }
  const std::streamoff end = file.tellg();
  if (end < 0 || static_cast<uint64_t>(end) % 4 != 0) {
    throw std::runtime_error("SPIR-V file size is not a multiple of 4: " + path);
  }
  std::vector<uint32_t> code(static_cast<size_t>(end) / 4);
  file.seekg(0, std::ios::beg);
  if (!code.empty() &&
      !file.read(reinterpret_cast<char*>(code.data()),
                 static_cast<std::streamsize>(code.size() * sizeof(uint32_t)))) {
    throw std::runtime_error("cannot read SPIR-V file: " + path);
  }
  return code;
}

}  // namespace

// ---------------------------------------------------------------------------
// Context::Impl (defined here; the header only forward-declares it)
// ---------------------------------------------------------------------------
struct Context::Impl {
  ContextOptions opts;

  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  DeviceInfo info;

  VmaAllocator allocator = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkSemaphore timeline = VK_NULL_HANDLE;
  uint64_t timeline_value = 0;
  VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
  size_t pipeline_cache_loaded_bytes = 0;  // bytes read from pipeline_cache_path (0: none)

  std::unique_ptr<StagingRing> upload_ring;
  std::unique_ptr<StagingRing> readback_ring;

  ValidationState validation;
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
  bool validation_on = false;

  // Device-memory budget (VBR_MAX_VRAM_MB; 0 = no cap) and the total size of live buffers
  // created through this context (staging-ring slot buffers included).
  uint64_t memory_budget_bytes = 0;
  uint64_t memory_in_use_bytes = 0;
  // VK_EXT_memory_budget enabled (Context::memory_available_bytes).
  bool memory_budget_ext = false;

  // Synchronization statistics / optional submission timestamps (Context::sync_stats).
  SyncStats sync{};
  bool timing = false;
  VkQueryPool ts_pool = VK_NULL_HANDLE;
  uint32_t ts_valid_bits = 0;  // of the compute queue family (0 = no timestamps)
  double ts_period_ns = 1.0;
  // Query pairs: [0,1] submit_and_wait, then 3 upload-ring slots, then 3 readback-ring slots.
  static constexpr uint32_t kTsQueries = 2 * (1 + 3 + 3);

  void note_alloc() { sync.peak_bytes = std::max(sync.peak_bytes, memory_in_use_bytes); }

  // Queued submissions (Context::submit_queued), oldest first. Query pair q of qts_pool
  // (2 * kMaxQueued queries, created on first use) brackets each one.
  struct Queued {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t value = 0;
    uint32_t q = 0;
    std::chrono::steady_clock::time_point t0;
    std::function<void(double)> done;
  };
  std::deque<Queued> queued;
  uint64_t waited_value = 0;  // highest value wait_queued / submit_and_wait blocked for
  VkQueryPool qts_pool = VK_NULL_HANDLE;
  uint32_t qts_next = 0;

  uint64_t completed_value() const {
    uint64_t v = 0;
    check(vkGetSemaphoreCounterValue(device, timeline, &v), "vkGetSemaphoreCounterValue");
    return v;
  }
  // Retires the queued submissions whose value <= `reached` (in order).
  void retire(uint64_t reached) {
    while (!queued.empty() && queued.front().value <= reached) {
      Queued e = std::move(queued.front());
      queued.pop_front();
      double ms = -1.0;
      if (qts_pool != VK_NULL_HANDLE) {
        uint64_t t[2] = {0, 0};
        if (vkGetQueryPoolResults(device, qts_pool, e.q, 2, sizeof(t), t, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
          const uint64_t mask = ts_valid_bits >= 64 ? ~0ull : ((1ull << ts_valid_bits) - 1);
          ms = double((t[1] - t[0]) & mask) * ts_period_ns * 1e-6;
          if (timing) {
            sync.gpu_ms += ms;
            ++sync.timed_submissions;
          }
        }
      }
      if (ms < 0.0) {
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - e.t0).count();
      }
      vkFreeCommandBuffers(device, command_pool, 1, &e.cmd);
      if (e.done) e.done(ms);
    }
  }

  // Blocks until the timeline reaches `value`; counted as one wait of the given kind.
  void wait_value(uint64_t value, uint64_t& kind, double& kind_ms) {
    VkSemaphoreWaitInfo wait{};
    wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wait.semaphoreCount = 1;
    wait.pSemaphores = &timeline;
    wait.pValues = &value;
    const auto t0 = std::chrono::steady_clock::now();
    const VkResult r = vkWaitSemaphores(device, &wait, UINT64_MAX);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    sync.wait_ms += ms;
    kind_ms += ms;
    ++sync.waits;
    ++kind;
    check(r, "vkWaitSemaphores");
  }

  // Timestamp pair q, q+1 around a command buffer's work (timing on only).
  void ts_begin(VkCommandBuffer cmd, uint32_t q) const {
    if (!timing) return;
    vkCmdResetQueryPool(cmd, ts_pool, q, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ts_pool, q);
  }
  void ts_end(VkCommandBuffer cmd, uint32_t q) const {
    if (!timing) return;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_pool, q + 1);
  }
  // After the submission's wait: accumulate its GPU time.
  void ts_collect(uint32_t q, bool transfer) {
    if (!timing) return;
    uint64_t t[2] = {0, 0};
    const VkResult r = vkGetQueryPoolResults(device, ts_pool, q, 2, sizeof(t), t, sizeof(uint64_t),
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) return;
    const uint64_t mask = ts_valid_bits >= 64 ? ~0ull : ((1ull << ts_valid_bits) - 1);
    const uint64_t ticks = (t[1] - t[0]) & mask;
    const double ms = double(ticks) * ts_period_ns * 1e-6;
    sync.gpu_ms += ms;
    if (transfer) sync.transfer_gpu_ms += ms;
    ++sync.timed_submissions;
  }

  // Staging-ring hooks (wait accounting + optional per-copy timestamps). Query pairs:
  // upload-ring slot s -> 2 + 2s, readback-ring slot s -> 8 + 2s.
  StagingHooks upload_hooks{}, download_hooks{};
  void init_hooks();
};

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
Context::Context() : impl_(std::make_unique<Impl>()) {}

Context::~Context() {
  Impl& impl = *impl_;
  if (impl.device != VK_NULL_HANDLE) {
    // Device loss during teardown must not abort; ignore the result.
    vkDeviceWaitIdle(impl.device);
  }
  impl.upload_ring.reset();   // destroys ring buffers before the allocator (VMA would assert)
  impl.readback_ring.reset();
  if (impl.ts_pool != VK_NULL_HANDLE) {
    vkDestroyQueryPool(impl.device, impl.ts_pool, nullptr);
    impl.ts_pool = VK_NULL_HANDLE;
  }
  if (impl.qts_pool != VK_NULL_HANDLE) {
    vkDestroyQueryPool(impl.device, impl.qts_pool, nullptr);
    impl.qts_pool = VK_NULL_HANDLE;
  }
  impl.queued.clear();  // command buffers go with the pool
  if (impl.timeline != VK_NULL_HANDLE) {
    vkDestroySemaphore(impl.device, impl.timeline, nullptr);
    impl.timeline = VK_NULL_HANDLE;
  }
  if (impl.command_pool != VK_NULL_HANDLE) {
    vkDestroyCommandPool(impl.device, impl.command_pool, nullptr);
    impl.command_pool = VK_NULL_HANDLE;
  }
  if (impl.pipeline_cache != VK_NULL_HANDLE) {
    if (!impl.opts.pipeline_cache_path.empty()) {
      // Save the pipeline cache when it grew (new pipelines were compiled); ignore all I/O
      // errors. Written to a per-process temporary file, then renamed over the cache file, so
      // concurrent processes never see a partly written cache.
      size_t size = 0;
      if (vkGetPipelineCacheData(impl.device, impl.pipeline_cache, &size, nullptr) == VK_SUCCESS &&
          size > 0 && size != impl.pipeline_cache_loaded_bytes) {
        std::vector<char> data(size);
        if (vkGetPipelineCacheData(impl.device, impl.pipeline_cache, &size, data.data()) ==
            VK_SUCCESS) {
          namespace fs = std::filesystem;
          std::error_code ec;
          const fs::path target(impl.opts.pipeline_cache_path);
          if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
          fs::path tmp = target;
          tmp += ".tmp." + std::to_string(static_cast<long long>(::getpid()));
          bool ok = false;
          {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            ok = static_cast<bool>(out.write(data.data(), static_cast<std::streamsize>(size)));
          }
          if (ok) fs::rename(tmp, target, ec);
          if (!ok || ec) fs::remove(tmp, ec);
        }
      }
    }
    vkDestroyPipelineCache(impl.device, impl.pipeline_cache, nullptr);
    impl.pipeline_cache = VK_NULL_HANDLE;
  }
  if (impl.allocator != VK_NULL_HANDLE) {
    vmaDestroyAllocator(impl.allocator);
    impl.allocator = VK_NULL_HANDLE;
  }
  if (impl.device != VK_NULL_HANDLE) {
    vkDestroyDevice(impl.device, nullptr);
    impl.device = VK_NULL_HANDLE;
  }
  if (impl.messenger != VK_NULL_HANDLE) {
    vkDestroyDebugUtilsMessengerEXT(impl.instance, impl.messenger, nullptr);
    impl.messenger = VK_NULL_HANDLE;
  }
  if (impl.instance != VK_NULL_HANDLE) {
    vkDestroyInstance(impl.instance, nullptr);
    impl.instance = VK_NULL_HANDLE;
  }
}

std::unique_ptr<Context> Context::create(const ContextOptions& opts) {
  if (opts.staging_slot_bytes == 0) {
    throw std::invalid_argument("staging_slot_bytes must be > 0");
  }
  std::unique_ptr<Context> context(new Context());
  Context::Impl& impl = *context->impl_;
  impl.opts = opts;

  // --- device memory budget (VBR_MAX_VRAM_MB) -----------------------------------
  impl.memory_budget_bytes = read_memory_budget_bytes();
  if (impl.memory_budget_bytes != 0) {
    std::fprintf(stderr, "vbrotli: device memory budget %llu MiB\n",
                 static_cast<unsigned long long>(impl.memory_budget_bytes / kMiB));
  }

  // --- volk + instance -------------------------------------------------------
  const VkResult volk_result = volkInitialize();
  if (volk_result != VK_SUCCESS) {
    throw VulkanError(volk_result, "volkInitialize failed");
  }

  bool want_validation = opts.enable_validation;
  if (const char* no_validation = std::getenv("VBR_NO_VALIDATION");
      no_validation != nullptr && std::strcmp(no_validation, "1") == 0) {
    want_validation = false;
  }

  std::vector<const char*> layers;
  std::vector<const char*> extensions;
  if (want_validation) {
    uint32_t layer_count = 0;
    check(vkEnumerateInstanceLayerProperties(&layer_count, nullptr),
          "vkEnumerateInstanceLayerProperties");
    std::vector<VkLayerProperties> layer_props(layer_count);
    if (layer_count != 0) {
      check(vkEnumerateInstanceLayerProperties(&layer_count, layer_props.data()),
            "vkEnumerateInstanceLayerProperties");
    }
    bool layer_found = false;
    for (const VkLayerProperties& layer : layer_props) {
      if (std::strcmp(layer.layerName, kValidationLayer) == 0) {
        layer_found = true;
        break;
      }
    }
    if (layer_found) {
      layers.push_back(kValidationLayer);
      if (has_instance_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      } else {
        std::fprintf(stderr,
                     "warning: VK_LAYER_KHRONOS_validation enabled but VK_EXT_debug_utils is "
                     "missing; no messenger will be installed\n");
      }
    } else {
      std::fprintf(stderr,
                   "warning: VK_LAYER_KHRONOS_validation is not available on this system; "
                   "continuing without validation\n");
    }
  }

  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "vbrotli";
  app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  app_info.apiVersion = kApiVersion;

  VkInstanceCreateInfo instance_info{};
  instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instance_info.pApplicationInfo = &app_info;
  instance_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
  instance_info.ppEnabledLayerNames = layers.data();
  instance_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  instance_info.ppEnabledExtensionNames = extensions.data();

  check(vkCreateInstance(&instance_info, nullptr, &impl.instance), "vkCreateInstance");
  volkLoadInstance(impl.instance);

  // --- device selection ------------------------------------------------------
  impl.physical_device = select_device(impl.instance, opts);

  VkPhysicalDeviceFeatures2 features_2{};
  VkPhysicalDeviceVulkan11Features features_11{};
  VkPhysicalDeviceVulkan12Features features_12{};
  VkPhysicalDeviceVulkan13Features features_13{};
  build_required_features(features_2, features_11, features_12, features_13);
  // Optional: 64-bit shared-memory atomics (zopfli_dp_i64.comp; portable fallback without).
  bool shared_int64_atomics = false;
  {
    VkPhysicalDeviceVulkan12Features supported_12{};
    supported_12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 supported_2{};
    supported_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported_2.pNext = &supported_12;
    vkGetPhysicalDeviceFeatures2(impl.physical_device, &supported_2);
    shared_int64_atomics = supported_12.shaderSharedInt64Atomics == VK_TRUE;
    features_12.shaderSharedInt64Atomics = supported_12.shaderSharedInt64Atomics;
  }

  std::vector<const char*> device_extensions;
  if (has_device_extension(impl.physical_device, VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME)) {
    device_extensions.push_back(VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME);
  }
  // Live free device memory for batch sizing (memory_available_bytes); VBR_NO_MEMORY_BUDGET=1
  // turns it off (falls back to the heap size).
  if (const char* nb = std::getenv("VBR_NO_MEMORY_BUDGET");
      (nb == nullptr || std::strcmp(nb, "1") != 0) &&
      has_device_extension(impl.physical_device, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
    device_extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    impl.memory_budget_ext = true;
  }
  // Optional diagnostic: shader realtime clocks (VBR_SHADER_CLOCK=1 only; off by default).
  VkPhysicalDeviceShaderClockFeaturesKHR clock_features{};
  clock_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
  bool shader_device_clock = false, shader_subgroup_clock = false;
  if (const char* sc = std::getenv("VBR_SHADER_CLOCK");
      sc != nullptr && std::strcmp(sc, "1") == 0 &&
      has_device_extension(impl.physical_device, VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
    VkPhysicalDeviceShaderClockFeaturesKHR supported{};
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 supported_2{};
    supported_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported_2.pNext = &supported;
    vkGetPhysicalDeviceFeatures2(impl.physical_device, &supported_2);
    if (supported.shaderDeviceClock == VK_TRUE) {
      device_extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
      clock_features.shaderDeviceClock = VK_TRUE;
      clock_features.shaderSubgroupClock = supported.shaderSubgroupClock;
      clock_features.pNext = features_2.pNext;
      features_2.pNext = &clock_features;
      shader_device_clock = true;
      shader_subgroup_clock = supported.shaderSubgroupClock == VK_TRUE;
    }
  }

  const std::vector<VkQueueFamilyProperties> families = query_families(impl.physical_device);
  const uint32_t family = pick_compute_family(families);
  if (family == UINT32_MAX) {
    throw std::runtime_error("selected device has no compute queue family");
  }
  impl.queue_family = family;
  impl.ts_valid_bits = families[family].timestampValidBits;

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = impl.queue_family;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &priority;

  VkDeviceCreateInfo device_info{};
  device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  device_info.pNext = &features_2;
  device_info.queueCreateInfoCount = 1;
  device_info.pQueueCreateInfos = &queue_info;
  device_info.enabledExtensionCount = static_cast<uint32_t>(device_extensions.size());
  device_info.ppEnabledExtensionNames = device_extensions.data();

  check(vkCreateDevice(impl.physical_device, &device_info, nullptr, &impl.device), "vkCreateDevice");
  volkLoadDevice(impl.device);
  vkGetDeviceQueue(impl.device, impl.queue_family, 0, &impl.queue);

  // --- DeviceInfo --------------------------------------------------------------
  {
    const SubgroupInfo subgroup = query_subgroup_info(impl.physical_device);
    VkPhysicalDeviceProperties2 properties_2{};
    properties_2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    vkGetPhysicalDeviceProperties2(impl.physical_device, &properties_2);

    const uint32_t subgroup_size = subgroup.properties_11.subgroupSize;
    impl.ts_period_ns = double(properties_2.properties.limits.timestampPeriod);
    impl.info.name = properties_2.properties.deviceName;
    impl.info.api_version = properties_2.properties.apiVersion;
    impl.info.vendor_id = properties_2.properties.vendorID;
    impl.info.subgroup_size = subgroup_size;
    impl.info.min_subgroup_size = subgroup.properties_13.minSubgroupSize != 0
                                      ? subgroup.properties_13.minSubgroupSize
                                      : subgroup_size;
    impl.info.max_subgroup_size = subgroup.properties_13.maxSubgroupSize != 0
                                      ? subgroup.properties_13.maxSubgroupSize
                                      : subgroup_size;
    impl.info.max_compute_workgroup_invocations =
        properties_2.properties.limits.maxComputeWorkGroupInvocations;
    impl.info.max_compute_shared_memory =
        properties_2.properties.limits.maxComputeSharedMemorySize;
    impl.info.device_local_bytes = device_local_bytes(impl.physical_device);
    impl.info.shared_int64_atomics = shared_int64_atomics;
    impl.info.shader_device_clock = shader_device_clock;
    impl.info.shader_subgroup_clock = shader_subgroup_clock;
    if (impl.memory_budget_bytes != 0) {
      // Report the budgeted size so code that sizes itself from it (e.g.
      // BatchDecoder::auto_worker_count) automatically stays inside the cap.
      impl.info.device_local_bytes =
          std::min(impl.info.device_local_bytes,
                   static_cast<VkDeviceSize>(impl.memory_budget_bytes));
    }
  }

  // --- VMA allocator -----------------------------------------------------------
  {
    VmaVulkanFunctions vulkan_functions{};
    vulkan_functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkan_functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo allocator_info{};
    allocator_info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    allocator_info.instance = impl.instance;
    allocator_info.physicalDevice = impl.physical_device;
    allocator_info.device = impl.device;
    allocator_info.pVulkanFunctions = &vulkan_functions;
    allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;

    const VkResult result = vmaCreateAllocator(&allocator_info, &impl.allocator);
    if (result != VK_SUCCESS) {
      throw VulkanError(result, std::string("vmaCreateAllocator failed: ") + result_name(result));
    }
  }

  // --- timeline semaphore + command pool ---------------------------------------
  {
    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = 0;
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphore_info.pNext = &type_info;
    check(vkCreateSemaphore(impl.device, &semaphore_info, nullptr, &impl.timeline),
          "vkCreateSemaphore");

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = impl.queue_family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    check(vkCreateCommandPool(impl.device, &pool_info, nullptr, &impl.command_pool),
          "vkCreateCommandPool");
  }

  // --- staging rings ------------------------------------------------------------
  // The 6 slot buffers (2 rings x 3 slots, see StagingRing in staging_ring.h) count toward
  // the memory budget, so check the total before VMA is called.
  if (impl.memory_budget_bytes != 0) {
    const uint64_t ring_bytes = 2ull * 3ull * static_cast<uint64_t>(impl.opts.staging_slot_bytes);
    if (ring_bytes > impl.memory_budget_bytes) {
      throw_budget_exceeded(ring_bytes, impl.memory_in_use_bytes, impl.memory_budget_bytes);
    }
  }
  impl.upload_ring = std::make_unique<StagingRing>();
  staging_ring_init(*impl.upload_ring, impl.device, impl.queue, impl.allocator, impl.command_pool,
                    impl.timeline, &impl.timeline_value, opts.staging_slot_bytes,
                    /*readback=*/false);
  impl.readback_ring = std::make_unique<StagingRing>();
  staging_ring_init(*impl.readback_ring, impl.device, impl.queue, impl.allocator, impl.command_pool,
                    impl.timeline, &impl.timeline_value, opts.staging_slot_bytes,
                    /*readback=*/true);
  for (const StagingRing* ring : {impl.upload_ring.get(), impl.readback_ring.get()}) {
    for (const StagingSlot& slot : ring->slots) {
      impl.memory_in_use_bytes += static_cast<uint64_t>(slot.buffer.size);
    }
  }
  impl.note_alloc();
  impl.init_hooks();

  // --- pipeline cache -------------------------------------------------------------
  {
    VkPipelineCacheCreateInfo cache_info{};
    cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    std::vector<char> cache_data;
    if (!opts.pipeline_cache_path.empty() && std::filesystem::exists(opts.pipeline_cache_path)) {
      std::ifstream file(opts.pipeline_cache_path, std::ios::binary);
      cache_data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      impl.pipeline_cache_loaded_bytes = cache_data.size();
      cache_info.initialDataSize = cache_data.size();
      cache_info.pInitialData = cache_data.data();
    }
    check(vkCreatePipelineCache(impl.device, &cache_info, nullptr, &impl.pipeline_cache),
          "vkCreatePipelineCache");
  }

  // --- validation messenger ---------------------------------------------------------
  if (!layers.empty() && !extensions.empty()) {  // layer + debug_utils both enabled
    VkDebugUtilsMessengerCreateInfoEXT messenger_info{};
    messenger_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    messenger_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                     VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    messenger_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    messenger_info.pfnUserCallback = debug_messenger_callback;
    messenger_info.pUserData = &impl.validation;
    check(vkCreateDebugUtilsMessengerEXT(impl.instance, &messenger_info, nullptr, &impl.messenger),
          "vkCreateDebugUtilsMessengerEXT");
    impl.validation_on = true;
  }

  return context;
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------
VkInstance Context::instance() const { return impl_->instance; }
VkPhysicalDevice Context::physical_device() const { return impl_->physical_device; }
VkDevice Context::device() const { return impl_->device; }
VkQueue Context::queue() const { return impl_->queue; }
uint32_t Context::queue_family() const { return impl_->queue_family; }
VmaAllocator Context::allocator() const { return impl_->allocator; }
const DeviceInfo& Context::info() const { return impl_->info; }
uint32_t Context::validation_error_count() const { return impl_->validation.errors; }
bool Context::validation_enabled() const { return impl_->validation_on; }
uint64_t Context::memory_budget_bytes() const { return impl_->memory_budget_bytes; }
uint64_t Context::memory_in_use_bytes() const { return impl_->memory_in_use_bytes; }
bool Context::memory_budget_ext() const { return impl_->memory_budget_ext; }

uint64_t Context::memory_available_bytes() const {
  const Impl& impl = *impl_;
  const uint64_t cap = impl.info.device_local_bytes;  // heap total, VBR_MAX_VRAM_MB-capped
  if (!impl.memory_budget_ext) return cap;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 memory{};
  memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  memory.pNext = &budget;
  vkGetPhysicalDeviceMemoryProperties2(impl.physical_device, &memory);
  // Same heaps as device_local_bytes(): every heap that hosts a DEVICE_LOCAL type, counted once.
  uint64_t free_bytes = 0;
  bool any = false;
  const VkPhysicalDeviceMemoryProperties& mp = memory.memoryProperties;
  for (uint32_t heap = 0; heap < mp.memoryHeapCount; ++heap) {
    for (uint32_t type = 0; type < mp.memoryTypeCount; ++type) {
      if (mp.memoryTypes[type].heapIndex == heap &&
          (mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
        const uint64_t b = budget.heapBudget[heap], u = budget.heapUsage[heap];
        if (b != 0) any = true;
        free_bytes += b > u ? b - u : 0;
        break;
      }
    }
  }
  if (!any) return cap;  // driver reports no budget: fall back to the heap size
  return std::min<uint64_t>(cap, impl.memory_in_use_bytes + free_bytes);
}

SyncStats Context::sync_stats() const { return impl_->sync; }

void Context::reset_sync_stats() {
  impl_->sync = SyncStats{};
  impl_->sync.peak_bytes = impl_->memory_in_use_bytes;
}

void Context::set_submission_timing(bool on) {
  Impl& impl = *impl_;
  if (on && impl.ts_valid_bits == 0) on = false;  // queue family without timestamps
  if (on && impl.ts_pool == VK_NULL_HANDLE) {
    VkQueryPoolCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = Impl::kTsQueries;
    check(vkCreateQueryPool(impl.device, &qi, nullptr, &impl.ts_pool), "vkCreateQueryPool");
  }
  impl.timing = on;
}

bool Context::submission_timing() const { return impl_->timing; }

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
Buffer Context::create_device_buffer(VkDeviceSize size, VkBufferUsageFlags extra_usage) {
  Impl& impl = *impl_;
  const uint64_t bytes = static_cast<uint64_t>(size);
  if (impl.memory_budget_bytes != 0 &&
      impl.memory_in_use_bytes + bytes > impl.memory_budget_bytes) {
    throw_budget_exceeded(bytes, impl.memory_in_use_bytes, impl.memory_budget_bytes);
  }
  constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  Buffer out = allocate_buffer(impl.device, impl.allocator, size, kUsage | extra_usage, alloc_info);
  impl.memory_in_use_bytes += out.size;
  impl.note_alloc();
  return out;
}

Buffer Context::create_host_buffer(VkDeviceSize size, bool readback) {
  Impl& impl = *impl_;
  const uint64_t bytes = static_cast<uint64_t>(size);
  if (impl.memory_budget_bytes != 0 &&
      impl.memory_in_use_bytes + bytes > impl.memory_budget_bytes) {
    throw_budget_exceeded(bytes, impl.memory_in_use_bytes, impl.memory_budget_bytes);
  }
  constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  VmaAllocationCreateInfo alloc_info{};
  alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
  alloc_info.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                     (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                               : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
  Buffer out = allocate_buffer(impl.device, impl.allocator, size, kUsage, alloc_info);
  impl.memory_in_use_bytes += out.size;
  impl.note_alloc();
  return out;
}

void Context::destroy_buffer(Buffer& b) {
  if (b.buffer == VK_NULL_HANDLE) return;
  if (b.allocation == VK_NULL_HANDLE) {  // a view (Buffer::view): owns nothing
    b = Buffer{};
    return;
  }
  vmaDestroyBuffer(impl_->allocator, b.buffer, b.allocation);
  impl_->memory_in_use_bytes -= b.size;
  b = Buffer{};
}

// ---------------------------------------------------------------------------
// Staging transfers
// ---------------------------------------------------------------------------
void Context::upload(const Buffer& dst, const void* src, VkDeviceSize bytes,
                     VkDeviceSize dst_offset) {
  if (bytes > 0) impl_->sync.upload_bytes += bytes;
  staging_ring_upload(*impl_->upload_ring, dst, src, bytes, dst_offset, &impl_->upload_hooks);
}

void Context::download(const Buffer& src, void* dst, VkDeviceSize bytes, VkDeviceSize src_offset) {
  if (bytes > 0) impl_->sync.download_bytes += bytes;
  staging_ring_download(*impl_->readback_ring, src, dst, bytes, src_offset, &impl_->download_hooks);
}

void Context::Impl::init_hooks() {
  upload_hooks.user = this;
  upload_hooks.wait = [](void* u, const StagingRing&, uint64_t value) {
    Impl& i = *static_cast<Impl*>(u);
    i.wait_value(value, i.sync.upload_waits, i.sync.upload_wait_ms);
  };
  upload_hooks.begin_copy = [](void* u, VkCommandBuffer cmd, size_t slot) {
    static_cast<Impl*>(u)->ts_begin(cmd, uint32_t(2 + 2 * slot));
  };
  upload_hooks.end_copy = [](void* u, VkCommandBuffer cmd, size_t slot) {
    static_cast<Impl*>(u)->ts_end(cmd, uint32_t(2 + 2 * slot));
  };
  upload_hooks.copy_done = [](void* u, size_t slot) {
    static_cast<Impl*>(u)->ts_collect(uint32_t(2 + 2 * slot), true);
  };
  download_hooks.user = this;
  download_hooks.wait = [](void* u, const StagingRing&, uint64_t value) {
    Impl& i = *static_cast<Impl*>(u);
    i.wait_value(value, i.sync.download_waits, i.sync.download_wait_ms);
  };
  download_hooks.begin_copy = [](void* u, VkCommandBuffer cmd, size_t slot) {
    static_cast<Impl*>(u)->ts_begin(cmd, uint32_t(8 + 2 * slot));
  };
  download_hooks.end_copy = [](void* u, VkCommandBuffer cmd, size_t slot) {
    static_cast<Impl*>(u)->ts_end(cmd, uint32_t(8 + 2 * slot));
  };
  download_hooks.copy_done = [](void* u, size_t slot) {
    static_cast<Impl*>(u)->ts_collect(uint32_t(8 + 2 * slot), true);
  };
}

void Context::fill_zero(const Buffer& dst) {
  // vkCmdFillBuffer and vkCmdUpdateBuffer require dataSize to be a multiple of 4,
  // so fill only the 4-byte-aligned prefix with vkCmdFillBuffer and write the
  // trailing 1-3 bytes with a staging copy (vkCmdCopyBuffer has no alignment
  // requirement).
  const VkDeviceSize aligned = dst.size & ~VkDeviceSize(3);
  const VkDeviceSize remainder = dst.size - aligned;
  submit_and_wait([&dst, aligned](VkCommandBuffer cmd) {
    if (aligned > 0) vkCmdFillBuffer(cmd, dst.buffer, dst.offset, aligned, 0);
  });
  if (remainder > 0) {
    const uint8_t zeros[3] = {0, 0, 0};
    upload(dst, zeros, remainder, aligned);
  }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------
Pipeline Context::create_compute_pipeline(const std::string& spirv_path,
                                          uint32_t push_constant_bytes,
                                          std::span<const uint32_t> spec_constants,
                                          uint32_t required_subgroup_size) {
  if (push_constant_bytes > 128) {
    throw std::invalid_argument("push_constant_bytes exceeds 128: " +
                                std::to_string(push_constant_bytes));
  }
  std::vector<uint32_t> code = read_spirv(spirv_path);

  VkShaderModuleCreateInfo module_info{};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = code.size() * sizeof(uint32_t);
  module_info.pCode = code.data();
  VkShaderModule module = VK_NULL_HANDLE;
  check(vkCreateShaderModule(impl_->device, &module_info, nullptr, &module),
        "vkCreateShaderModule");

  std::vector<VkSpecializationMapEntry> map_entries(spec_constants.size());
  for (size_t i = 0; i < spec_constants.size(); ++i) {
    map_entries[i].constantID = static_cast<uint32_t>(i);
    map_entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
    map_entries[i].size = sizeof(uint32_t);
  }
  VkSpecializationInfo specialization{};
  if (!spec_constants.empty()) {
    specialization.mapEntryCount = static_cast<uint32_t>(map_entries.size());
    specialization.pMapEntries = map_entries.data();
    specialization.dataSize = spec_constants.size() * sizeof(uint32_t);
    specialization.pData = spec_constants.data();
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup{};
  VkPipelineShaderStageCreateInfo stage_info{};
  stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage_info.module = module;
  stage_info.pName = "main";
  stage_info.pSpecializationInfo = spec_constants.empty() ? nullptr : &specialization;
  if (required_subgroup_size != 0) {
    required_subgroup.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    required_subgroup.requiredSubgroupSize = required_subgroup_size;
    stage_info.pNext = &required_subgroup;
  }

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = push_constant_bytes;
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push_range;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  check(vkCreatePipelineLayout(impl_->device, &layout_info, nullptr, &layout),
        "vkCreatePipelineLayout");

  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage = stage_info;
  pipeline_info.layout = layout;
  VkPipeline pipeline = VK_NULL_HANDLE;
  const VkResult result = vkCreateComputePipelines(impl_->device, impl_->pipeline_cache, 1,
                                                   &pipeline_info, nullptr, &pipeline);
  vkDestroyShaderModule(impl_->device, module, nullptr);
  if (result != VK_SUCCESS) {
    vkDestroyPipelineLayout(impl_->device, layout, nullptr);
    throw VulkanError(result, std::string("vkCreateComputePipelines (") + spirv_path +
                                  ") failed: " + result_name(result));
  }

  Pipeline out;
  out.pipeline = pipeline;
  out.layout = layout;
  out.push_constant_bytes = push_constant_bytes;
  return out;
}

void Context::destroy_pipeline(Pipeline& p) {
  if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(impl_->device, p.pipeline, nullptr);
  if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(impl_->device, p.layout, nullptr);
  p = Pipeline{};
}

// ---------------------------------------------------------------------------
// Submission
// ---------------------------------------------------------------------------
void Context::submit_and_wait(const std::function<void(VkCommandBuffer)>& record) {
  Impl& impl = *impl_;

  VkCommandBufferAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc_info.commandPool = impl.command_pool;
  alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc_info.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  check(vkAllocateCommandBuffers(impl.device, &alloc_info, &cmd), "vkAllocateCommandBuffers");

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer");
  impl.ts_begin(cmd, 0);
  record(cmd);
  impl.ts_end(cmd, 0);
  check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

  const uint64_t value = ++impl.timeline_value;
  VkSemaphoreSubmitInfo signal{};
  signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  signal.semaphore = impl.timeline;
  signal.value = value;
  VkCommandBufferSubmitInfo command{};
  command.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  command.commandBuffer = cmd;
  VkSubmitInfo2 submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &command;
  check(vkQueueSubmit2(impl.queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2");

  impl.wait_value(value, impl.sync.submit_waits, impl.sync.submit_wait_ms);
  impl.waited_value = value;
  impl.ts_collect(0, false);
  impl.retire(value);

  vkFreeCommandBuffers(impl.device, impl.command_pool, 1, &cmd);
}

uint64_t Context::submit_queued(const std::function<void(VkCommandBuffer)>& record,
                                std::function<void(double)> done) {
  Impl& impl = *impl_;
  if (!impl.queued.empty()) impl.retire(impl.completed_value());
  if (impl.queued.size() >= kMaxQueued) {
    const uint64_t oldest = impl.queued.front().value;
    impl.wait_value(oldest, impl.sync.submit_waits, impl.sync.submit_wait_ms);
    impl.retire(oldest);
  }
  if (impl.qts_pool == VK_NULL_HANDLE && impl.ts_valid_bits != 0) {
    VkQueryPoolCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2 * kMaxQueued;
    check(vkCreateQueryPool(impl.device, &qi, nullptr, &impl.qts_pool), "vkCreateQueryPool");
  }
  // Query pairs are handed out round-robin; at most kMaxQueued are in flight, so the pair is free.
  const uint32_t q = 2 * (impl.qts_next++ % kMaxQueued);

  VkCommandBufferAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc_info.commandPool = impl.command_pool;
  alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc_info.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  check(vkAllocateCommandBuffers(impl.device, &alloc_info, &cmd), "vkAllocateCommandBuffers");
  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer");
  if (impl.qts_pool != VK_NULL_HANDLE) vkCmdResetQueryPool(cmd, impl.qts_pool, q, 2);
  {
    // Earlier submissions' writes -> this command buffer (no host wait in between).
    VkMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
  }
  if (impl.qts_pool != VK_NULL_HANDLE) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, impl.qts_pool, q);
  }
  record(cmd);
  if (impl.qts_pool != VK_NULL_HANDLE) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, impl.qts_pool, q + 1);
  }
  check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

  const uint64_t value = ++impl.timeline_value;
  VkSemaphoreSubmitInfo signal{};
  signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  signal.semaphore = impl.timeline;
  signal.value = value;
  VkCommandBufferSubmitInfo command{};
  command.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  command.commandBuffer = cmd;
  VkSubmitInfo2 submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &command;
  const VkResult r = vkQueueSubmit2(impl.queue, 1, &submit, VK_NULL_HANDLE);
  if (r != VK_SUCCESS) {
    vkFreeCommandBuffers(impl.device, impl.command_pool, 1, &cmd);
    check(r, "vkQueueSubmit2");
  }
  impl.queued.push_back(Impl::Queued{cmd, value, q, std::chrono::steady_clock::now(), std::move(done)});
  return value;
}

void Context::wait_queued(uint64_t value) {
  Impl& impl = *impl_;
  // Counted whenever the host synchronizes with work it has not waited for yet (even if the GPU
  // already finished it), so the count does not depend on timing.
  if (value > impl.waited_value) {
    impl.wait_value(value, impl.sync.submit_waits, impl.sync.submit_wait_ms);
    impl.waited_value = value;
  }
  impl.retire(impl.completed_value());
}

void Context::poll_queued() {
  if (!impl_->queued.empty()) impl_->retire(impl_->completed_value());
}

uint32_t Context::queued_in_flight() const { return uint32_t(impl_->queued.size()); }

namespace {
thread_local CmdTape* t_capture = nullptr;

CmdTape::Op& tape_op(CmdTape& t, CmdTape::Op::Kind kind) {
  t.steps.back().emplace_back();
  CmdTape::Op& op = t.steps.back().back();
  op.kind = kind;
  return op;
}

void tape_pipeline(CmdTape::Op& op, const Pipeline& p, const void* push_constants) {
  op.pipeline = p.pipeline;
  op.layout = p.layout;
  if (p.push_constant_bytes != 0 && push_constants != nullptr) {
    if (p.push_constant_bytes > sizeof(op.pc)) throw std::logic_error("CmdTape: push constants > 128 bytes");
    op.pc_bytes = p.push_constant_bytes;
    std::memcpy(op.pc, push_constants, p.push_constant_bytes);
  }
}

void replay_op(VkCommandBuffer cmd, const CmdTape& t, const CmdTape::Op& op) {
  switch (op.kind) {
    case CmdTape::Op::Dispatch:
    case CmdTape::Op::DispatchIndirect:
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, op.pipeline);
      if (op.pc_bytes != 0) {
        vkCmdPushConstants(cmd, op.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, op.pc_bytes, op.pc);
      }
      if (op.kind == CmdTape::Op::Dispatch) {
        vkCmdDispatch(cmd, op.g[0], op.g[1], op.g[2]);
      } else {
        vkCmdDispatchIndirect(cmd, op.buf, op.off);
      }
      break;
    case CmdTape::Op::Fill:
      vkCmdFillBuffer(cmd, op.buf, op.off, op.size, op.data);
      break;
    case CmdTape::Op::Copy:
      vkCmdCopyBuffer(cmd, op.buf, op.buf2, op.region_count, t.regions.data() + op.region_first);
      break;
  }
}
}  // namespace

void Context::begin_capture(CmdTape* tape) { t_capture = tape; }
CmdTape* Context::capturing() { return t_capture; }

void Context::replay(VkCommandBuffer cmd, std::span<CmdTape* const> tapes) {
  size_t steps = 0;
  for (const CmdTape* t : tapes) steps = std::max(steps, t->steps.size());
  for (size_t k = 0; k < steps; ++k) {
    bool any = false;
    for (const CmdTape* t : tapes) {
      if (k >= t->steps.size()) continue;
      for (const CmdTape::Op& op : t->steps[k]) {
        replay_op(cmd, *t, op);
        any = true;
      }
    }
    if (any) cmd_barrier(cmd);
  }
}

void Context::cmd_fill(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off, VkDeviceSize size,
                       uint32_t data) {
  if (CmdTape* t = t_capture) {
    CmdTape::Op& op = tape_op(*t, CmdTape::Op::Fill);
    op.buf = buf;
    op.off = off;
    op.size = size;
    op.data = data;
    return;
  }
  vkCmdFillBuffer(cmd, buf, off, size, data);
}

void Context::cmd_copy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                       std::span<const VkBufferCopy> regions) {
  if (regions.empty()) return;
  if (CmdTape* t = t_capture) {
    CmdTape::Op& op = tape_op(*t, CmdTape::Op::Copy);
    op.buf = src;
    op.buf2 = dst;
    op.region_first = uint32_t(t->regions.size());
    op.region_count = uint32_t(regions.size());
    t->regions.insert(t->regions.end(), regions.begin(), regions.end());
    return;
  }
  vkCmdCopyBuffer(cmd, src, dst, uint32_t(regions.size()), regions.data());
}

void Context::cmd_dispatch_indirect(VkCommandBuffer cmd, const Pipeline& p,
                                    const void* push_constants, VkBuffer buf, VkDeviceSize off) {
  if (CmdTape* t = t_capture) {
    CmdTape::Op& op = tape_op(*t, CmdTape::Op::DispatchIndirect);
    tape_pipeline(op, p, push_constants);
    op.buf = buf;
    op.off = off;
    return;
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  if (p.push_constant_bytes != 0 && push_constants != nullptr) {
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_constant_bytes,
                       push_constants);
  }
  vkCmdDispatchIndirect(cmd, buf, off);
}

void Context::cmd_compute_barrier(VkCommandBuffer cmd) {
  if (CmdTape* t = t_capture) {
    t->steps.emplace_back();
    return;
  }
  VkMemoryBarrier2 b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &b;
  vkCmdPipelineBarrier2(cmd, &dep);
}

void Context::cmd_host_read_barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier2 b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  b.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  b.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &b;
  vkCmdPipelineBarrier2(cmd, &dep);
}

void Context::cmd_dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* push_constants,
                           uint32_t gx, uint32_t gy, uint32_t gz) {
  if (CmdTape* t = t_capture) {
    CmdTape::Op& op = tape_op(*t, CmdTape::Op::Dispatch);
    tape_pipeline(op, p, push_constants);
    op.g[0] = gx;
    op.g[1] = gy;
    op.g[2] = gz;
    return;
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  if (p.push_constant_bytes != 0 && push_constants != nullptr) {
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_constant_bytes,
                       push_constants);
  }
  vkCmdDispatch(cmd, gx, gy, gz);
}

void Context::cmd_barrier(VkCommandBuffer cmd) {
  if (CmdTape* t = t_capture) {
    t->steps.emplace_back();
    return;
  }
  VkMemoryBarrier2 barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

  VkDependencyInfo dependency{};
  dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dependency.memoryBarrierCount = 1;
  dependency.pMemoryBarriers = &barrier;
  vkCmdPipelineBarrier2(cmd, &dependency);
}

// ---------------------------------------------------------------------------
// shader_path
// ---------------------------------------------------------------------------
namespace {

// True when `dir` is a directory holding at least one *.spv file.
bool has_spirv_files(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return false;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->path().extension() == ".spv") return true;
  }
  return false;
}

// Shader directory when VBR_SHADER_DIR is not set, resolved once per process: the first of
// <executable dir>/shaders, <executable dir>/../share/vbrotli/shaders (an installed tree) and the
// build tree's directory (compiled in) that holds *.spv files; the build tree's directory when
// none does (read_spirv() then falls back to the embedded copies, if built in).
const std::string& default_shader_dir() {
  static const std::string dir = [] {
    std::vector<std::filesystem::path> candidates;
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !exe.empty()) {
      candidates.push_back(exe.parent_path() / "shaders");
      candidates.push_back(exe.parent_path() / ".." / "share" / "vbrotli" / "shaders");
    }
    const std::string built_in = VBR_SHADER_DIR;
    if (!built_in.empty()) candidates.push_back(built_in);
    for (const std::filesystem::path& c : candidates) {
      if (has_spirv_files(c)) return c.lexically_normal().string();
    }
    return built_in;
  }();
  return dir;
}

}  // namespace

std::string shader_path(const std::string& spv_name) {
  const char* env = std::getenv("VBR_SHADER_DIR");
  const std::string& dir =
      (env != nullptr && *env != '\0') ? std::string(env) : default_shader_dir();
  if (dir.empty()) return spv_name;
  if (dir.back() == '/') return dir + spv_name;
  return dir + "/" + spv_name;
}

}  // namespace vbr