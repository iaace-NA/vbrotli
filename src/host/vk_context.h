// vbrotli host runtime: headless Vulkan 1.3 compute context.
//
// CONTRACT HEADER. Other components (shaders, GPU tests) code against exactly this API.
// Implementations live in src/host/*.cpp. Do not change signatures without updating all users.
//
// Binding model: there are NO descriptor sets. Shaders receive buffers as 64-bit device addresses
// (GL_EXT_buffer_reference) inside push constants. Every pipeline's layout is a single push-constant
// range (stage COMPUTE, offset 0, size = push_constant_bytes, <= 128).
#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

namespace vbr {

// Thrown on any Vulkan/VMA failure. what() includes the VkResult name and the failing call.
struct VulkanError : std::runtime_error {
  VkResult result;
  VulkanError(VkResult r, const std::string& what) : std::runtime_error(what), result(r) {}
};

struct ContextOptions {
  // Env var VBR_MAX_VRAM_MB (decimal MiB) caps the device memory this context may use;
  // unset or 0 = no cap. When set, Context::create prints "vbrotli: device memory budget
  // N MiB" to stderr once, DeviceInfo::device_local_bytes reports min(actual, cap) so
  // self-sizing code (e.g. BatchDecoder::auto_worker_count) stays inside the budget, and
  // any allocation through create_device_buffer()/create_host_buffer() that would push the
  // total live buffer bytes (staging-ring slot buffers count) over the cap throws
  // std::runtime_error before VMA is called. See Context::memory_budget_bytes().
  bool enable_validation = true;   // enable VK_LAYER_KHRONOS_validation if installed (warn if missing)
  int device_index = -1;           // -1: auto-pick (prefer discrete GPU meeting all requirements)
  VkDeviceSize staging_slot_bytes = 64ull << 20;  // size of each of the 3 staging-ring slots
  std::string pipeline_cache_path; // empty: no on-disk pipeline cache
};

// A VMA-backed buffer. Plain value type; owned and freed via Context::destroy_buffer().
struct Buffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VmaAllocation allocation = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  VkDeviceAddress address = 0;  // bufferDeviceAddress, always valid for buffers from Context
  void* mapped = nullptr;       // non-null only for host-visible buffers
};

struct Pipeline {
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t push_constant_bytes = 0;
};

struct DeviceInfo {
  std::string name;
  uint32_t api_version = 0;
  uint32_t vendor_id = 0;
  uint32_t subgroup_size = 0;       // default subgroup size
  uint32_t min_subgroup_size = 0;   // VK_EXT_subgroup_size_control / Vulkan 1.3 core
  uint32_t max_subgroup_size = 0;
  uint32_t max_compute_workgroup_invocations = 0;
  uint32_t max_compute_shared_memory = 0;
  // Total device-local memory; clamped to the VBR_MAX_VRAM_MB cap when a cap is set.
  VkDeviceSize device_local_bytes = 0;
};

// Host <-> GPU synchronization statistics (Context::sync_stats). Counters are always maintained
// (a clock read per blocking wait); gpu_ms / timed_submissions only while
// Context::set_submission_timing(true).
struct SyncStats {
  uint64_t waits = 0;           // every host block on the GPU (= submit + upload + download waits)
  uint64_t submit_waits = 0;    // submit_and_wait (incl. fill_zero)
  uint64_t upload_waits = 0;    // staging-ring waits inside upload() (slot reuse + final drain)
  uint64_t download_waits = 0;  // staging-ring waits inside download() (one per chunk)
  double wait_ms = 0.0;         // host wall time blocked in those vkWaitSemaphores calls
  double gpu_ms = 0.0;          // GPU execution time of every timed submission (timestamps)
  uint64_t timed_submissions = 0;
  uint64_t peak_bytes = 0;      // high-water mark of memory_in_use_bytes()
  // Split of wait_ms / gpu_ms by kind (wait_ms = submit + upload + download wait ms).
  double submit_wait_ms = 0.0;
  double upload_wait_ms = 0.0;
  double download_wait_ms = 0.0;
  double transfer_gpu_ms = 0.0;  // part of gpu_ms spent in staging-ring copies
  uint64_t upload_bytes = 0;     // bytes through upload() / download()
  uint64_t download_bytes = 0;
};

class Context {
 public:
  // Creates instance (API 1.3), picks a device, enables required features, creates one compute queue,
  // the VMA allocator and the 3-slot staging ring. Throws VulkanError (or std::runtime_error listing
  // the missing features) if no device qualifies.
  //
  // Required device support (all checked, all enabled):
  //   Vulkan 1.3 core; features: shaderInt64, shaderInt16;
  //   Vulkan11: storageBuffer16BitAccess;
  //   Vulkan12: bufferDeviceAddress, timelineSemaphore, shaderInt8, storageBuffer8BitAccess,
  //             scalarBlockLayout;
  //   Vulkan13: synchronization2, maintenance4, subgroupSizeControl, computeFullSubgroups;
  //   subgroup supportedOperations in COMPUTE: BASIC, VOTE, ARITHMETIC, BALLOT, SHUFFLE,
  //             SHUFFLE_RELATIVE.
  //   Optional: VK_KHR_shader_non_semantic_info is enabled when available.
  static std::unique_ptr<Context> create(const ContextOptions& opts = {});
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  VkInstance instance() const;
  VkPhysicalDevice physical_device() const;
  VkDevice device() const;
  VkQueue queue() const;
  uint32_t queue_family() const;
  VmaAllocator allocator() const;
  const DeviceInfo& info() const;
  // Number of ERROR-severity messages seen by the VK_EXT_debug_utils messenger (0 if validation is off).
  uint32_t validation_error_count() const;
  bool validation_enabled() const;

  // Device-memory budget from VBR_MAX_VRAM_MB (decimal MiB; 0 = no cap), in bytes.
  uint64_t memory_budget_bytes() const;
  // Total size of live buffers created through this context (staging-ring slot buffers
  // included), in bytes.
  uint64_t memory_in_use_bytes() const;

  // DEVICE_LOCAL buffer with usage STORAGE | TRANSFER_SRC | TRANSFER_DST | SHADER_DEVICE_ADDRESS
  // (| extra_usage). Contents undefined.
  Buffer create_device_buffer(VkDeviceSize size, VkBufferUsageFlags extra_usage = 0);
  // Persistently mapped host-visible buffer (also STORAGE | TRANSFER_* | SHADER_DEVICE_ADDRESS).
  // readback=true prefers HOST_CACHED memory for fast CPU reads.
  Buffer create_host_buffer(VkDeviceSize size, bool readback = false);
  void destroy_buffer(Buffer& b);  // no-op on an empty Buffer; resets it to {}

  // Synchronous transfers through the 3-slot staging ring (chunked by staging_slot_bytes, slots
  // overlap: memcpy into slot N+1 while slot N's copy executes). Return when the data has landed.
  void upload(const Buffer& dst, const void* src, VkDeviceSize bytes, VkDeviceSize dst_offset = 0);
  void download(const Buffer& src, void* dst, VkDeviceSize bytes, VkDeviceSize src_offset = 0);
  void fill_zero(const Buffer& dst);  // vkCmdFillBuffer(0) over the whole buffer, synchronous

  // Loads a SPIR-V file and creates a compute pipeline with entry point "main".
  // required_subgroup_size != 0 uses VkPipelineShaderStageRequiredSubgroupSizeCreateInfo.
  // spec_constants (optional) are uint32 values for constant_id 0..N-1.
  Pipeline create_compute_pipeline(const std::string& spirv_path, uint32_t push_constant_bytes,
                                   std::span<const uint32_t> spec_constants = {},
                                   uint32_t required_subgroup_size = 0);
  void destroy_pipeline(Pipeline& p);

  // Records commands into a fresh primary command buffer, submits it on the compute queue
  // signalling the context's timeline semaphore, waits, and frees it. Throws on device loss.
  void submit_and_wait(const std::function<void(VkCommandBuffer)>& record);

  // Synchronization / memory statistics (see SyncStats). reset_sync_stats() zeroes the counters
  // and sets peak_bytes to the current memory_in_use_bytes().
  SyncStats sync_stats() const;
  void reset_sync_stats();
  // When on, every command buffer the Context submits (submit_and_wait, fill_zero and the
  // staging-ring copies of upload / download) is bracketed by GPU timestamps (query pool reset in
  // the same command buffer) and SyncStats::gpu_ms accumulates their execution time. Default off;
  // no effect (and submission_timing() stays false) if the queue has no timestamp support.
  // Never changes what the recorded work computes.
  void set_submission_timing(bool on);
  bool submission_timing() const;

  // Recording helpers (use inside submit_and_wait).
  static void cmd_dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* push_constants,
                           uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
  // Full compute->compute / compute->transfer memory barrier (synchronization2).
  static void cmd_barrier(VkCommandBuffer cmd);

 private:
  Context();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Directory containing compiled *.spv files (set by CMake as VBR_SHADER_DIR).
std::string shader_path(const std::string& spv_name);

}  // namespace vbr
