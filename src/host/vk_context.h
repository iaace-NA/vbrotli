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
#include <vector>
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
  // Byte offset of this range inside `buffer`: 0 for buffers from Context; non-zero only for
  // views (Buffer::view). A view has allocation == VK_NULL_HANDLE and is never destroyed
  // (destroy_buffer only resets it); address / mapped / size already describe the range.
  VkDeviceSize offset = 0;

  // A sub-range [off, off + bytes) of this buffer (or view) as a view. Throws std::out_of_range.
  Buffer view(VkDeviceSize off, VkDeviceSize bytes) const {
    if (off > size || bytes > size - off) throw std::out_of_range("Buffer::view out of range");
    Buffer v;
    v.buffer = buffer;
    v.size = bytes;
    v.address = address + off;
    v.mapped = mapped != nullptr ? static_cast<char*>(mapped) + off : nullptr;
    v.offset = offset + off;
    return v;
  }
};

// Command capture (Milestone 7 stage-major waves). While a CmdTape is active on the calling thread
// (Context::begin_capture), the Context::cmd_* recording helpers below append to the tape instead
// of recording into the command buffer; a barrier (cmd_barrier / cmd_compute_barrier) closes a
// step. Context::replay then records step k of every tape back to back, one barrier, step k + 1,
// ... so the internal order of every tape is kept while independent tapes (e.g. different
// streams) never wait for each other. Code recorded while capturing must use only the cmd_*
// helpers (callers pass VK_NULL_HANDLE as the command buffer, so any direct vkCmd* call fails).
struct CmdTape {
  struct Op {
    enum Kind : uint8_t { Dispatch, DispatchIndirect, Fill, Copy } kind = Dispatch;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t pc_bytes = 0;
    uint8_t pc[128] = {};
    uint32_t g[3] = {};
    VkBuffer buf = VK_NULL_HANDLE;   // fill dst / copy src / indirect buffer
    VkBuffer buf2 = VK_NULL_HANDLE;  // copy dst
    VkDeviceSize off = 0, size = 0;  // fill range / indirect offset
    uint32_t data = 0;               // fill value
    uint32_t region_first = 0, region_count = 0;  // copy regions (CmdTape::regions)
  };
  std::vector<std::vector<Op>> steps{1};
  std::vector<VkBufferCopy> regions;
  void clear() {
    steps.assign(1, {});
    regions.clear();
  }
  bool empty() const {
    for (const auto& s : steps) {
      if (!s.empty()) return false;
    }
    return true;
  }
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
  bool shared_int64_atomics = false;  // shaderSharedInt64Atomics (enabled when supported)
  // VK_KHR_shader_clock shaderDeviceClock: enabled only when VBR_SHADER_CLOCK=1 is set and the
  // device supports it (diagnostic shader clocks, e.g. the zopfli_dp "prof" variant).
  bool shader_device_clock = false;
  bool shader_subgroup_clock = false;  // (same condition) shaderSubgroupClock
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
  // Device memory this context may use right now, for self-sizing code (Compressor wave size):
  // min(DeviceInfo::device_local_bytes (VBR_MAX_VRAM_MB-capped), memory_in_use_bytes() + the
  // DEVICE_LOCAL heaps' free budget from VK_EXT_memory_budget (heapBudget - heapUsage, i.e. what
  // other processes leave free)). Without the extension (or with VBR_NO_MEMORY_BUDGET=1):
  // device_local_bytes. Queried live on every call.
  uint64_t memory_available_bytes() const;
  // Whether VK_EXT_memory_budget is enabled (memory_available_bytes() uses it).
  bool memory_budget_ext() const;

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

  // Queued (non-blocking) submission: records into a fresh primary command buffer and submits it
  // on the compute queue signalling the timeline with a new value, which it returns; does not
  // wait. The command buffer starts with a full memory barrier against all earlier work on the
  // queue (no host wait separates queued submissions) and is bracketed by GPU timestamps (begin
  // after that barrier, so queued neighbours do not overlap in the measurement). When it retires
  // (wait_queued / submit_and_wait / a later submit_queued finding it complete), `done` receives
  // its GPU execution time in ms (wall time from submission to retirement if the queue has no
  // timestamps) and the command buffer is freed. At most kMaxQueued are in flight; a further
  // submission first waits for the oldest (counted as a submit wait).
  static constexpr uint32_t kMaxQueued = 256;
  uint64_t submit_queued(const std::function<void(VkCommandBuffer)>& record,
                         std::function<void(double)> done = {});
  // Blocks until the timeline reaches `value` (one submit wait, skipped without counting if it
  // already has) and retires every finished queued submission.
  void wait_queued(uint64_t value);
  // Retires the queued submissions the GPU has finished (no wait).
  void poll_queued();
  // Queued submissions not yet retired.
  uint32_t queued_in_flight() const;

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
  // Compute -> compute / indirect-argument read barrier (narrower than cmd_barrier; a capture
  // records it as a step boundary like cmd_barrier).
  static void cmd_compute_barrier(VkCommandBuffer cmd);
  // Capture-aware vkCmdFillBuffer / vkCmdCopyBuffer / bind + push + vkCmdDispatchIndirect.
  static void cmd_fill(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off, VkDeviceSize size,
                       uint32_t data);
  static void cmd_fill(VkCommandBuffer cmd, const Buffer& b, uint32_t data = 0) {
    cmd_fill(cmd, b.buffer, b.offset, b.size, data);
  }
  static void cmd_copy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                       std::span<const VkBufferCopy> regions);
  static void cmd_dispatch_indirect(VkCommandBuffer cmd, const Pipeline& p,
                                    const void* push_constants, VkBuffer buf, VkDeviceSize off);
  // Device writes (all commands) -> host reads of mapped memory after the submission's wait.
  static void cmd_host_read_barrier(VkCommandBuffer cmd);
  // Capture control (thread-local; see CmdTape). begin_capture(nullptr) ends the capture.
  static void begin_capture(CmdTape* tape);
  static CmdTape* capturing();
  // Records the tapes step-major: step k of every tape (in order), then a full barrier, for
  // k = 0, 1, ... (empty steps are skipped; ends with a barrier when anything was recorded).
  static void replay(VkCommandBuffer cmd, std::span<CmdTape* const> tapes);

 private:
  Context();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Directory containing compiled *.spv files (set by CMake as VBR_SHADER_DIR).
std::string shader_path(const std::string& spv_name);

}  // namespace vbr
