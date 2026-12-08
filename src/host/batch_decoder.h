// GPU batch decoder (Milestone 1, Tier 1): dispatches many independent .br
// streams to the persistent-worker parse_subgroup shader in ONE dispatch.
//
// Layout per decode() call (all buffers reused across calls, grown on demand):
//   - input buffer:   every compressed stream at a 4-byte-aligned offset with
//                     >= 8 zero bytes of padding after it (the ABI's readable
//                     zero-padding contract for trailing partial words),
//   - output buffer:  every stream at a 4-byte-aligned offset, out_capacity bytes,
//   - DecodeJob[], DecodeResult[] (initialised to {VBR_DEC_ERR_NOT_RUN, 0, 0, 0}),
//   - processing order (job indices sorted by in_size descending),
//   - a zeroed uint32 work counter,
//   - the DecodeTables struct (uploaded once at construction),
//   - the scratch arena (worker_count * VBR_DEC_SCRATCH_BYTES).
//
// Dispatches of `worker_count` workgroups run with DecodePush push constants,
// each as its own queue submission, until every job is finished: every worker
// has `budget` work units per dispatch (vbr_decode_abi.h "Control words"; a
// long stream is suspended and resumed in the next dispatch, bit-identically),
// so no single GPU job runs long enough to trip the amdgpu compute-ring
// timeout. Results and each stream's out_size bytes are then downloaded.
// Throws std::runtime_error / VulkanError on any failure.
#pragma once

#include "vbr_decode_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace vbr {

struct BatchInput {
  std::span<const uint8_t> compressed;  // one complete .br stream
  uint32_t out_capacity;                // decoder must not write beyond this
};

struct BatchOutput {
  DecodeResult result;
  std::vector<uint8_t> bytes;  // bytes.size() == result.out_size
};

struct BatchStats {
  double upload_ms = 0.0;
  double gpu_ms = 0.0;
  double download_ms = 0.0;
  uint32_t worker_count = 0;
  uint32_t dispatches = 0;      // submissions needed to finish every job
  double max_dispatch_ms = 0.0; // longest single submission (host wall clock)
  uint64_t in_bytes = 0;   // sum of compressed sizes
  uint64_t out_bytes = 0;  // sum of result.out_size
};

// One job of the low-level BatchDecoder::decode_raw(): the caller lays out the packed input and
// the output arena itself (Tier-1 indexed decoding puts all blocks of a stream into ONE output
// region, see vbr_decode_abi.h "Indexed block jobs").
struct RawJob {
  uint64_t in_off = 0;        // byte offset of the job's input in the packed input (multiple of 4)
  uint32_t in_size = 0;       // the packed input must hold in_off + round_up(in_size, 4) + 8 bytes
                              // (zero padding after the job's bytes, the ABI's readable padding)
  uint64_t out_off = 0;       // byte offset of the job's out_addr in the output arena (multiple of 4)
  uint32_t out_capacity = 0;  // DecodeJob.out_capacity (out_off + out_capacity <= arena size)
  uint32_t out_start = 0;     // DecodeJob.out_start (0 for whole streams)
  uint32_t flags = 0;         // DecodeJob.flags (0 for whole streams)
};

class BatchDecoder {
 public:
  // Default per-dispatch work budget (units ~ one literal, see dec_driver.glsl). Measured on the
  // RX 9060 XT (RADV): 0.1-0.7 us of GPU time per unit depending on the stream, i.e. at most
  // ~190 ms per dispatch (typically 30-90 ms), far below the amdgpu compute-ring timeout even
  // when other processes share the GPU.
  static constexpr uint32_t kDefaultBudget = 1u << 18;

  // spirv: path of the decoder shader (default shader_path("parse_subgroup.spv")).
  // tables: device addresses of the read-only tables (filled by the caller; the
  //   buffers they point at must outlive this BatchDecoder).
  // subgroup_size: 0 = the device's default subgroup size (DeviceInfo::subgroup_size).
  //   Either way the pipeline gets requiredSubgroupSize = local_size_x = that size
  //   (specialization constant 0; the shader declares layout(local_size_x_id = 0)),
  //   so every workgroup is exactly one subgroup.
  // budget: work units per worker per dispatch (0 = kDefaultBudget).
  BatchDecoder(Context& ctx, const DecodeTables& tables, std::string spirv = {},
               uint32_t subgroup_size = 0, uint32_t max_workers = 0 /*0 = auto*/,
               uint32_t budget = 0);
  ~BatchDecoder();

  BatchDecoder(const BatchDecoder&) = delete;
  BatchDecoder& operator=(const BatchDecoder&) = delete;

  // Decodes every input in a single dispatch. Empty `inputs` is a no-op that
  // returns an empty vector. Zero-length streams are fine (out_capacity may be
  // 0 for them). Throws on Vulkan errors and on nonsensical inputs
  // (compressed size > UINT32_MAX, result.out_size > out_capacity).
  std::vector<BatchOutput> decode(std::span<const BatchInput> inputs,
                                  BatchStats* stats = nullptr);

  // Low-level form of decode() (which is built on it): decodes `jobs` over the caller's packed
  // `input` into an output arena of `arena_bytes` bytes, in one batch (largest in_size first, the
  // same resumable dispatch loop). Returns one DecodeResult per job; `arena` receives the arena's
  // bytes [0, end) where end = max over jobs of out_off + out_start + out_size (bytes outside the
  // jobs' written ranges are unspecified). Throws std::invalid_argument on a job that violates
  // the layout rules above, plus the decode() exceptions.
  std::vector<DecodeResult> decode_raw(std::span<const uint8_t> input, std::span<const RawJob> jobs,
                                       uint64_t arena_bytes, std::vector<uint8_t>& arena,
                                       BatchStats* stats = nullptr);

 private:
  Context* ctx_;
  DecodeTables tables_;
  std::string spirv_;
  uint32_t subgroup_size_;
  uint32_t max_workers_;
  uint32_t budget_;

  Pipeline pipeline_{};
  // Device buffers (contents undefined between calls unless noted):
  Buffer tables_buf_;   // DecodeTables copy, uploaded once (constructor)
  Buffer input_buf_;    // packed compressed streams + zero padding
  Buffer output_buf_;   // decoded streams at 4-aligned offsets
  Buffer results_buf_;  // DecodeResult[job_count]
  Buffer scratch_buf_;  // worker_count * VBR_DEC_SCRATCH_BYTES
  // Host-visible (persistently mapped) control buffers:
  Buffer jobs_buf_;     // DecodeJob[job_count]
  Buffer order_buf_;    // uint32[job_count]
  Buffer counter_buf_;  // control words (vbr_decode_abi.h): counter, suspended, resume slots

  // Upper bound on workers: min(1024, device_local/4 / VBR_DEC_SCRATCH_BYTES).
  uint32_t auto_worker_count() const;
  // Hard cap from VkPhysicalDeviceLimits::maxMemoryAllocationSize: the scratch
  // arena must be ONE allocation, so workers * VBR_DEC_SCRATCH_BYTES must fit.
  uint32_t scratch_worker_cap_ = 1;
};

}  // namespace vbr