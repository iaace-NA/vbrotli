// Implementation of the GPU batch decoder. See batch_decoder.h for the layout
// contract and vbr_decode_abi.h (src/common) for the on-device structures.
#include "batch_decoder.h"

#include "../refdec/refdec_layout.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

// dec_driver.glsl keeps a saved-state area (256 words) and the token-mode chase memo list
// (65536 words) past the refdec layout in every worker's scratch slice.
static_assert((VBR_SCR_TOTAL_WORDS + 256u + 65536u) * 4u <= VBR_DEC_SCRATCH_BYTES,
              "decoder save area / memo list do not fit the scratch slice");
static_assert(VBR_SCR_TOTAL_WORDS % 2u == 0u, "save area must be 8-byte aligned");

namespace vbr {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

uint64_t align4(uint64_t v) { return (v + 3) / 4 * 4; }

// Grows a device buffer to at least `need` bytes (recreated only when the
// current one is too small; buffers are reused across calls otherwise).
void ensure_device_buffer(Context& ctx, Buffer& b, VkDeviceSize need) {
  if (b.buffer != VK_NULL_HANDLE && b.size >= need) return;
  ctx.destroy_buffer(b);
  b = ctx.create_device_buffer(need);
}

// Same for persistently mapped host-visible buffers.
void ensure_host_buffer(Context& ctx, Buffer& b, VkDeviceSize need, bool readback = false) {
  if (b.buffer != VK_NULL_HANDLE && b.size >= need) return;
  ctx.destroy_buffer(b);
  b = ctx.create_host_buffer(need, readback);
}

}  // namespace

BatchDecoder::BatchDecoder(Context& ctx, const DecodeTables& tables, std::string spirv,
                           uint32_t subgroup_size, uint32_t max_workers, uint32_t budget)
    : ctx_(&ctx),
      tables_(tables),
      subgroup_size_(subgroup_size),
      max_workers_(max_workers),
      budget_(budget != 0 ? budget : kDefaultBudget) {
  // `ctx` must outlive this BatchDecoder (buffers/pipeline are created there).
  spirv_ = spirv.empty() ? shader_path("parse_subgroup.spv") : std::move(spirv);

  // Specialization constant id 0 = local_size_x (the shader declares
  // layout(local_size_x_id = 0)); also pin requiredSubgroupSize, so a workgroup is
  // exactly ONE subgroup on every driver. subgroup_size 0 = the device's default
  // subgroup size. (Without this, the shader's declared default local size can
  // span several subgroups, e.g. 4 on lavapipe's 8-wide subgroups, and llvmpipe
  // then mis-executes the subgroup barriers of the working subgroup once the
  // other subgroups of the workgroup have exited.)
  const DeviceInfo& info = ctx_->info();
  const uint32_t size = subgroup_size_ != 0 ? subgroup_size_ : info.subgroup_size;
  if (size != 0) {
    const uint32_t spec = size;
    const std::span<const uint32_t> spec_span(&spec, 1);
    const bool pin = size >= info.min_subgroup_size && size <= info.max_subgroup_size;
    pipeline_ =
        ctx_->create_compute_pipeline(spirv_, sizeof(DecodePush), spec_span, pin ? size : 0);
  } else {
    pipeline_ = ctx_->create_compute_pipeline(spirv_, sizeof(DecodePush));
  }

  // The DecodeTables struct itself lives in a small device buffer, uploaded once.
  tables_buf_ = ctx_->create_device_buffer(sizeof(DecodeTables));
  ctx_->upload(tables_buf_, &tables_, sizeof(DecodeTables));

  // The scratch arena is a single allocation: never pick more workers than fit
  // into the device's maximum allocation size (lavapipe caps at 2 GiB, for
  // example, while reporting a huge device-local heap).
  VkPhysicalDeviceMaintenance3Properties maint3{};
  maint3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &maint3;
  vkGetPhysicalDeviceProperties2(ctx_->physical_device(), &props2);
  const uint64_t max_alloc = static_cast<uint64_t>(maint3.maxMemoryAllocationSize);
  const uint64_t by_alloc = max_alloc == 0
                                ? 1024
                                : std::max<uint64_t>(
                                      1, max_alloc / static_cast<uint64_t>(VBR_DEC_SCRATCH_BYTES));
  scratch_worker_cap_ = static_cast<uint32_t>(std::min<uint64_t>(by_alloc, 1024));
  // Budget-aware: also cap the scratch arena at 1/8 of the VRAM budget (0 budget = no cap).
  if (const uint64_t budget = ctx_->memory_budget_bytes(); budget != 0) {
    scratch_worker_cap_ = std::min<uint32_t>(
        scratch_worker_cap_,
        static_cast<uint32_t>(std::max<uint64_t>(
            1, (budget / 8) / static_cast<uint64_t>(VBR_DEC_SCRATCH_BYTES))));
  }
}

BatchDecoder::~BatchDecoder() {
  if (ctx_ == nullptr) return;
  ctx_->destroy_pipeline(pipeline_);
  ctx_->destroy_buffer(tables_buf_);
  ctx_->destroy_buffer(input_buf_);
  ctx_->destroy_buffer(output_buf_);
  ctx_->destroy_buffer(results_buf_);
  ctx_->destroy_buffer(scratch_buf_);
  ctx_->destroy_buffer(jobs_buf_);
  ctx_->destroy_buffer(order_buf_);
  ctx_->destroy_buffer(counter_buf_);
}

uint32_t BatchDecoder::auto_worker_count() const {
  // Scratch is the dominant per-worker cost: cap the arena at 1/4 of the
  // device-local memory and never exceed 1024 workers.
  const uint64_t local = static_cast<uint64_t>(ctx_->info().device_local_bytes);
  const uint64_t by_memory = local / 4 / static_cast<uint64_t>(VBR_DEC_SCRATCH_BYTES);
  const uint64_t n = std::min<uint64_t>(by_memory, 1024);
  return n == 0 ? 1 : static_cast<uint32_t>(n);
}

std::vector<BatchOutput> BatchDecoder::decode(std::span<const BatchInput> inputs,
                                              BatchStats* stats) {
  const size_t n = inputs.size();
  if (n == 0) {
    if (stats != nullptr) *stats = BatchStats{};
    return {};
  }
  if (n > UINT32_MAX) throw std::length_error("BatchDecoder: more jobs than UINT32_MAX");

  // --- layout: 4-aligned stream offsets, >= 8 zero padding bytes per input ----
  std::vector<RawJob> jobs(n);
  uint64_t in_total = 0;
  uint64_t out_total = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t sz = inputs[i].compressed.size();
    if (sz > static_cast<uint64_t>(UINT32_MAX)) {
      throw std::length_error("BatchDecoder: compressed stream larger than UINT32_MAX bytes");
    }
    jobs[i].in_off = in_total;
    jobs[i].in_size = static_cast<uint32_t>(sz);
    in_total += align4(sz) + 8;
    jobs[i].out_off = out_total;
    jobs[i].out_capacity = inputs[i].out_capacity;
    out_total += align4(inputs[i].out_capacity);
  }
  std::vector<uint8_t> packed(in_total, 0);  // zero padding included
  for (size_t i = 0; i < n; ++i) {
    const uint64_t sz = inputs[i].compressed.size();
    if (sz != 0) std::memcpy(packed.data() + jobs[i].in_off, inputs[i].compressed.data(), sz);
  }

  std::vector<uint8_t> arena;
  const std::vector<DecodeResult> results = decode_raw(packed, jobs, out_total, arena, stats);

  const auto t0 = Clock::now();
  std::vector<BatchOutput> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i].result = results[i];
    const uint32_t osz = results[i].out_size;
    if (osz != 0) {
      out[i].bytes.resize(osz);
      std::memcpy(out[i].bytes.data(), arena.data() + jobs[i].out_off, osz);
    }
  }
  if (stats != nullptr) stats->download_ms += ms_between(t0, Clock::now());
  return out;
}

std::vector<DecodeResult> BatchDecoder::decode_raw(std::span<const uint8_t> input,
                                                   std::span<const RawJob> raw,
                                                   uint64_t arena_bytes,
                                                   std::vector<uint8_t>& arena,
                                                   BatchStats* stats) {
  const size_t n = raw.size();
  arena.clear();
  if (n == 0) {
    if (stats != nullptr) *stats = BatchStats{};
    return {};
  }
  if (n > UINT32_MAX) throw std::length_error("BatchDecoder: more jobs than UINT32_MAX");
  Context& ctx = *ctx_;

  for (size_t i = 0; i < n; ++i) {
    const RawJob& j = raw[i];
    if ((j.in_off & 3u) != 0 || (j.out_off & 3u) != 0 ||
        j.in_off + align4(j.in_size) + 8 > input.size() ||
        j.out_off + j.out_capacity > arena_bytes) {
      throw std::invalid_argument("BatchDecoder::decode_raw: job " + std::to_string(i) +
                                  " violates the input / arena layout");
    }
  }
  const uint64_t in_total = std::max<uint64_t>(input.size(), 4);

  // --- worker count: one persistent-worker subgroup per workgroup -------------
  const uint32_t cap = max_workers_ != 0 ? max_workers_ : auto_worker_count();
  const uint32_t workers =
      std::min<uint32_t>(static_cast<uint32_t>(n), std::min(cap, scratch_worker_cap_));

  // --- buffers (reused across calls, grown on demand) --------------------------
  ensure_device_buffer(ctx, input_buf_, in_total);
  ensure_device_buffer(ctx, output_buf_, std::max<uint64_t>(arena_bytes, 1));
  ensure_device_buffer(ctx, results_buf_, n * sizeof(DecodeResult));
  ensure_device_buffer(ctx, scratch_buf_,
                       static_cast<uint64_t>(workers) * static_cast<uint64_t>(VBR_DEC_SCRATCH_BYTES));
  ensure_host_buffer(ctx, jobs_buf_, n * sizeof(DecodeJob));
  ensure_host_buffer(ctx, order_buf_, n * sizeof(uint32_t));
  ensure_host_buffer(ctx, counter_buf_, VBR_DEC_CONTROL_WORDS(workers) * sizeof(uint32_t),
                     /*readback=*/true);

  // --- control data ------------------------------------------------------------------
  std::vector<DecodeJob> jobs(n);
  std::vector<uint32_t> order(n);
  std::vector<DecodeResult> results_init(n);
  uint64_t in_bytes = 0;
  for (size_t i = 0; i < n; ++i) {
    const RawJob& j = raw[i];
    in_bytes += j.in_size;
    jobs[i] = DecodeJob{input_buf_.address + j.in_off, output_buf_.address + j.out_off, j.in_size,
                        j.out_capacity, j.out_start, j.flags};
    order[i] = static_cast<uint32_t>(i);
    results_init[i] = DecodeResult{VBR_DEC_ERR_NOT_RUN, 0, 0, 0};
  }
  // Processing order: largest compressed input first (minimises tail latency).
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return jobs[a].in_size > jobs[b].in_size;
  });

  const auto t_upload_begin = Clock::now();
  if (!input.empty()) ctx.upload(input_buf_, input.data(), input.size());
  ctx.upload(results_buf_, results_init.data(), n * sizeof(DecodeResult));
  std::memcpy(jobs_buf_.mapped, jobs.data(), n * sizeof(DecodeJob));
  std::memcpy(order_buf_.mapped, order.data(), n * sizeof(uint32_t));
  uint32_t* control = static_cast<uint32_t*>(counter_buf_.mapped);
  control[0] = 0;
  control[1] = 0;
  for (uint32_t w = 0; w < workers; ++w) control[2 + w] = VBR_DEC_NO_RESUME;
  const auto t_upload_end = Clock::now();

  // --- one dispatch of `workers` workgroups ------------------------------------
  DecodePush push{};
  push.jobs_addr = jobs_buf_.address;
  push.results_addr = results_buf_.address;
  push.order_addr = order_buf_.address;
  push.scratch_addr = scratch_buf_.address;
  push.tables_addr = tables_buf_.address;
  push.counter_addr = counter_buf_.address;
  push.job_count = static_cast<uint32_t>(n);
  push.worker_count = workers;
  push.budget = budget_;

  // One submission per dispatch until no job is suspended and the queue is drained. Progress:
  // every dispatch either finishes or advances each suspended job by its full budget.
  uint32_t dispatches = 0;
  double max_dispatch_ms = 0.0;
  for (;;) {
    control[1] = 0;
    vmaFlushAllocation(ctx.allocator(), counter_buf_.allocation, 0, VK_WHOLE_SIZE);
    const auto td = Clock::now();
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      ctx.cmd_dispatch(cmd, pipeline_, &push, workers);
    });
    max_dispatch_ms = std::max(max_dispatch_ms, ms_between(td, Clock::now()));
    ++dispatches;
    // submit_and_wait waited for the queue (its fence/semaphore wait makes device writes
    // available); invalidate in case the memory type is not host-coherent.
    vmaInvalidateAllocation(ctx.allocator(), counter_buf_.allocation, 0, VK_WHOLE_SIZE);
    if (control[1] == 0 && control[0] >= static_cast<uint32_t>(n)) break;
  }
  const auto t_gpu_end = Clock::now();

  // --- download results + the written part of the arena --------------------------
  std::vector<DecodeResult> results(n);
  ctx.download(results_buf_, results.data(), n * sizeof(DecodeResult));

  uint64_t out_bytes = 0;
  uint64_t out_end = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t osz = results[i].out_size;
    if (osz != 0 && static_cast<uint64_t>(raw[i].out_start) + osz > raw[i].out_capacity) {
      throw std::runtime_error("BatchDecoder: job " + std::to_string(i) +
                               " reports out_size beyond out_capacity (bug)");
    }
    out_bytes += osz;
    if (osz != 0) out_end = std::max(out_end, raw[i].out_off + raw[i].out_start + osz);
  }

  // Bulk download: one staging-ring transfer of output_buf_'s [0, out_end) range. A single call
  // keeps the download cost low even with thousands of streams.
  if (out_end != 0) {
    arena.resize(out_end);
    ctx.download(output_buf_, arena.data(), out_end);
  }
  const auto t_download_end = Clock::now();

  if (stats != nullptr) {
    stats->upload_ms = ms_between(t_upload_begin, t_upload_end);
    stats->gpu_ms = ms_between(t_upload_end, t_gpu_end);
    stats->download_ms = ms_between(t_gpu_end, t_download_end);
    stats->worker_count = workers;
    stats->dispatches = dispatches;
    stats->max_dispatch_ms = max_dispatch_ms;
    stats->in_bytes = in_bytes;
    stats->out_bytes = out_bytes;
  }
  return results;
}

}  // namespace vbr