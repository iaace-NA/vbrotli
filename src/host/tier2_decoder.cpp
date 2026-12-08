// Implementation of vbr::Tier2Decoder. See tier2_decoder.h and the header of
// src/shaders/decompress/parse_tokens.comp.
#include "tier2_decoder.h"

#include "../refdec/refdec_layout.h"
#include "vbr_shared.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

static_assert((VBR_SCR_TOTAL_WORDS + 256u + 65536u) * 4u <= VBR_DEC_SCRATCH_BYTES,
              "decoder save area / chase memo list do not fit the scratch slice");

namespace vbr {
namespace {

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr uint64_t kTile = Materializer::kTileBytes;  // 4096
constexpr uint64_t kFiller = 65536;                    // zeroed filler area at LiteralBuf[0, 64K)

uint64_t align4(uint64_t v) { return (v + 3) / 4 * 4; }
uint64_t region_of(uint32_t cap) { return (uint64_t(cap) + kTile - 1) / kTile * kTile; }
uint64_t tok_cap_of(uint32_t cap) { return uint64_t(cap) + region_of(cap) / 65535 + 2; }
uint64_t blk_of(uint32_t cap) { return uint64_t(cap) / 32 + 1; }

// Mirrors of parse_tokens.comp.
struct Tier2Job {
  uint64_t in_addr, out_addr, tok_addr, blk_addr;
  uint32_t in_size, out_capacity, tok_cap, region_size, lit_base, filler_lit, pad0, pad1;
};
static_assert(sizeof(Tier2Job) == 64);
struct Tier2Result {
  uint32_t status, out_size, in_consumed, detail, tokens, tokens_total, literals, chases, hops,
      max_hops, pad0, pad1;
};
static_assert(sizeof(Tier2Result) == 48);
struct Tier2Push {
  uint64_t jobs, results, order, scratch, tables, control, lit;
  uint32_t job_count, worker_count, budget, pad0;
};
static_assert(sizeof(Tier2Push) == 72);

void ensure_device(Context& ctx, Buffer& b, VkDeviceSize need) {
  need = std::max<VkDeviceSize>(need, 16);
  if (b.buffer != VK_NULL_HANDLE && b.size >= need) return;
  ctx.destroy_buffer(b);
  b = ctx.create_device_buffer(need);
}
void ensure_host(Context& ctx, Buffer& b, VkDeviceSize need, bool readback) {
  need = std::max<VkDeviceSize>(need, 16);
  if (b.buffer != VK_NULL_HANDLE && b.size >= need) return;
  ctx.destroy_buffer(b);
  b = ctx.create_host_buffer(need, readback);
}

void fill(VkCommandBuffer cmd, const Buffer& b, VkDeviceSize off, VkDeviceSize size, uint32_t v) {
  if (size == 0) return;
  vkCmdFillBuffer(cmd, b.buffer, off, (size + 3) / 4 * 4, v);
}

}  // namespace

Tier2Decoder::Tier2Decoder(Context& ctx, const DecodeTables& tables, const Options& opts)
    : ctx_(&ctx), tables_(tables), opts_(opts) {
  budget_ = opts_.budget != 0 ? opts_.budget : kDefaultBudget;
  if (opts_.spirv.empty()) opts_.spirv = shader_path("parse_tokens.spv");
  if (opts_.batch_out_bytes == 0) {
    constexpr uint64_t kMiB = 1ull << 20;
    const uint64_t budget = ctx.memory_budget_bytes();
    if (budget == 0) {
      opts_.batch_out_bytes = 128ull * kMiB;
    } else {
      uint64_t pow2 = budget / 64;  // largest power of two <= budget / 64 (clamped below)
      uint64_t p = 1;
      while (p * 2 <= pow2) p *= 2;
      opts_.batch_out_bytes = std::clamp<uint64_t>(p, 16 * kMiB, 128 * kMiB);
    }
  }

  const DeviceInfo& info = ctx.info();
  const uint32_t size = opts_.subgroup_size != 0 ? opts_.subgroup_size : info.subgroup_size;
  if (size != 0) {
    const uint32_t spec = size;
    const bool pin = size >= info.min_subgroup_size && size <= info.max_subgroup_size;
    pipeline_ = ctx.create_compute_pipeline(opts_.spirv, sizeof(Tier2Push),
                                            std::span<const uint32_t>(&spec, 1), pin ? size : 0);
  } else {
    pipeline_ = ctx.create_compute_pipeline(opts_.spirv, sizeof(Tier2Push));
  }
  tables_buf_ = ctx.create_device_buffer(sizeof(DecodeTables));
  ctx.upload(tables_buf_, &tables_, sizeof(DecodeTables));

  VkPhysicalDeviceMaintenance3Properties maint3{};
  maint3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &maint3;
  vkGetPhysicalDeviceProperties2(ctx.physical_device(), &props2);
  const uint64_t max_alloc = maint3.maxMemoryAllocationSize;
  const uint64_t by_alloc =
      max_alloc == 0 ? 1024 : std::max<uint64_t>(1, max_alloc / VBR_DEC_SCRATCH_BYTES);
  scratch_worker_cap_ = static_cast<uint32_t>(std::min<uint64_t>(by_alloc, 1024));
  // Budget-aware: also cap the scratch arena at 1/8 of the VRAM budget (0 budget = no cap).
  if (const uint64_t budget = ctx.memory_budget_bytes(); budget != 0) {
    scratch_worker_cap_ = std::min<uint32_t>(
        scratch_worker_cap_,
        static_cast<uint32_t>(std::max<uint64_t>(
            1, (budget / 8) / static_cast<uint64_t>(VBR_DEC_SCRATCH_BYTES))));
  }
  ts_period_ns_ = props2.properties.limits.timestampPeriod;

  VkQueryPoolCreateInfo qi{};
  qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 4;
  if (vkCreateQueryPool(ctx.device(), &qi, nullptr, &ts_pool_) != VK_SUCCESS) {
    throw VulkanError(VK_ERROR_INITIALIZATION_FAILED, "Tier2Decoder: vkCreateQueryPool");
  }
}

Tier2Decoder::~Tier2Decoder() {
  if (ctx_ == nullptr) return;
  mat_.reset();
  if (ts_pool_ != VK_NULL_HANDLE) vkDestroyQueryPool(ctx_->device(), ts_pool_, nullptr);
  ctx_->destroy_pipeline(pipeline_);
  for (Buffer* b : {&tables_buf_, &input_buf_, &out_buf_, &tok_buf_, &blk_buf_, &lit_buf_,
                    &results_buf_, &scratch_buf_, &jobs_buf_, &order_buf_, &control_buf_}) {
    ctx_->destroy_buffer(*b);
  }
}

uint32_t Tier2Decoder::auto_worker_count() const {
  const uint64_t local = ctx_->info().device_local_bytes;
  const uint64_t n = std::min<uint64_t>(local / 8 / VBR_DEC_SCRATCH_BYTES, 1024);
  return n == 0 ? 1 : static_cast<uint32_t>(n);
}

void Tier2Decoder::ensure_materializer(uint64_t tokens, uint64_t out_size) {
  if (mat_ && tokens <= mat_tokens_ && out_size <= mat_out_) return;
  mat_.reset();
  mat_tokens_ = std::max(tokens, mat_tokens_);
  mat_out_ = std::max(out_size, mat_out_);
  Materializer::Tables t;
  t.dict = tables_.dict_addr;
  t.lut = tables_.dict_lut_addr;
  t.transforms = tables_.transforms_addr;
  t.affixes = tables_.affixes_addr;
  mat_ = std::make_unique<Materializer>(*ctx_, t, mat_tokens_, mat_out_);
}

std::vector<Tier2Output> Tier2Decoder::decode(std::span<const BatchInput> inputs,
                                              Tier2Stats* stats) {
  Tier2Stats st;
  std::vector<Tier2Output> out(inputs.size());
  size_t begin = 0;
  while (begin < inputs.size()) {
    size_t end = begin;
    uint64_t region = 0;
    while (end < inputs.size()) {
      const uint64_t r = region_of(inputs[end].out_capacity);
      if (end > begin && region + r > opts_.batch_out_bytes) break;
      region += r;
      ++end;
    }
    run_batch(inputs, begin, end, out, st);
    begin = end;
  }
  if (stats != nullptr) *stats = st;
  return out;
}

void Tier2Decoder::run_batch(std::span<const BatchInput> inputs, size_t begin, size_t end,
                             std::vector<Tier2Output>& outs, Tier2Stats& st) {
  Context& ctx = *ctx_;
  const size_t n = end - begin;

  // --- layout ---------------------------------------------------------------------------------
  std::vector<uint64_t> in_off(n), out_off(n), tok_off(n), blk_off(n), lit_off(n);
  uint64_t in_total = 0, out_total = 0, tok_total = 0, blk_total = 0, lit_total = kFiller;
  uint64_t predicted_units = 0;  // conservative Pass 1 work-unit bound (single-submission check)
  for (size_t i = 0; i < n; ++i) {
    const BatchInput& in = inputs[begin + i];
    const uint64_t sz = in.compressed.size();
    if (sz > UINT32_MAX) throw std::length_error("Tier2Decoder: compressed stream > 4 GiB");
    const uint32_t cap = in.out_capacity;
    in_off[i] = in_total;
    in_total += align4(sz) + 8;
    out_off[i] = out_total;
    out_total += region_of(cap);
    tok_off[i] = tok_total;
    tok_total += tok_cap_of(cap);
    blk_off[i] = blk_total;
    blk_total += blk_of(cap);
    lit_off[i] = lit_total;
    lit_total += cap;
    // <= 5 units per output byte (2-byte copies), + chase charges, + 512 per input byte
    // (meta-block headers), see dec_driver.glsl / parse_tokens.comp.
    predicted_units += 32 * uint64_t(cap) + 512 * sz + 1024;
  }
  if (out_total > Materializer::kMaxOutSize || tok_total > Materializer::kMaxTokens ||
      lit_total > UINT32_MAX) {
    throw std::length_error("Tier2Decoder: batch exceeds the materializer limits");
  }

  const uint32_t cap_workers = opts_.max_workers != 0 ? opts_.max_workers : auto_worker_count();
  const uint32_t workers =
      std::min<uint32_t>(static_cast<uint32_t>(n), std::min(cap_workers, scratch_worker_cap_));

  ensure_device(ctx, input_buf_, in_total);
  ensure_device(ctx, out_buf_, out_total);
  ensure_device(ctx, tok_buf_, tok_total * sizeof(BrotliToken));
  ensure_device(ctx, blk_buf_, blk_total * 8);
  ensure_device(ctx, lit_buf_, lit_total);
  ensure_device(ctx, results_buf_, n * sizeof(Tier2Result));
  ensure_device(ctx, scratch_buf_, uint64_t(workers) * VBR_DEC_SCRATCH_BYTES);
  ensure_host(ctx, jobs_buf_, n * sizeof(Tier2Job), false);
  ensure_host(ctx, order_buf_, n * sizeof(uint32_t), false);
  ensure_host(ctx, control_buf_, VBR_DEC_CONTROL_WORDS(workers) * sizeof(uint32_t), true);
  if (out_total != 0) ensure_materializer(tok_total, out_total);

  // --- inputs, jobs, order ----------------------------------------------------------------------
  const auto t_up = Clock::now();
  std::vector<uint8_t> packed(in_total, 0);
  std::vector<Tier2Job> jobs(n);
  std::vector<uint32_t> order(n);
  std::vector<Tier2Result> rinit(n);
  for (size_t i = 0; i < n; ++i) {
    const BatchInput& in = inputs[begin + i];
    if (!in.compressed.empty()) {
      std::memcpy(packed.data() + in_off[i], in.compressed.data(), in.compressed.size());
    }
    Tier2Job& j = jobs[i];
    j = Tier2Job{};
    j.in_addr = input_buf_.address + in_off[i];
    j.out_addr = out_buf_.address + out_off[i];
    j.tok_addr = tok_buf_.address + tok_off[i] * sizeof(BrotliToken);
    j.blk_addr = blk_buf_.address + blk_off[i] * 8;
    j.in_size = static_cast<uint32_t>(in.compressed.size());
    j.out_capacity = in.out_capacity;
    j.tok_cap = static_cast<uint32_t>(tok_cap_of(in.out_capacity));
    j.region_size = static_cast<uint32_t>(region_of(in.out_capacity));
    j.lit_base = static_cast<uint32_t>(lit_off[i]);
    j.filler_lit = 0;
    order[i] = static_cast<uint32_t>(i);
    rinit[i] = Tier2Result{};
    rinit[i].status = VBR_DEC_ERR_NOT_RUN;
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](uint32_t a, uint32_t b) { return jobs[a].in_size > jobs[b].in_size; });
  ctx.upload(input_buf_, packed.data(), in_total);
  ctx.upload(results_buf_, rinit.data(), n * sizeof(Tier2Result));
  std::memcpy(jobs_buf_.mapped, jobs.data(), n * sizeof(Tier2Job));
  std::memcpy(order_buf_.mapped, order.data(), n * sizeof(uint32_t));
  vmaFlushAllocation(ctx.allocator(), jobs_buf_.allocation, 0, VK_WHOLE_SIZE);
  vmaFlushAllocation(ctx.allocator(), order_buf_.allocation, 0, VK_WHOLE_SIZE);
  uint32_t* control = static_cast<uint32_t*>(control_buf_.mapped);
  control[0] = 0;
  control[1] = 0;
  for (uint32_t w = 0; w < workers; ++w) control[2 + w] = VBR_DEC_NO_RESUME;
  st.upload_ms += ms_between(t_up, Clock::now());

  Tier2Push push{};
  push.jobs = jobs_buf_.address;
  push.results = results_buf_.address;
  push.order = order_buf_.address;
  push.scratch = scratch_buf_.address;
  push.tables = tables_buf_.address;
  push.control = control_buf_.address;
  push.lit = lit_buf_.address;
  push.job_count = static_cast<uint32_t>(n);
  push.worker_count = workers;
  push.budget = budget_;

  Materializer::Job mjob;
  mjob.tokens = tok_buf_.address;
  mjob.n = tok_total;
  mjob.literals = lit_buf_.address;
  mjob.literals_size = lit_total;
  mjob.out = out_buf_.address;
  mjob.out_size = out_total;

  auto stamps_ms = [&](uint32_t a, uint32_t b) {
    uint64_t t[2] = {0, 0};
    vkGetQueryPoolResults(ctx.device(), ts_pool_, a, 1, sizeof(uint64_t), &t[0], sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkGetQueryPoolResults(ctx.device(), ts_pool_, b, 1, sizeof(uint64_t), &t[1], sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return double(t[1] - t[0]) * double(ts_period_ns_) * 1e-6;
  };
  auto stamp = [&](VkCommandBuffer cmd, uint32_t q) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_pool_, q);
  };

  // --- Pass 1 (+ Pass 2 in the same command buffer when it is predicted to finish) -------------
  const auto t_gpu = Clock::now();
  const bool single = out_total != 0 && predicted_units <= budget_;
  bool first = true;
  bool done = false;
  bool mat_done = false;
  while (!done) {
    control[1] = 0;
    vmaFlushAllocation(ctx.allocator(), control_buf_.allocation, 0, VK_WHOLE_SIZE);
    const bool with_mat = first && single;
    const auto td = Clock::now();
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      vkCmdResetQueryPool(cmd, ts_pool_, 0, 4);
      if (first) {
        fill(cmd, tok_buf_, 0, tok_total * sizeof(BrotliToken), 0);
        fill(cmd, blk_buf_, 0, blk_total * 8, 0);
        fill(cmd, lit_buf_, 0, kFiller, 0);
        Context::cmd_barrier(cmd);
      }
      stamp(cmd, 0);
      ctx.cmd_dispatch(cmd, pipeline_, &push, workers);
      Context::cmd_barrier(cmd);
      stamp(cmd, 1);
      if (with_mat) {
        mat_->record(cmd, mjob);
        Context::cmd_barrier(cmd);
        stamp(cmd, 2);
      }
    });
    st.max_dispatch_ms = std::max(st.max_dispatch_ms, ms_between(td, Clock::now()));
    ++st.submissions;
    ++st.dispatches;
    st.pass1_ms += stamps_ms(0, 1);
    vmaInvalidateAllocation(ctx.allocator(), control_buf_.allocation, 0, VK_WHOLE_SIZE);
    done = control[1] == 0 && control[0] >= static_cast<uint32_t>(n);
    if (with_mat && done) {
      st.pass2_ms += stamps_ms(1, 2);
      mat_done = true;
    }
    first = false;
  }
  if (out_total != 0 && !mat_done) {
    const auto td = Clock::now();
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      vkCmdResetQueryPool(cmd, ts_pool_, 0, 4);
      stamp(cmd, 2);
      mat_->record(cmd, mjob);
      Context::cmd_barrier(cmd);
      stamp(cmd, 3);
    });
    st.max_dispatch_ms = std::max(st.max_dispatch_ms, ms_between(td, Clock::now()));
    ++st.submissions;
    st.pass2_ms += stamps_ms(2, 3);
  }
  st.wall_ms += ms_between(t_gpu, Clock::now());

  // --- results + output -------------------------------------------------------------------------
  const auto t_dn = Clock::now();
  if (out_total != 0) {
    const Materializer::Result mr = mat_->read_result(mjob);
    if (!mr.ok(out_total)) {
      throw std::runtime_error("Tier2Decoder: materializer failed (errors " +
                               std::to_string(mr.errors) + ", unresolved " +
                               std::to_string(mr.unresolved) + ", total " +
                               std::to_string(mr.total) + " of " + std::to_string(out_total) +
                               ")");
    }
  }
  std::vector<Tier2Result> res(n);
  ctx.download(results_buf_, res.data(), n * sizeof(Tier2Result));
  std::vector<uint8_t> stage(out_total);
  if (out_total != 0) ctx.download(out_buf_, stage.data(), out_total);
  for (size_t i = 0; i < n; ++i) {
    const Tier2Result& r = res[i];
    Tier2Output& o = outs[begin + i];
    o.result = DecodeResult{r.status, r.out_size, r.in_consumed, r.detail};
    if (r.out_size > inputs[begin + i].out_capacity) {
      throw std::runtime_error("Tier2Decoder: stream reports out_size beyond out_capacity (bug)");
    }
    o.bytes.assign(stage.begin() + static_cast<ptrdiff_t>(out_off[i]),
                   stage.begin() + static_cast<ptrdiff_t>(out_off[i] + r.out_size));
    o.tokens = r.tokens;
    o.literals = r.literals;
    o.chases = r.chases;
    o.chase_steps = r.hops;
    o.max_chase_steps = r.max_hops;
    st.out_bytes += r.out_size;
    st.tokens += r.tokens;
    st.in_bytes += inputs[begin + i].compressed.size();
  }
  st.download_ms += ms_between(t_dn, Clock::now());
  st.token_slots += tok_total;
  st.region_bytes += out_total;
  st.worker_count = workers;
  ++st.batches;

  last_streams_ = static_cast<uint32_t>(n);
  last_tokens_ = n == 1 ? res[0].tokens_total : 0;
  last_region_ = out_total;
  last_lit_size_ = lit_total;
}

double Tier2Decoder::bench_pass2(uint32_t iters, uint64_t* bytes) {
  if (last_streams_ != 1 || !mat_ || last_tokens_ == 0) {
    throw std::logic_error("Tier2Decoder::bench_pass2: the last batch must hold one stream");
  }
  Materializer::Job mjob;
  mjob.tokens = tok_buf_.address;
  mjob.n = last_tokens_;
  mjob.literals = lit_buf_.address;
  mjob.literals_size = last_lit_size_;
  mjob.out = out_buf_.address;
  mjob.out_size = last_region_;
  std::vector<double> ms;
  for (uint32_t k = 0; k < std::max(iters, 1u); ++k) {
    ctx_->submit_and_wait([&](VkCommandBuffer cmd) {
      vkCmdResetQueryPool(cmd, ts_pool_, 0, 4);
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_pool_, 0);
      mat_->record(cmd, mjob);
      Context::cmd_barrier(cmd);
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, ts_pool_, 1);
    });
    uint64_t t[2] = {0, 0};
    vkGetQueryPoolResults(ctx_->device(), ts_pool_, 0, 2, sizeof(t), t, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    ms.push_back(double(t[1] - t[0]) * double(ts_period_ns_) * 1e-6);
    const Materializer::Result mr = mat_->read_result(mjob);
    if (!mr.ok(last_region_)) throw std::runtime_error("Tier2Decoder::bench_pass2: materializer failed");
  }
  std::sort(ms.begin(), ms.end());
  if (bytes != nullptr) *bytes = last_region_;
  return ms[ms.size() / 2];
}

std::vector<BrotliToken> Tier2Decoder::last_tokens(uint64_t count) {
  count = std::min<uint64_t>(count, tok_buf_.size / sizeof(BrotliToken));
  std::vector<BrotliToken> t(count);
  if (count != 0) ctx_->download(tok_buf_, t.data(), count * sizeof(BrotliToken));
  return t;
}

}  // namespace vbr
