#include "match_finder.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vbr {

namespace {

// Splits a 1-D workgroup count into a 2-D grid with x <= grid_x.
void grid_2d(uint32_t groups, uint32_t grid_x, uint32_t& gx, uint32_t& gy) {
  gx = std::min(groups, grid_x);
  gy = gx == 0 ? 0 : (groups + gx - 1) / gx;
}

}  // namespace

// --- RadixSortGpu ----------------------------------------------------------------------------

RadixSortGpu::RadixSortGpu(Context& ctx, uint32_t required_subgroup_size) : ctx_(&ctx) {
  // radix_scatter.comp sizes its per-subgroup digit-count table with a spec constant.
  const uint32_t min_sg = std::max(1u, ctx.info().min_subgroup_size);
  const uint32_t max_subgroups[1] = {std::max(1u, 256u / min_sg)};
  const uint32_t scatter_shared = max_subgroups[0] * 256 * sizeof(uint32_t);
  if (scatter_shared > ctx.info().max_compute_shared_memory) {
    throw std::runtime_error("RadixSortGpu: radix_scatter needs " +
                             std::to_string(scatter_shared) + " bytes of shared memory (min "
                             "subgroup size " + std::to_string(min_sg) + ")");
  }
  const uint32_t rs = required_subgroup_size;
  hist_ = ctx.create_compute_pipeline(shader_path("radix_hist.spv"), sizeof(RadixHistPush), {}, rs);
  scan_ = ctx.create_compute_pipeline(shader_path("radix_scan.spv"), sizeof(RadixScanPush), {}, rs);
  scatter_ = ctx.create_compute_pipeline(shader_path("radix_scatter.spv"),
                                         sizeof(RadixScatterPush), max_subgroups, rs);
}

RadixSortGpu::~RadixSortGpu() {
  ctx_->destroy_pipeline(scatter_);
  ctx_->destroy_pipeline(scan_);
  ctx_->destroy_pipeline(hist_);
}

bool RadixSortGpu::record(VkCommandBuffer cmd, const RadixSortArgs& a) const {
  if (a.n > kMaxN) throw std::invalid_argument("RadixSortGpu: n > 2^28");
  if (a.key_bits > 32) throw std::invalid_argument("RadixSortGpu: key_bits > 32");
  const uint32_t np = passes(a.key_bits);
  if (a.n <= 1 || np == 0) return true;

  const uint32_t t = tiles(a.n);
  const uint64_t hist = a.scratch;
  const uint64_t totals = a.scratch + uint64_t(256) * t * sizeof(uint32_t);
  uint32_t gx = 0, gy = 0;
  grid_2d(t, kGridX, gx, gy);

  uint64_t kin = a.keys_a, vin = a.vals_a, kout = a.keys_b, vout = a.vals_b;
  for (uint32_t p = 0; p < np; ++p) {
    const uint32_t shift = 8 * p;
    const RadixHistPush hp{kin, hist, a.n, shift, t, 0};
    Context::cmd_dispatch(cmd, hist_, &hp, gx, gy);
    Context::cmd_barrier(cmd);
    const RadixScanPush sp{hist, totals, t, 0};
    Context::cmd_dispatch(cmd, scan_, &sp, 256);
    Context::cmd_barrier(cmd);
    const RadixScatterPush xp{kin, vin, kout, vout, hist, totals, a.n, shift, t, 0};
    Context::cmd_dispatch(cmd, scatter_, &xp, gx, gy);
    Context::cmd_barrier(cmd);
    std::swap(kin, kout);
    std::swap(vin, vout);
  }
  return np % 2 == 0;
}

bool RadixSortGpu::sort(const RadixSortArgs& args) {
  bool in_a = true;
  ctx_->submit_and_wait([&](VkCommandBuffer cmd) { in_a = record(cmd, args); });
  return in_a;
}

// --- MatchFinder ------------------------------------------------------------------------------

MatchFinder::MatchFinder(Context& ctx) : ctx_(&ctx), sorter_(ctx) {
  keys_ = ctx.create_compute_pipeline(shader_path("match_keys.spv"), sizeof(MatchKeysPush));
  gather_ = ctx.create_compute_pipeline(shader_path("match_find_gather.spv"),
                                       sizeof(MatchGatherPush));
  find_ = ctx.create_compute_pipeline(shader_path("match_find.spv"), sizeof(MatchFindPush));
  count_ = ctx.create_compute_pipeline(shader_path("match_find_count.spv"), sizeof(MatchCountPush));
}

MatchFinder::~MatchFinder() {
  release();
  ctx_->destroy_pipeline(count_);
  ctx_->destroy_pipeline(find_);
  ctx_->destroy_pipeline(gather_);
  ctx_->destroy_pipeline(keys_);
}

void MatchFinder::release() {
  ctx_->destroy_buffer(keys_a_);
  ctx_->destroy_buffer(vals_a_);
  ctx_->destroy_buffer(keys_b_);
  ctx_->destroy_buffer(vals_b_);
  ctx_->destroy_buffer(scratch_);
  capacity_ = 0;
}

void MatchFinder::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                const std::string& prefix) const {
  out.emplace_back(prefix + "keys_a", keys_a_.size);
  out.emplace_back(prefix + "vals_a", vals_a_.size);
  out.emplace_back(prefix + "keys_b", keys_b_.size);
  out.emplace_back(prefix + "vals_b", vals_b_.size);
  out.emplace_back(prefix + "sort_scratch", scratch_.size);
}

void MatchFinder::reserve(uint32_t n) {
  if (n > RadixSortGpu::kMaxN) throw std::invalid_argument("MatchFinder: n > 2^28");
  if (n <= capacity_ && keys_a_.buffer != VK_NULL_HANDLE) return;
  release();
  const uint32_t cap = std::max(n, 1u);
  const VkDeviceSize bytes = VkDeviceSize(cap) * sizeof(uint32_t);
  keys_a_ = ctx_->create_device_buffer(bytes);
  vals_a_ = ctx_->create_device_buffer(bytes);
  keys_b_ = ctx_->create_device_buffer(bytes);
  vals_b_ = ctx_->create_device_buffer(bytes);
  scratch_ = ctx_->create_device_buffer(RadixSortGpu::scratch_bytes(cap));
  capacity_ = cap;
}

namespace {
VkDeviceSize align256(VkDeviceSize x) { return (x + 255) & ~VkDeviceSize(255); }
}  // namespace

VkDeviceSize MatchFinder::workspace_bytes(uint32_t n) {
  const uint32_t cap = std::max(n, 1u);
  return 4 * align256(VkDeviceSize(cap) * 4) + align256(RadixSortGpu::scratch_bytes(cap));
}

MatchFinderWorkspace MatchFinder::workspace_at(uint64_t base, uint32_t n) {
  const uint32_t cap = std::max(n, 1u);
  const VkDeviceSize a = align256(VkDeviceSize(cap) * 4);
  MatchFinderWorkspace ws;
  ws.keys_a = base;
  ws.vals_a = base + a;
  ws.keys_b = base + 2 * a;
  ws.vals_b = base + 3 * a;
  ws.scratch = base + 4 * a;
  ws.capacity = cap;
  return ws;
}

MatchFinderWorkspace MatchFinder::own_ws() const {
  MatchFinderWorkspace ws;
  ws.keys_a = keys_a_.address;
  ws.vals_a = vals_a_.address;
  ws.keys_b = keys_b_.address;
  ws.vals_b = vals_b_.address;
  ws.scratch = scratch_.address;
  ws.capacity = capacity_;
  ws.sorted_in_a = sorted_in_a_;
  return ws;
}

void MatchFinder::record_index(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n) {
  if (n > capacity_ || keys_a_.buffer == VK_NULL_HANDLE) {
    throw std::invalid_argument("MatchFinder: reserve(" + std::to_string(n) + ") was not called");
  }
  MatchFinderWorkspace ws = own_ws();
  record_index(cmd, data_addr, n, ws);
  sorted_in_a_ = ws.sorted_in_a;
}

void MatchFinder::record_index(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                               MatchFinderWorkspace& ws) const {
  if (n > ws.capacity) throw std::invalid_argument("MatchFinder: workspace too small");
  if (data_addr % 8 != 0) throw std::invalid_argument("MatchFinder: data not 8-byte aligned");
  if (n == 0) return;

  uint32_t gx = 0, gy = 0;
  grid_2d((n + 255) / 256, kGridX, gx, gy);
  const MatchKeysPush kp{data_addr, ws.keys_a, ws.vals_a, n, 0};
  Context::cmd_dispatch(cmd, keys_, &kp, gx, gy);
  Context::cmd_barrier(cmd);

  RadixSortArgs sa;
  sa.keys_a = ws.keys_a;
  sa.vals_a = ws.vals_a;
  sa.keys_b = ws.keys_b;
  sa.vals_b = ws.vals_b;
  sa.scratch = ws.scratch;
  sa.n = n;
  sa.key_bits = 32;
  ws.sorted_in_a = sorter_.record(cmd, sa);  // ends with a barrier

  // Bytes 4..11 of every sorted entry into the ping-pong buffers the sort no longer needs.
  const MatchGatherPush gp{ws.sorted_vals(), data_addr, ws.ext_lo(), ws.ext_hi(), n, 0};
  Context::cmd_dispatch(cmd, gather_, &gp, gx, gy);
  Context::cmd_barrier(cmd);
}

void MatchFinder::record_candidates(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                                    const MatchFindParams& p, uint32_t begin, uint32_t end,
                                    uint64_t out_addr, uint64_t counts_addr) {
  if (n > capacity_ || keys_a_.buffer == VK_NULL_HANDLE) {
    throw std::invalid_argument("MatchFinder: reserve(" + std::to_string(n) + ") was not called");
  }
  record_candidates(cmd, data_addr, n, p, begin, end, out_addr, counts_addr, own_ws());
}

namespace {
void check_cand_args(uint32_t n, const MatchFindParams& p, uint32_t begin, uint32_t end,
                     uint64_t data_addr, uint64_t out_addr, const MatchFinderWorkspace& ws) {
  if (n > ws.capacity) throw std::invalid_argument("MatchFinder: workspace too small");
  if (p.K < 1 || p.K > 8) throw std::invalid_argument("MatchFinder: K must be 1..8");
  if (p.max_len > 65535) throw std::invalid_argument("MatchFinder: max_len > 65535");
  if (p.min_len < 1) throw std::invalid_argument("MatchFinder: min_len must be >= 1");
  if (data_addr % 8 != 0) throw std::invalid_argument("MatchFinder: data not 8-byte aligned");
  if (begin > end || end > n) throw std::invalid_argument("MatchFinder: bad position range");
  if (out_addr % 8 != 0) throw std::invalid_argument("MatchFinder: out not 8-byte aligned");
}
}  // namespace

void MatchFinder::record_candidates(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                                    const MatchFindParams& p, uint32_t begin, uint32_t end,
                                    uint64_t out_addr, uint64_t counts_addr,
                                    const MatchFinderWorkspace& ws, uint64_t cover_addr) const {
  check_cand_args(n, p, begin, end, data_addr, out_addr, ws);
  if (begin == end) return;
  record_candidates_sorted(cmd, data_addr, n, p, begin, end, 0, n, out_addr, ws, cover_addr);
  record_counts(cmd, out_addr, counts_addr, end - begin, p.K);
}

void MatchFinder::record_candidates_sorted(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                                           const MatchFindParams& p, uint32_t begin, uint32_t end,
                                           uint32_t s_begin, uint32_t s_end, uint64_t out_addr,
                                           const MatchFinderWorkspace& ws, uint64_t cover_addr) const {
  check_cand_args(n, p, begin, end, data_addr, out_addr, ws);
  if (cover_addr % 4 != 0) throw std::invalid_argument("MatchFinder: cover not 4-byte aligned");
  if (s_begin > s_end || s_end > n) throw std::invalid_argument("MatchFinder: bad sorted range");
  if (begin == end || s_begin == s_end) return;

  uint32_t gx = 0, gy = 0;
  grid_2d((s_end - s_begin + 255) / 256, kGridX, gx, gy);
  const MatchFindPush fp{ws.sorted_keys(),
                         ws.sorted_vals(),
                         data_addr,
                         out_addr,
                         ws.ext_lo(),
                         ws.ext_hi(),
                         n,
                         p.window,
                         p.max_len,
                         p.R,
                         p.K,
                         p.min_len,
                         begin,
                         end,
                         s_begin,
                         s_end,
                         cover_addr};
  Context::cmd_dispatch(cmd, find_, &fp, gx, gy);
  Context::cmd_barrier(cmd);
}

void MatchFinder::record_counts(VkCommandBuffer cmd, uint64_t cands_addr, uint64_t counts_addr,
                                uint32_t m, uint32_t K) const {
  if (m == 0) return;
  uint32_t gx = 0, gy = 0;
  const MatchCountPush cp{cands_addr, counts_addr, m, K};
  grid_2d((m + 255) / 256, kGridX, gx, gy);
  Context::cmd_dispatch(cmd, count_, &cp, gx, gy);
  Context::cmd_barrier(cmd);
}

void MatchFinder::record(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                         const MatchFindParams& p, uint64_t out_addr, uint64_t counts_addr) {
  record_index(cmd, data_addr, n);
  record_candidates(cmd, data_addr, n, p, 0, n, out_addr, counts_addr);
}

void MatchFinder::find(uint64_t data_addr, uint32_t n, const MatchFindParams& params,
                       uint64_t out_addr, uint64_t counts_addr) {
  reserve(n);
  ctx_->submit_and_wait([&](VkCommandBuffer cmd) {
    record(cmd, data_addr, n, params, out_addr, counts_addr);
  });
}

}  // namespace vbr
