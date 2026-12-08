#include "zopfli_parser.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vbr {

namespace {

void grid(uint64_t groups, uint32_t& gx, uint32_t& gy) { GpuScan::grid_for(groups, gx, gy); }

}  // namespace

void ZopfliParser::create_pipelines(Context& ctx) {
  // 64-bit shared atomics variant where the device has them (identical results);
  // VBR_ZP_NO_INT64=1 forces the portable 32-bit variant (tests run both).
  const char* no64 = std::getenv("VBR_ZP_NO_INT64");
  dp_int64_ = ctx.info().shared_int64_atomics && !(no64 != nullptr && *no64 != '\0' && *no64 != '0');
  dp_ = ctx.create_compute_pipeline(shader_path(dp_int64_ ? "zopfli_dp_i64.spv" : "zopfli_dp.spv"),
                                    sizeof(ZopfliDpPush));
  seam_ = ctx.create_compute_pipeline(shader_path("zopfli_seam.spv"), sizeof(ZopfliSeamPush));
  final_ = ctx.create_compute_pipeline(shader_path("zopfli_final.spv"), sizeof(ZopfliFinalPush));
  tokpos_ =
      ctx.create_compute_pipeline(shader_path("zopfli_tokpos.spv"), sizeof(ZopfliTokposPush));
  emit_ = ctx.create_compute_pipeline(shader_path("zopfli_emit.spv"), sizeof(ZopfliEmitPush));
  litcopy_ =
      ctx.create_compute_pipeline(shader_path("zopfli_litcopy.spv"), sizeof(ZopfliLitcopyPush));
  costs_p_ =
      ctx.create_compute_pipeline(shader_path("zopfli_costs.spv"), sizeof(ZopfliCostsPush));
}

std::vector<VkDeviceSize> ZopfliParser::workspace_parts(uint32_t max_n, uint32_t max_regions) {
  max_n = std::max(max_n, 1u);
  const VkDeviceSize n1 = VkDeviceSize(max_n) + 1;
  const VkDeviceSize nt = tiles(max_n);
  const VkDeviceSize nr = std::max(max_regions, 1u);
  return {VkDeviceSize(max_n) * 8,
          nt * VBR_ZP_WARM * 8,
          nt * 16,
          n1 * 8,
          n1 * 4,
          n1 * 4,
          VkDeviceSize(token_cap(max_n)) * 4,
          nr * VBR_ZP_TAB_SIZE * 4,
          nr * VBR_ZP_TAB_SIZE * 4,
          GpuScan::status_bytes(n1)};
}

ZopfliParser::ZopfliParser(Context& ctx)
    : ctx_(&ctx), max_n_(0), scan_(ctx, 1) {
  create_pipelines(ctx);
}

ZopfliParser::ZopfliParser(Context& ctx, uint32_t max_n)
    : ctx_(&ctx), max_n_(std::max(max_n, 1u)), scan_(ctx, uint64_t(std::max(max_n, 1u)) + 1) {
  if (max_n >= (1u << 28)) throw std::invalid_argument("ZopfliParser: max_n >= 2^28");
  create_pipelines(ctx);
  const VkDeviceSize n1 = VkDeviceSize(max_n_) + 1;
  const VkDeviceSize nt = tiles(max_n_);
  main_ = ctx.create_device_buffer(VkDeviceSize(max_n_) * 8);
  warm_ = ctx.create_device_buffer(nt * VBR_ZP_WARM * 8);
  join_ = ctx.create_device_buffer(nt * 16);
  fin_ = ctx.create_device_buffer(n1 * 8);
  mark_ = ctx.create_device_buffer(n1 * 4);
  litf_ = ctx.create_device_buffer(n1 * 4);
  tokpos_b_ = ctx.create_device_buffer(VkDeviceSize(token_cap(max_n_)) * 4);
  hist_ = ctx.create_device_buffer(nt * VBR_ZP_TAB_SIZE * 4);
  costs_ = ctx.create_device_buffer(nt * VBR_ZP_TAB_SIZE * 4);
  ws_.max_n = max_n_;
  ws_.max_regions = uint32_t(nt);
  ws_.main = main_;
  ws_.warm = warm_;
  ws_.join = join_;
  ws_.fin = fin_;
  ws_.mark = mark_;
  ws_.litf = litf_;
  ws_.tokpos = tokpos_b_;
  ws_.hist = hist_;
  ws_.costs = costs_;
  ws_.scan_status = scan_.status_buffer();
}

ZopfliParser::~ZopfliParser() {
  for (Pipeline* p : {&dp_, &seam_, &final_, &tokpos_, &emit_, &litcopy_, &costs_p_}) {
    ctx_->destroy_pipeline(*p);
  }
  for (Buffer* b : {&main_, &warm_, &join_, &fin_, &mark_, &litf_, &tokpos_b_, &hist_, &costs_}) {
    ctx_->destroy_buffer(*b);
  }
}

void ZopfliParser::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                 const std::string& prefix) const {
  const char* names[] = {"main", "warm", "join", "fin", "mark", "litf", "tokpos", "hist", "costs"};
  const Buffer* bufs[] = {&main_, &warm_, &join_, &fin_, &mark_, &litf_, &tokpos_b_, &hist_, &costs_};
  for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
    out.emplace_back(prefix + names[i], bufs[i]->size);
  }
  out.emplace_back(prefix + "scan_status", scan_.device_bytes());
}

void ZopfliParser::record_dp(VkCommandBuffer cmd, const ZopfliDpArgs& a,
                             const ZopfliWorkspace& ws) const {
  if (a.n > ws.max_n || (a.use_costs && regions(a.n, std::max(a.region_tiles, 1u)) > ws.max_regions)) throw std::invalid_argument("ZopfliParser::record_dp: n > max_n");
  if (a.K < 1 || a.K > VBR_ZP_MAX_K || a.region_tiles == 0 || a.max_zopfli_len < 4 ||
      a.max_zopfli_len > 511) {  // ring probe lengths are packed in 9 bits
    throw std::invalid_argument("ZopfliParser::record_dp: bad K / region_tiles / max_zopfli_len");
  }
  const uint32_t tend = std::min(a.tile_end, tiles(a.n));
  if (a.tile_begin >= tend) return;
  if ((a.abs_base & 3u) != 0 || a.back_base > a.abs_base) {
    throw std::invalid_argument("ZopfliParser::record_dp: bad abs_base / back_base");
  }
  if (domain_begin(a.tile_begin) < a.cand_base ||
      std::min(a.n, tend * VBR_ZP_TILE) > a.cand_end) {
    throw std::invalid_argument("ZopfliParser::record_dp: candidates do not cover the tiles");
  }
  ZopfliDpPush pc{};
  pc.data = a.data;
  pc.cands = a.cands;
  pc.dcands = a.dcands;
  pc.costs = a.use_costs ? ws.costs.address : 0;
  pc.main_out = ws.main.address;
  pc.warm_out = ws.warm.address;
  pc.n = a.n;
  pc.K = a.K;
  pc.cand_base = a.cand_base;
  pc.cand_end = a.cand_end;
  pc.tile_begin = a.tile_begin;
  pc.tile_end = tend;
  pc.window = a.window;
  pc.max_zopfli_len = a.max_zopfli_len;
  pc.region_tiles = a.region_tiles;
  pc.abs_base = a.abs_base;
  pc.back_base = a.back_base;
  pc.short_mask = a.short_mask;
  uint32_t gx = 0, gy = 0;
  grid(tend - a.tile_begin, gx, gy);
  Context::cmd_dispatch(cmd, dp_, &pc, gx, gy);
  Context::cmd_barrier(cmd);
}

void ZopfliParser::record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a,
                                 const ZopfliWorkspace& ws) const {
  if (a.n > ws.max_n) throw std::invalid_argument("ZopfliParser::record_finish: n > max_n");
  if (a.collect_hist && regions(a.n, std::max(a.region_tiles, 1u)) > ws.max_regions) {
    throw std::invalid_argument("ZopfliParser::record_finish: too many cost regions");
  }
  const uint32_t n = a.n;
  const uint32_t nt = tiles(n);
  uint32_t gx = 0, gy = 0;
  if (a.collect_hist) {
    Context::cmd_fill(cmd, ws.hist, 0);
  }
  if (nt > 0) {
    ZopfliSeamPush sp{ws.main.address, ws.warm.address, ws.join.address, n, nt};
    Context::cmd_dispatch(cmd, seam_, &sp, (nt + VBR_ZP_WG - 1) / VBR_ZP_WG);
    Context::cmd_barrier(cmd);
  }
  ZopfliFinalPush fp{ws.main.address, ws.warm.address, ws.join.address, ws.fin.address,
                     ws.mark.address, ws.litf.address, n, nt};
  grid((uint64_t(n) + VBR_ZP_WG) / VBR_ZP_WG, gx, gy);  // n + 1 threads
  Context::cmd_dispatch(cmd, final_, &fp, gx, gy);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, ws.mark.address, ws.mark.address, uint64_t(n) + 1, ws.scan_status);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, ws.litf.address, ws.litf.address, uint64_t(n) + 1, ws.scan_status);
  Context::cmd_barrier(cmd);
  const uint32_t cap = token_cap(n);
  ZopfliTokposPush tp{ws.fin.address, ws.mark.address, ws.tokpos.address, n, cap};
  Context::cmd_dispatch(cmd, tokpos_, &tp, gx, gy);
  Context::cmd_barrier(cmd);
  ZopfliEmitPush ep{};
  ep.fin = ws.fin.address;
  ep.tokpos = ws.tokpos.address;
  ep.tokidx = ws.mark.address;
  ep.litidx = ws.litf.address;
  ep.tokens = a.tokens;
  ep.counts = a.counts;
  ep.hist = a.collect_hist ? ws.hist.address : 0;
  ep.n = n;
  ep.cap = cap;
  ep.region_tiles = a.region_tiles;
  ep.window = a.window;
  ep.abs_base = a.abs_base;
  uint32_t ex = 0, ey = 0;
  grid((uint64_t(cap) + VBR_ZP_WG - 1) / VBR_ZP_WG, ex, ey);
  Context::cmd_dispatch(cmd, emit_, &ep, ex, ey);
  if (n > 0) {
    ZopfliLitcopyPush lp{a.data, ws.fin.address, ws.litf.address, a.lits,
                         a.collect_hist ? ws.hist.address : 0, n, a.region_tiles};
    uint32_t lx = 0, ly = 0;
    grid((uint64_t(n) + VBR_ZP_WG - 1) / VBR_ZP_WG, lx, ly);
    Context::cmd_dispatch(cmd, litcopy_, &lp, lx, ly);
  }
  Context::cmd_barrier(cmd);
}

void ZopfliParser::record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles,
                                const ZopfliWorkspace& ws) const {
  const uint32_t r = regions(n, region_tiles);
  if (r == 0) return;
  if (r > ws.max_regions) throw std::invalid_argument("ZopfliParser::record_costs: too many regions");
  ZopfliCostsPush cp{ws.hist.address, ws.costs.address, r, 0};
  uint32_t gx = 0, gy = 0;
  grid(r, gx, gy);
  Context::cmd_dispatch(cmd, costs_p_, &cp, gx, gy);
  Context::cmd_barrier(cmd);
}

}  // namespace vbr
