#include "zopfli_parser.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vbr {

namespace {

void grid(uint64_t groups, uint32_t& gx, uint32_t& gy) { GpuScan::grid_for(groups, gx, gy); }

// zopfli_dp push of the "counters" variant (ZopfliDpPush + the counter buffer).
struct ZopfliDpDbgPush {
  ZopfliDpPush base;
  uint64_t dbg;
};
static_assert(sizeof(ZopfliDpDbgPush) == 104);
// ... of the "litpos" variant.
struct ZopfliDpLitPush {
  ZopfliDpPush base;
  uint64_t litpos;
};
static_assert(sizeof(ZopfliDpLitPush) == 104);
// ... of the "tt" variant (zopfli_dp_tt.comp).
struct ZopfliDpTtPush {
  ZopfliDpPush base;
  uint64_t scratch;
};
static_assert(sizeof(ZopfliDpTtPush) == 104);
// ... of its long-match interior skipping variant (TT_SKIP).
struct ZopfliDpTtSkipPush {
  ZopfliDpTtPush tt;
  uint32_t skip_len;
  uint32_t pad;
};
static_assert(sizeof(ZopfliDpTtSkipPush) == 112);
// ... of the "prof" variant.
struct ZopfliDpProfPush {
  ZopfliDpPush base;
  uint64_t prof;
};
static_assert(sizeof(ZopfliDpProfPush) == 104);
// zopfli_dp SPIR-V suffix of the fast mask / prof flag (default geometry and NCACHE only).
std::string fast_suffix(uint32_t fast, uint32_t prof) {
  std::string s;
  if (fast != 0) s += "_f" + std::to_string(fast);
  if (prof == 1) s += "_prof";
  if (prof == 2) s += "_profc";
  return s;
}

}  // namespace

std::string ZopfliVariant::geo_suffix() const {
  if (same_geometry_as_default()) return "";
  return "_t" + std::to_string(tile) + "_w" + std::to_string(warm);
}

std::string ZopfliVariant::dp_suffix() const {
  if (tt != 0) return "_tt_l" + std::to_string(tt) + (skip != 0 ? "_sk" : "") + (nokey ? "_nk" : "") +
                       geo_suffix();
  std::string s = geo_suffix();
  if (ncache != 0) s += "_nc" + std::to_string(ncache);
  if (counters) s += "_dbg";
  if (litpos) s += "_lit";
  s += fast_suffix(fast, prof);
  return s;
}

uint32_t ZopfliVariant::region_tiles(uint32_t default_tiles) const {
  const uint64_t r = (uint64_t(default_tiles) * VBR_ZP_TILE + tile / 2) / tile;
  return uint32_t(std::max<uint64_t>(r, 1));
}

bool ZopfliParser::fast_subgroup_ok() const {
  const auto& i = ctx_->info();
  return i.subgroup_size >= 8 && i.subgroup_size <= 128 && i.min_subgroup_size >= 8 && i.max_subgroup_size <= 128;
}

namespace {
// requiredSubgroupSize of the zopfli_dp_tt pipelines: one wave32 per workgroup where the device
// can run 32-wide subgroups among several sizes (RDNA wave32 / wave64); 0 = the device default.
uint32_t tt_required_subgroup(const DeviceInfo& ci) {
  return (ci.min_subgroup_size <= 32 && ci.max_subgroup_size >= 32 &&
          ci.max_subgroup_size != ci.min_subgroup_size) ? 32u : 0u;
}
}  // namespace

bool ZopfliParser::tt_subgroup_ok(uint32_t lanes) const {
  const DeviceInfo& ci = ctx_->info();
  const uint32_t req = tt_required_subgroup(ci);
  const uint32_t sg = req != 0 ? req : ci.subgroup_size;
  return lanes >= 1 && lanes <= sg && sg <= 32 && 32 % sg == 0;
}

const ZopfliParser::VariantPipes* ZopfliParser::find_variant(const ZopfliVariant& v) const {
  for (const VariantPipes& p : variants_) {
    if (p.v == v) return &p;
  }
  return nullptr;
}

VkDeviceSize ZopfliParser::tt_scratch_bytes(uint32_t tiles, const ZopfliVariant& v) {
  const VkDeviceSize tpw = v.tt_tiles_per_group();
  if (tpw == 0) return 0;
  const VkDeviceSize groups = (tiles + tpw - 1) / tpw;
  const VkDeviceSize nodes = VkDeviceSize(v.tile) + v.warm + 1;
  return groups * (2 * nodes * tpw * 16 + tpw * 1024);  // zopfli_dp_tt.comp: A, B, literals
}

void ZopfliParser::prepare_variant(const ZopfliVariant& v) {
  if (v.is_default() || find_variant(v) != nullptr) return;
  const uint32_t max_domain = v.tt != 0 ? 16384 + 128 : VBR_ZP_DOMAIN;
  if (v.warm > v.tile || v.tile + v.warm > max_domain || v.tile % 4 != 0 || v.warm % 4 != 0 ||
      (v.counters && v.litpos) ||
      (v.tt != 0 && ((v.tt != 1 && v.tt != 4 && v.tt != 8) || v.ncache != 0 || v.counters || v.litpos ||
                     v.fast != 0 || v.prof != 0)) ||
      ((v.skip != 0 || v.nokey) && v.tt != 8)) {
    throw std::invalid_argument("ZopfliParser: unsupported variant geometry");
  }
  if ((v.fast != 0 || v.prof) &&
      (!v.same_geometry_as_default() || v.ncache != 0 || v.counters || v.litpos || v.fast > kZpFastAll)) {
    throw std::invalid_argument("ZopfliParser: fast / prof variants need the default geometry and NCACHE");
  }
  if (v.prof > 2 || (v.prof == 1 && !ctx_->info().shader_device_clock) ||
      (v.prof == 2 && !ctx_->info().shader_subgroup_clock)) {
    throw std::invalid_argument("ZopfliParser: prof variant needs the shader clock (VBR_SHADER_CLOCK=1)");
  }
  if ((v.fast & (kZpFastSgProbe | kZpFastUni)) != 0 && !fast_subgroup_ok()) {
    throw std::invalid_argument("ZopfliParser: fast sgprobe variant needs subgroup sizes 8..128");
  }
  VariantPipes p;
  p.v = v;
  Context& ctx = *ctx_;
  const std::string g = v.geo_suffix();
  // create_compute_pipeline throws when the SPIR-V of a variant was not compiled.
  // the DP variant of the same flavour as the production DP (zopfli_dp_i64* / zopfli_dp*)
  const std::string dp = v.tt != 0 ? "zopfli_dp" : (dp_int64_ ? "zopfli_dp_i64" : "zopfli_dp");
  if (v.tt != 0) {
    const uint32_t req = tt_required_subgroup(ctx.info());
    if (!tt_subgroup_ok(v.tt)) {
      throw std::invalid_argument("ZopfliParser: tt lanes need a subgroup of lanes..32 threads");
    }
    p.dp = ctx.create_compute_pipeline(shader_path(dp + v.dp_suffix() + ".spv"),
                                       v.skip != 0 ? sizeof(ZopfliDpTtSkipPush) : sizeof(ZopfliDpTtPush),
                                       {}, req);
    if (max_n_ > 0) {
      // own scratch for dispatches of up to 4 MiB of tiles (test_zopfli segments)
      const VkDeviceSize need = tt_scratch_bytes(tiles(std::min(max_n_, 4u << 20), v.tile), v);
      if (tt_scratch_.size < need) {
        ctx.destroy_buffer(tt_scratch_);
        tt_scratch_ = ctx.create_device_buffer(need);
      }
    }
  } else {
    const uint32_t push = (v.counters || v.litpos || v.prof) ? sizeof(ZopfliDpDbgPush) : sizeof(ZopfliDpPush);
    p.dp = ctx.create_compute_pipeline(shader_path(dp + v.dp_suffix() + ".spv"), push);
    if ((v.fast & kZpFastNoShort) != 0) {
      const uint32_t f = v.fast & ~uint32_t(kZpFastNoShort);
      p.dp_short = ctx.create_compute_pipeline(shader_path(dp + fast_suffix(f, v.prof) + ".spv"), push);
    }
  }
  p.seam = ctx.create_compute_pipeline(shader_path("zopfli_seam" + g + ".spv"), sizeof(ZopfliSeamPush));
  p.final = ctx.create_compute_pipeline(shader_path("zopfli_final" + g + ".spv"), sizeof(ZopfliFinalPush));
  p.emit = ctx.create_compute_pipeline(shader_path("zopfli_emit" + g + ".spv"), sizeof(ZopfliEmitPush));
  p.litcopy =
      ctx.create_compute_pipeline(shader_path("zopfli_litcopy" + g + ".spv"), sizeof(ZopfliLitcopyPush));
  variants_.push_back(p);
  if (v.counters && counters_.buffer == VK_NULL_HANDLE) {
    counters_ = ctx.create_device_buffer(kZcNum * 8);
    ctx.fill_zero(counters_);
  }
  if (v.prof && prof_.buffer == VK_NULL_HANDLE) {
    prof_ = ctx.create_device_buffer((2 + 32 * kZpProfSubgroups) * 4);
    ctx.fill_zero(prof_);
  }
}

void ZopfliParser::reset_prof() {
  if (prof_.buffer != VK_NULL_HANDLE) ctx_->fill_zero(prof_);
}

void ZopfliParser::read_prof(uint64_t* out) {
  if (prof_.buffer == VK_NULL_HANDLE) return;
  std::vector<uint32_t> v(2 + 32 * kZpProfSubgroups);
  ctx_->download(prof_, v.data(), v.size() * 4);
  if (v[0] != 0) out[0] = v[0];
  for (uint32_t i = 0; i < 16 * kZpProfSubgroups; ++i) {
    out[1 + i] += uint64_t(v[2 + 2 * i]) | (uint64_t(v[3 + 2 * i]) << 32);
  }
  ctx_->fill_zero(prof_);
}

void ZopfliParser::reset_counters() {
  if (counters_.buffer != VK_NULL_HANDLE) ctx_->fill_zero(counters_);
}

void ZopfliParser::read_counters(uint64_t* out) {
  if (counters_.buffer == VK_NULL_HANDLE) return;
  uint32_t v[2 * kZcNum] = {};
  ctx_->download(counters_, v, sizeof(v));
  for (uint32_t i = 0; i < kZcNum; ++i) out[i] += uint64_t(v[2 * i]) | (uint64_t(v[2 * i + 1]) << 32);
  ctx_->fill_zero(counters_);
}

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

std::vector<VkDeviceSize> ZopfliParser::workspace_parts(uint32_t max_n, uint32_t max_regions,
                                                        const ZopfliVariant& v) {
  max_n = std::max(max_n, 1u);
  const VkDeviceSize n1 = VkDeviceSize(max_n) + 1;
  const VkDeviceSize nt = tiles(max_n, v.tile);
  const VkDeviceSize nr = std::max(max_regions, 1u);
  return {VkDeviceSize(max_n) * 8,
          nt * v.warm * 8,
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
  for (VariantPipes& v : variants_) {
    for (Pipeline* p : {&v.dp, &v.seam, &v.final, &v.emit, &v.litcopy, &v.dp_short}) {
      ctx_->destroy_pipeline(*p);
    }
  }
  ctx_->destroy_buffer(counters_);
  ctx_->destroy_buffer(tt_scratch_);
  ctx_->destroy_buffer(prof_);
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
  const uint32_t T = a.variant.tile;
  const VariantPipes* vp = a.variant.is_default() ? nullptr : find_variant(a.variant);
  if (!a.variant.is_default() && vp == nullptr) {
    throw std::invalid_argument("ZopfliParser::record_dp: variant not prepared");
  }
  if (a.n > ws.max_n || (a.use_costs && regions(a.n, std::max(a.region_tiles, 1u), T) > ws.max_regions)) throw std::invalid_argument("ZopfliParser::record_dp: n > max_n");
  if (a.K < 1 || a.K > VBR_ZP_MAX_K || a.region_tiles == 0 || a.max_zopfli_len < 4 ||
      a.max_zopfli_len > 511) {  // ring probe lengths are packed in 9 bits
    throw std::invalid_argument("ZopfliParser::record_dp: bad K / region_tiles / max_zopfli_len");
  }
  const uint32_t tend = std::min(a.tile_end, tiles(a.n, T));
  if (a.tile_begin >= tend) return;
  if ((a.abs_base & 3u) != 0 || a.back_base > a.abs_base) {
    throw std::invalid_argument("ZopfliParser::record_dp: bad abs_base / back_base");
  }
  if (domain_begin(a.tile_begin, T, a.variant.warm) < a.cand_base ||
      std::min(a.n, tend * T) > a.cand_end) {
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
  if (vp != nullptr && a.variant.tt != 0) {
    const uint32_t tpw = a.variant.tt_tiles_per_group();
    VkDeviceAddress scr = a.tt_scratch;
    if (scr == 0) {
      if (tt_scratch_.size < tt_scratch_bytes(tend - a.tile_begin, a.variant)) {
        throw std::invalid_argument("ZopfliParser::record_dp: tt variant without scratch");
      }
      scr = tt_scratch_.address;
    }
    grid((tend - a.tile_begin + tpw - 1) / tpw, gx, gy);
    const ZopfliDpTtPush tp{pc, scr};
    if (a.variant.skip != 0) {
      const ZopfliDpTtSkipPush sp{tp, a.variant.skip, a.variant.skip_mode};
      Context::cmd_dispatch(cmd, vp->dp, &sp, gx, gy);
      Context::cmd_barrier(cmd);
      return;
    }
    Context::cmd_dispatch(cmd, vp->dp, &tp, gx, gy);
    Context::cmd_barrier(cmd);
    return;
  }
  grid(tend - a.tile_begin, gx, gy);
  if (vp != nullptr && (a.variant.fast != 0 || a.variant.prof)) {
    // fast & kZpFastNoShort is the short_mask == 0 kernel: else the same variant without it
    const Pipeline& p = ((a.variant.fast & kZpFastNoShort) != 0 && a.short_mask != 0) ? vp->dp_short : vp->dp;
    if (a.variant.prof) {
      const ZopfliDpProfPush pp{pc, prof_.address};
      Context::cmd_dispatch(cmd, p, &pp, gx, gy);
    } else {
      Context::cmd_dispatch(cmd, p, &pc, gx, gy);
    }
  } else if (vp != nullptr && a.variant.counters) {
    const ZopfliDpDbgPush dp{pc, counters_.address};
    Context::cmd_dispatch(cmd, vp->dp, &dp, gx, gy);
  } else if (vp != nullptr && a.variant.litpos) {
    if (a.litpos == 0) throw std::invalid_argument("ZopfliParser::record_dp: litpos variant without costs");
    const ZopfliDpLitPush lp{pc, a.litpos};
    Context::cmd_dispatch(cmd, vp->dp, &lp, gx, gy);
  } else {
    Context::cmd_dispatch(cmd, vp != nullptr ? vp->dp : dp_, &pc, gx, gy);
  }
  Context::cmd_barrier(cmd);
}

void ZopfliParser::record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a,
                                 const ZopfliWorkspace& ws) const {
  if (a.n > ws.max_n) throw std::invalid_argument("ZopfliParser::record_finish: n > max_n");
  if (a.collect_hist && regions(a.n, std::max(a.region_tiles, 1u), a.variant.tile) > ws.max_regions) {
    throw std::invalid_argument("ZopfliParser::record_finish: too many cost regions");
  }
  const uint32_t n = a.n;
  const VariantPipes* vp = a.variant.same_geometry_as_default() ? nullptr : find_variant(a.variant);
  if (!a.variant.same_geometry_as_default() && vp == nullptr) {
    throw std::invalid_argument("ZopfliParser::record_finish: variant not prepared");
  }
  const uint32_t nt = tiles(n, a.variant.tile);
  uint32_t gx = 0, gy = 0;
  if (a.collect_hist) {
    Context::cmd_fill(cmd, ws.hist, 0);
  }
  if (nt > 0) {
    ZopfliSeamPush sp{ws.main.address, ws.warm.address, ws.join.address, n, nt};
    Context::cmd_dispatch(cmd, vp != nullptr ? vp->seam : seam_, &sp, (nt + VBR_ZP_WG - 1) / VBR_ZP_WG);
    Context::cmd_barrier(cmd);
  }
  ZopfliFinalPush fp{ws.main.address, ws.warm.address, ws.join.address, ws.fin.address,
                     ws.mark.address, ws.litf.address, n, nt};
  grid((uint64_t(n) + VBR_ZP_WG) / VBR_ZP_WG, gx, gy);  // n + 1 threads
  Context::cmd_dispatch(cmd, vp != nullptr ? vp->final : final_, &fp, gx, gy);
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
  Context::cmd_dispatch(cmd, vp != nullptr ? vp->emit : emit_, &ep, ex, ey);
  if (n > 0) {
    ZopfliLitcopyPush lp{a.data, ws.fin.address, ws.litf.address, a.lits,
                         a.collect_hist ? ws.hist.address : 0, n, a.region_tiles};
    uint32_t lx = 0, ly = 0;
    grid((uint64_t(n) + VBR_ZP_WG - 1) / VBR_ZP_WG, lx, ly);
    Context::cmd_dispatch(cmd, vp != nullptr ? vp->litcopy : litcopy_, &lp, lx, ly);
  }
  Context::cmd_barrier(cmd);
}

void ZopfliParser::record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles,
                                const ZopfliWorkspace& ws, uint32_t tile) const {
  const uint32_t r = regions(n, region_tiles, tile);
  if (r == 0) return;
  if (r > ws.max_regions) throw std::invalid_argument("ZopfliParser::record_costs: too many regions");
  ZopfliCostsPush cp{ws.hist.address, ws.costs.address, r, 0};
  uint32_t gx = 0, gy = 0;
  grid(r, gx, gy);
  Context::cmd_dispatch(cmd, costs_p_, &cp, gx, gy);
  Context::cmd_barrier(cmd);
}

}  // namespace vbr
