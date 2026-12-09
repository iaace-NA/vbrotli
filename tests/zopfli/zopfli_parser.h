// vbr::ZopfliParser — host side of the q10/q11 tiled optimal parser (zopfli_*.comp; design,
// cost model, seam rule and buffer layouts in src/common/vbr_zopfli_abi.h). Built ahead of its
// milestone as the static lib vbr_zopfli in tests/zopfli.
//
// Per input of n bytes (n <= max_n), per pass:
//   record_dp(...)      once per candidate range: DP for the tiles whose domains it covers
//                       (lets the caller produce MatchCandidate[] in segments, e.g. 64 MiB x K=8).
//                       The DP runs at ~10-25 MB/s: keep each SUBMISSION to a few MiB of tiles
//                       (the amdgpu compute job timeout is ~2 s; test_zopfli uses 2 MiB);
//   record_finish(...)  seams, final path, scans, token + literal emission (+ histograms);
// and for q11 between the passes record_costs(...) (pass-2 cost tables from the histograms that
// the pass-1 record_finish collected). record_* end with a barrier; the caller orders the input
// producers (data / candidates) before them with Context::cmd_barrier.
#pragma once

#include "gpu_scan.h"
#include "vbr_shared.h"
#include "vbr_zopfli_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

// Diagnostic / ablation shader variant of the parser (Milestone 7 Phase B). The default
// (ZopfliVariant{}) is the production SPIR-V; every other combination must be one of the variants
// tests/zopfli/CMakeLists.txt compiles (create_pipelines throws otherwise):
//   geometry (tile, warm) != (VBR_ZP_TILE, VBR_ZP_WARM): zopfli_dp / seam / final / emit / litcopy
//     (and the compressor's zp_tokhist) compiled with that T / W (W <= T, T + W <= 2176 for the
//     32 KiB shared-memory limit); the host sizes warm / join / regions with it;
//   ncache != 0: zopfli_dp with NCACHE = ncache edges per lane cached across phases A..C (else 2;
//     a node has 128 lanes, so its first 128 * ncache edges are cached; compiled: 1, 3, 4, 6, 8);
//   counters: zopfli_dp counting its edges into ZopfliDpCounter (64-bit) counters
//     (ZopfliParser::read_counters);
//   litpos: zopfli_dp_lit, literal edge cost = ZopfliDpArgs::litpos[frame position] (uint32, 1/256
//     bit) instead of the region table (per-position / context-aware literal cost interface; the
//     compressor's zopfli_litctx oracle fills it). Not combinable with counters.
//   tt != 0 (M7 Phase D track 2 prototype): zopfli_dp_tt_l<tt> (zopfli_dp_tt.comp), the tile DP
//     in tt = 1 / 4 / 8 lanes of one subgroup per tile (no barriers / atomics; same paths as
//     zopfli_dp); needs ZopfliDpArgs::tt_scratch (tt_scratch_bytes). Geometries: the default and
//     the _t<T>_w<W> ones compiled for it (also tiles above the 32 KiB shared-memory limit of
//     zopfli_dp: 4096 / 8192 / 16384 with W = 128). Not combinable with ncache / counters / litpos.
//   fast (M7 Phase D Track 1, bit-exact, default geometry / NCACHE only, not with counters /
//     litpos): bit mask of zopfli_dp_f<mask> = kZpFastNoShort (-DVBR_ZP_NOSHORT: phases X1 + X2
//     fused, no barrier 1; only valid with short_mask == 0, so record_dp uses it only for
//     short_mask == 0 and the variant without this bit otherwise), kZpFastNoDist (-DVBR_ZP_NODIST:
//     no s_dist / phase C / barrier 4), kZpFastSgProbe (-DVBR_ZP_SGPROBE: per-subgroup ring probes
//     and short copies, no barrier 2; needs subgroup size 8..128), kZpFastUni (-DVBR_ZP_UNI:
//     wave-uniform LDS reads broadcast into scalar registers; compiled alone and with NoShort only);
//   prof: -DVBR_ZP_PROF per-phase realtime clocks per subgroup (ZopfliParser::read_prof; needs
//     DeviceInfo::shader_device_clock, VBR_SHADER_CLOCK=1), default geometry / NCACHE only.
// Every DP variant exists in both flavours (zopfli_dp<suffix> / zopfli_dp_i64<suffix>); the parser
// uses the flavour of its production DP (dp_int64(), VBR_ZP_NO_INT64).
enum ZopfliFast : uint32_t {
  kZpFastNoShort = 1, kZpFastNoDist = 2, kZpFastSgProbe = 4, kZpFastUni = 8, kZpFastAll = 15
};
struct ZopfliVariant {
  uint32_t tile = VBR_ZP_TILE;
  uint32_t warm = VBR_ZP_WARM;
  uint32_t ncache = 0;  // 0 = shader default (2)
  bool counters = false;
  bool litpos = false;
  uint32_t fast = 0;    // ZopfliFast mask
  uint32_t prof = 0;    // 1 realtime clock ("_prof"), 2 subgroup cycle clock ("_profc")
  uint32_t tt = 0;      // lanes per tile of the tile-per-subgroup DP (1, 4, 8); 0 = zopfli_dp
  // tt == 8 only (M7 Phase D stage C, NOT bit-exact): long-match interior skipping from this
  // match length (zopfli_dp_tt_l8_sk*: nodes inside a match of length >= skip relax no edges)
  uint32_t skip = 0;
  uint32_t skip_mode = 0;  // 0 full interior skip, 1 light (interior keeps candidates' longest edges)
  bool nokey = false;  // tt == 8 only (stage C, NOT bit-exact): cost-only relaxations ("_nk")
  bool is_default() const {
    return tile == VBR_ZP_TILE && warm == VBR_ZP_WARM && ncache == 0 && !counters && !litpos &&
           fast == 0 && !prof && tt == 0 && skip == 0 && !nokey;
  }
  bool same_geometry_as_default() const { return tile == VBR_ZP_TILE && warm == VBR_ZP_WARM; }
  bool operator==(const ZopfliVariant& o) const {
    return tile == o.tile && warm == o.warm && ncache == o.ncache && counters == o.counters &&
           litpos == o.litpos && fast == o.fast && prof == o.prof && tt == o.tt && skip == o.skip &&
           skip_mode == o.skip_mode &&
           nokey == o.nokey;
  }
  // zopfli_dp_tt: tiles per workgroup (= 32 threads / tt lanes).
  uint32_t tt_tiles_per_group() const { return tt == 0 ? 0 : 32 / tt; }
  // SPIR-V name suffixes: geometry ("" or "_t<T>_w<W>"), zopfli_dp (+ "_nc<N>", "_dbg").
  std::string geo_suffix() const;
  std::string dp_suffix() const;
  // Cost-region size in tiles of this geometry for a region of region_tiles default tiles.
  uint32_t region_tiles(uint32_t default_tiles) const;
};

// zopfli_dp edge counters of the "counters" variant (sums over every DP node / chunk evaluated).
// A "round" is one pass of a node's LPN = 128 lanes over its edges (64 before the 512-thread DP).
enum ZopfliDpCounter : uint32_t {
  kZcNodes,          // chunk nodes that relax edges (j < D)
  kZcEdges,          // copy edges relaxed (ecount)
  kZcOverNodes,      // nodes with ecount > 128 * NCACHE (phases B / C recompute the rest)
  kZcOverEdges,      // edges beyond 128 * NCACHE (recomputed by edge_at in phases A, (B,) C)
  kZcRounds,         // sum over chunks of ceil(max over the 4 nodes of ecount / 128)
  kZcOverRounds,     // ... rounds beyond NCACHE
  kZcCandEdges,      // backward-candidate + dictionary edges
  kZcRingEdges,      // ring-probe edges
  kZcShortEdges,     // short copies into the next chunk
  kZcEdgesGt150,     // candidate / ring edges of length > 150 (exist only when max_zopfli_len > 150)
  kZcChunks,         // chunks
  kZcLongEdges,      // single edges of candidates longer than max_zopfli_len
  kZcNodes1Round,    // nodes with 1..128 edges
  kZcNodes2Rounds,   // 129..256
  kZcNodes3Rounds,   // 257..384
  kZcNodes4Rounds,   // > 384
  kZcNum
};

struct ZopfliDpArgs {
  uint32_t n = 0;
  uint32_t K = 8;                 // candidate slots per position (1..8)
  uint32_t cand_base = 0;         // cands cover positions [cand_base, cand_end)
  uint32_t cand_end = 0;
  uint32_t tile_begin = 0;        // tiles [tile_begin, tile_end); their domains
  uint32_t tile_end = 0;          //   [T*t - W, T*(t+1)) must lie inside the candidate range
  uint32_t window = (1u << 22) - 16;
  uint32_t max_zopfli_len = VBR_ZP_MAXZ_Q10;
  uint32_t region_tiles = VBR_ZP_DEFAULT_REGION_TILES;
  bool use_costs = false;         // false: static pass-1 costs; true: tables from record_costs
  // Frame: the parser works on positions [0, n) of a frame starting at absolute input position
  // abs_base (a meta-block); data is the WHOLE input (bytes [0, abs_base + n) + >= 8 readable
  // bytes, 8-byte aligned), cands / dcands / outputs are frame-indexed. Ring probes may reach
  // back_base (<= abs_base) bytes before the frame; dictionary distances use the absolute
  // position. abs_base = back_base = 0: a standalone input.
  uint32_t abs_base = 0;          // multiple of 4
  uint32_t back_base = 0;
  uint32_t short_mask = 0xFFFFFFFFu;  // allowed short-copy candidates (bit idx; 0 = none)
  ZopfliVariant variant{};        // tile / tile_begin / tile_end are in variant.tile units
  VkDeviceAddress litpos = 0;     // variant.litpos: uint32[n] literal cost per frame position
  // variant.tt: node scratch of >= ZopfliParser::tt_scratch_bytes(tile_end - tile_begin, variant)
  // bytes (16-byte aligned); 0 = the parser's own (constructed with max_n, prepare_variant).
  VkDeviceAddress tt_scratch = 0;
  VkDeviceAddress data = 0;
  VkDeviceAddress cands = 0;      // MatchCandidate[(cand_end - cand_base) * K]
  VkDeviceAddress dcands = 0;     // MatchCandidate[n] (dictionary), 0 = none
};

struct ZopfliFinishArgs {
  uint32_t n = 0;
  uint32_t region_tiles = VBR_ZP_DEFAULT_REGION_TILES;
  uint32_t window = (1u << 22) - 16;
  bool collect_hist = false;      // clear + accumulate the region histograms (pass 1 of q11)
  uint32_t abs_base = 0;          // absolute position of the frame (dictionary distances)
  ZopfliVariant variant{};        // geometry of the DP that produced main / warm
  VkDeviceAddress data = 0;       // the FRAME's bytes (n + >= 8 readable), 4-byte aligned
  VkDeviceAddress tokens = 0;     // BrotliToken[token_cap(n)], 16-byte aligned
  VkDeviceAddress lits = 0;       // uint8[max(n, 1)]
  VkDeviceAddress counts = 0;     // ZopfliCounts, 16-byte aligned
};

// Caller-owned device memory of one parse (ZopfliParser::workspace_parts): views (Buffer::view
// or whole buffers) per part; one per independent stream, so several streams' DP / finish run in
// the same command buffer with no barrier between them. main / fin are dead after record_finish
// (callers may alias them with memory that is dead during the parse).
struct ZopfliWorkspace {
  uint32_t max_n = 0;
  uint32_t max_regions = 0;  // hist / costs capacity (regions of VBR_ZP_TAB_SIZE uint32)
  Buffer main, warm, join, fin, mark, litf, tokpos, hist, costs, scan_status;
};

class ZopfliParser {
 public:
  ZopfliParser(Context& ctx, uint32_t max_n);  // the Context must outlive the parser
  // Pipelines only (no workspace of its own): use the record_* overloads with a workspace.
  explicit ZopfliParser(Context& ctx);
  // Part sizes of a workspace for inputs of up to max_n bytes with up to max_regions cost
  // regions, in ZopfliWorkspace member order (main, warm, join, fin, mark, litf, tokpos, hist,
  // costs, scan_status).
  static std::vector<VkDeviceSize> workspace_parts(uint32_t max_n, uint32_t max_regions,
                                                  const ZopfliVariant& v = {});
  ~ZopfliParser();
  ZopfliParser(const ZopfliParser&) = delete;
  ZopfliParser& operator=(const ZopfliParser&) = delete;

  static uint32_t tiles(uint32_t n, uint32_t tile = VBR_ZP_TILE) { return (n + tile - 1) / tile; }
  static uint32_t regions(uint32_t n, uint32_t region_tiles, uint32_t tile = VBR_ZP_TILE) {
    return (tiles(n, tile) + region_tiles - 1) / region_tiles;
  }
  // copies (<= n / 2: short copies have 2 bytes) + split markers (<= n / 32768) + the marker
  // at n.
  static uint32_t token_cap(uint32_t n) { return n / 2 + n / VBR_ZP_SPLIT + 2; }
  // Domain of tile t: [first, second).
  static uint32_t domain_begin(uint32_t t, uint32_t tile = VBR_ZP_TILE, uint32_t warm = VBR_ZP_WARM) {
    return t * tile >= warm ? t * tile - warm : 0;
  }
  uint32_t max_n() const { return max_n_; }
  // zopfli_dp_tt scratch for a dispatch of `tiles` tiles of variant v (v.tt != 0).
  static VkDeviceSize tt_scratch_bytes(uint32_t tiles, const ZopfliVariant& v);
  // True if the DP uses the 64-bit shared-atomics shader (zopfli_dp_i64.comp).
  bool dp_int64() const { return dp_int64_; }
  // The device runs the subgroup fast variants (kZpFastSgProbe / kZpFastUni): subgroup sizes 8..128.
  bool fast_subgroup_ok() const;
  // The device runs zopfli_dp_tt with `lanes` lanes per tile: its subgroup of the 32-thread
  // workgroup (32 via requiredSubgroupSize where the device has a range, else the subgroup
  // size) holds whole tiles (lanes <= subgroup size <= 32).
  bool tt_subgroup_ok(uint32_t lanes) const;

  void record_dp(VkCommandBuffer cmd, const ZopfliDpArgs& a) const { record_dp(cmd, a, ws_); }
  void record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a) const {
    record_finish(cmd, a, ws_);
  }
  void record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles) const {
    record_costs(cmd, n, region_tiles, ws_);
  }
  // Region count for record_costs with a variant geometry: pass tile = variant.tile.
  void record_dp(VkCommandBuffer cmd, const ZopfliDpArgs& a, const ZopfliWorkspace& ws) const;
  void record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a, const ZopfliWorkspace& ws) const;
  void record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles,
                    const ZopfliWorkspace& ws, uint32_t tile = VBR_ZP_TILE) const;

  // Diagnostics: creates the variant's pipelines (no-op for the default / an existing one).
  // Must be called before recording with ZopfliDpArgs / ZopfliFinishArgs::variant = v.
  void prepare_variant(const ZopfliVariant& v);
  // "counters" variant: zeroes the counters (synchronous) / adds them to out[kZcNum] and zeroes.
  void reset_counters();
  void read_counters(uint64_t* out);
  // "prof" variant: per-phase clocks (realtime ticks) summed over the tiles, per subgroup s of
  // the workgroup and slot k (see zopfli_dp.glsl prof_write): out[0] = subgroup size,
  // out[1 + 16 * s + k] += ticks (s < kZpProfSubgroups); zeroes the device counters.
  static constexpr uint32_t kZpProfSubgroups = 64;
  static constexpr uint32_t kZpProfWords = 1 + 16 * kZpProfSubgroups;
  void reset_prof();
  void read_prof(uint64_t* out);

  // Non-zero if a scan of the last executed finish hit its look-back spin limit.
  uint32_t scan_error() { return scan_.last_error(); }

  // Intermediate device buffers (diagnostics / CPU comparison).
  const Buffer& main_buf() const { return main_; }  // uvec2[max_n]
  const Buffer& warm_buf() const { return warm_; }  // uvec2[tiles * W]
  const Buffer& join_buf() const { return join_; }  // uvec4[tiles]
  const Buffer& hist_buf() const { return hist_; }  // uint32[tiles * VBR_ZP_TAB_SIZE]
  const Buffer& cost_buf() const { return costs_; }

  // Diagnostics: (name, bytes) of every device buffer (sized by max_n).
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

 private:
  struct VariantPipes {
    ZopfliVariant v;
    Pipeline dp, seam, final, emit, litcopy;
    Pipeline dp_short;  // fast & kZpFastNoShort: the DP without that bit (short_mask != 0)
  };
  Context* ctx_;
  uint32_t max_n_;
  GpuScan scan_;
  Pipeline dp_, seam_, final_, tokpos_, emit_, litcopy_, costs_p_;
  std::vector<VariantPipes> variants_;
  Buffer counters_, prof_;
  Buffer tt_scratch_;  // own scratch for tt variants (parsers with max_n)
  const VariantPipes* find_variant(const ZopfliVariant& v) const;
  Buffer main_, warm_, join_, fin_, mark_, litf_, tokpos_b_, hist_, costs_;
  ZopfliWorkspace ws_;  // views of the own buffers (max_n_ == 0: none)
  bool dp_int64_ = false;
  void create_pipelines(Context& ctx);
};

}  // namespace vbr
