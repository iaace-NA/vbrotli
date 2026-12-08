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
  static std::vector<VkDeviceSize> workspace_parts(uint32_t max_n, uint32_t max_regions);
  ~ZopfliParser();
  ZopfliParser(const ZopfliParser&) = delete;
  ZopfliParser& operator=(const ZopfliParser&) = delete;

  static uint32_t tiles(uint32_t n) { return (n + VBR_ZP_TILE - 1) / VBR_ZP_TILE; }
  static uint32_t regions(uint32_t n, uint32_t region_tiles) {
    return (tiles(n) + region_tiles - 1) / region_tiles;
  }
  // copies (<= n / 2: short copies have 2 bytes) + split markers (<= n / 32768) + the marker
  // at n.
  static uint32_t token_cap(uint32_t n) { return n / 2 + n / VBR_ZP_SPLIT + 2; }
  // Domain of tile t: [first, second).
  static uint32_t domain_begin(uint32_t t) {
    return t * VBR_ZP_TILE >= VBR_ZP_WARM ? t * VBR_ZP_TILE - VBR_ZP_WARM : 0;
  }
  uint32_t max_n() const { return max_n_; }
  // True if the DP uses the 64-bit shared-atomics shader (zopfli_dp_i64.comp).
  bool dp_int64() const { return dp_int64_; }

  void record_dp(VkCommandBuffer cmd, const ZopfliDpArgs& a) const { record_dp(cmd, a, ws_); }
  void record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a) const {
    record_finish(cmd, a, ws_);
  }
  void record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles) const {
    record_costs(cmd, n, region_tiles, ws_);
  }
  void record_dp(VkCommandBuffer cmd, const ZopfliDpArgs& a, const ZopfliWorkspace& ws) const;
  void record_finish(VkCommandBuffer cmd, const ZopfliFinishArgs& a, const ZopfliWorkspace& ws) const;
  void record_costs(VkCommandBuffer cmd, uint32_t n, uint32_t region_tiles,
                    const ZopfliWorkspace& ws) const;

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
  Context* ctx_;
  uint32_t max_n_;
  GpuScan scan_;
  Pipeline dp_, seam_, final_, tokpos_, emit_, litcopy_, costs_p_;
  Buffer main_, warm_, join_, fin_, mark_, litf_, tokpos_b_, hist_, costs_;
  ZopfliWorkspace ws_;  // views of the own buffers (max_n_ == 0: none)
  bool dp_int64_ = false;
  void create_pipelines(Context& ctx);
};

}  // namespace vbr
