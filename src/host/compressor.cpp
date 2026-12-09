// vbr::Compressor — see compressor.h. Kernel contracts: src/shaders/compress/m3_*.comp and
// m5_*.comp (Milestone 5 entropy-coding layer, ABI + entry layout in src/common/vbr_m5_abi.h).
#include "compressor.h"

#include "block_splitter.h"
#include "cmd_encoder.h"
#include "dict_matcher.h"
#include "entropy_gpu.h"
#include "gpu_scan.h"
#include "match_finder.h"
#include "q9_parser.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "treeser_gpu.h"
#include "zopfli_parser.h"
#include "vbr_cmdenc_abi.h"
#include "vbr_entropy_abi.h"
#include "vbr_m5_abi.h"
#include "vbr_parse_abi.h"
#include "vbr_shared.h"
#include "vbr_treeser_abi.h"
#include "vbr_zopfli_abi.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <cstring>
#include <stdexcept>
#include <string>

namespace vbr {

namespace {

// --- push-constant mirrors of the m3_*.comp push blocks ---------------------------------------
struct M3ScorePush {
  uint64_t cands, counts, dcands, best_score, best_len, best_key;
  uint32_t n, K, back_base, abs_base, window, flags;
};
static_assert(sizeof(M3ScorePush) == 72);

struct M3TokFixPush {
  uint64_t tokens, qcounts;
  uint32_t cap, abs_base, len, pad;
};
static_assert(sizeof(M3TokFixPush) == 32);

struct M3BlockFinPush {
  uint64_t status, state, meta, info;
  uint32_t b, nblocks, flags, pad;
};
static_assert(sizeof(M3BlockFinPush) == 48);

struct M3LayoutPush {
  uint64_t info, status, runs, out_words, result, bits, input;
  uint32_t lgwin, flags, nblocks, pad;
};
static_assert(sizeof(M3LayoutPush) == 72);

// q10 / q11 long-match index (zp_lkeys.comp / zp_lmatch.comp).
struct ZpLKeysPush {
  uint64_t data, keys, vals;
  uint32_t base, m, n, pad;
};
static_assert(sizeof(ZpLKeysPush) == 40);
struct ZpLMatchPush {
  uint64_t data, keys, vals, cands;
  uint32_t m, n, begin, end, window, max_len, R, K;
  uint64_t cover;  // MatchFinder coverage distances of the block (dcands until the dictionary pass)
};
static_assert(sizeof(ZpLMatchPush) == 72);

struct ZpTokHistPush {  // zp_tokhist.comp
  uint64_t tokens, lits, counts, hist;
  uint32_t window, abs_base, region_tiles, pad;
};
static_assert(sizeof(ZpTokHistPush) == 48);

struct ZpCalCostsPush {  // zp_calcosts.comp
  uint64_t hist, costs;
  uint32_t regions;
  float mix;
};
static_assert(sizeof(ZpCalCostsPush) == 24);

struct ZpCtxLitPush {  // zp_ctxlit.comp (diagnostic literal-cost oracle)
  uint64_t tokens, lits, counts, data, lut, ch;
  uint32_t abs_base, region_tiles, mode, pad;
};
static_assert(sizeof(ZpCtxLitPush) == 64);

struct ZpCtxCostPush {  // zp_ctxcost.comp (diagnostic literal-cost oracle)
  uint64_t data, lut, ch, litc;
  uint32_t n, abs_base, region_tiles, mode;
  float alpha;
  uint32_t pad;
};
static_assert(sizeof(ZpCtxCostPush) == 56);
constexpr uint32_t kCtxHistStride = 16708;  // uint32 per region (zp_ctxlit.comp)

struct ZpMergePush {  // zp_merge.comp
  uint64_t tokens, counts;
};
static_assert(sizeof(ZpMergePush) == 16);

struct M3ConcatPush {
  uint64_t runs, out_words;
  uint32_t nblocks, pad;
};
static_assert(sizeof(M3ConcatPush) == 24);

// Match finder: K candidates per position from the R nearest same-key positions. Measured on
// Silesia (lgwin 22, 1 MiB blocks): K = 4 / R = 16 (the original q9 setting) 102.1 % of libbrotli
// q9, K = 8 / R = 512 97.0 %, K = 8 / R = 1024 96.6 % at ~15 % lower throughput.
// Meta-blocks above 4 MiB keep K = 4 (the candidate buffer is block * K * 8 bytes).
// q9 default since M7 Phase D (user-approved 2026-12-09): R = 128, K = 8 (RX 9060 XT: match-v5-new
// 56.4 -> 93.7 MB/s at 104.98 -> 109.54 % of libbrotli -9; Silesia 98.24 %, web 98.10 %).
constexpr uint32_t kR = 128;
constexpr uint32_t k_for(uint32_t blk) { return blk <= (4u << 20) ? 8u : 4u; }
// q10 / q11 (ZopfliParser): neighbours examined per position.
// Phase B defaults (json-batch / Silesia / web sweep, PLAN.md): q10 R 64, q11 R 512.
constexpr uint32_t kRQ10 = 64;
constexpr uint32_t kRQ11 = 512;
// q10 / q11 long-match index: same-12-byte-hash occurrences examined per position.
constexpr uint32_t kLongR = 1024;
constexpr uint32_t kLongRQ10 = 256;
// q10 / q11 DP: longest candidate length with one edge per length (Options::max_zopfli_len).
constexpr uint32_t kMaxZQ10 = 64;
constexpr uint32_t kMaxZQ11 = 150;
// Phase B per-quality defaults of the std::optional Options (unset = these).
uint32_t q_short_mask(const vbr::Compressor::Options& o) {
  return o.short_mask.value_or(o.quality >= 11 ? 0xFFFFFFFFu : 0u);
}
bool q_block_refine(const vbr::Compressor::Options& o) {
  return o.quality >= 10 && o.block_refine.value_or(1u) != 0;
}
// Effective window per stream (Milestone 7 Phase B): clamp(ceil_log2(n + 16), 10, opts.lgwin).
// The window (2^lgwin - 16) still covers the whole stream, so every match distance and every
// static-dictionary reference stays the same; only WBITS in the stream header gets smaller.
uint32_t effective_lgwin(uint32_t lgwin, uint64_t n) {
  uint32_t lg = 10;
  while (lg < lgwin && (uint64_t(1) << lg) < n + 16) ++lg;
  return lg;
}
// Options::long_matches gated by Options::long_match_min_bytes (per stream of n bytes).
bool long_matches_on(const vbr::Compressor::Options& o, uint64_t n) {
  return o.long_matches && n >= o.long_match_min_bytes.value_or(o.quality == 10 ? (2u << 20) : 0u);
}
// Zopfli DP tiles per submission (the DP runs at ~10-25 MB/s on the RX 9060 XT: 128 tiles =
// 256 KiB ~ 10-25 ms per submission).
constexpr uint32_t kDpTilesPerSubmit = 128;
// Token capacity of a meta-block of len bytes (q9 parser or ZopfliParser output + tokfix padding).
uint32_t token_cap(uint32_t len, bool zopfli) {
  return zopfli ? ZopfliParser::token_cap(len) : q9_token_cap(len);
}
// Match length cap. The match finder compares every position of a long repeat up to this many
// bytes (an all-zero input costs n * max_len byte compares), so it is capped well below 65535;
// longer repeats become several copy commands (a few bits each).
constexpr uint32_t kMaxMatchLen = 16384;
constexpr uint32_t kRingStart[4] = {4u, 11u, 15u, 16u};
// Self-contained blocks: ring values no distance can equal (and d + 3 - r never in [0, 7)), so
// the encoder only uses short codes for distances pushed inside the block.
constexpr uint32_t kRingNone[4] = {0x7FFFFF00u, 0x7FFFFF40u, 0x7FFFFF80u, 0x7FFFFFC0u};
constexpr uint32_t kMaxDistAlphabet = 16 + 120 + (48u << 3);  // 520
constexpr uint32_t kMaxJobs = 3 * 256 + 8;  // trees + block-split codes + context-map codes

uint32_t bit_words(uint32_t len) { return (len + 3u) / 4u + 64u; }

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// One block-split category on the host: blocks (start, length, type), types by first
// appearance starting at 0.
struct HostSplit {
  std::vector<uint32_t> start, len, type;
  uint32_t ntypes = 1;
  void single(uint32_t n) {
    start = {0};
    len = {n};
    type = {0};
    ntypes = 1;
  }
};

}  // namespace

// GPU timestamp profiler (Options::profile): stamp(cmd, stage) after each stage; the time since
// the previous stamp is charged to that stage.
class StageProfiler {
 public:
  // Every submission gets its own segment of kSeg queries (submissions are queued: several may
  // be in flight); collect() after the host waited for all of them. full(): no room for another
  // segment (the caller syncs and collects first).
  static constexpr uint32_t kSeg = 2048;
  StageProfiler(Context& ctx, uint32_t cap) : dev_(ctx.device()), cap_(cap) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
    period_ns_ = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = cap;
    if (vkCreateQueryPool(dev_, &ci, nullptr, &pool_) != VK_SUCCESS) {
      throw VulkanError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateQueryPool");
    }
  }
  ~StageProfiler() { vkDestroyQueryPool(dev_, pool_, nullptr); }
  bool full() const { return next_ + kSeg > cap_; }
  void begin(VkCommandBuffer cmd) {
    if (full()) throw std::logic_error("StageProfiler: no free segment");
    segs_.push_back(Seg{next_, {}});
    next_ += kSeg;
    vkCmdResetQueryPool(cmd, pool_, segs_.back().base, kSeg);
    stamp(cmd, ~0u);
  }
  void stamp(VkCommandBuffer cmd, uint32_t stage) {
    if (segs_.empty()) return;
    Seg& g = segs_.back();
    if (g.stages.size() >= kSeg) return;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, g.base + uint32_t(g.stages.size()));
    g.stages.push_back(stage);
  }
  void collect(double* stage_ms) {
    for (const Seg& g : segs_) {
      if (g.stages.empty()) continue;
      std::vector<uint64_t> t(g.stages.size());
      vkGetQueryPoolResults(dev_, pool_, g.base, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                            VK_QUERY_RESULT_64_BIT);  // submissions already waited for
      for (size_t i = 1; i < t.size(); ++i) {
        if (g.stages[i] < Compressor::kNumStages) {
          stage_ms[g.stages[i]] += double(t[i] - t[i - 1]) * double(period_ns_) * 1e-6;
        }
      }
    }
    segs_.clear();
    next_ = 0;
  }

 private:
  struct Seg {
    uint32_t base;
    std::vector<uint32_t> stages;
  };
  VkDevice dev_;
  uint32_t cap_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  float period_ns_ = 1.0f;
  uint32_t next_ = 0;
  std::vector<Seg> segs_;
};

const char* Compressor::stage_name(uint32_t s) {
  static const char* names[kNumStages] = {
      "index",      "candidates", "dictionary", "score",        "q9 parse",   "tokfix",
      "cmd encode", "analysis",   "ctx hist",   "histograms",   "huffman",    "header+trees",
      "emit cmds",  "emit lits",  "bitpack",    "blockfin",     "layout",     "concat",
      "zopfli dp",  "zopfli finish", "zopfli costs", "long matches", "block split", "cluster"};
  return s < kNumStages ? names[s] : "?";
}
namespace {

// Host-side plan of one meta-block's entropy coding (everything the m5 phase-C kernels need
// that depends on the block-split / clustering results).
struct BlockPlan {
  M5Desc d{};
  std::vector<uint32_t> area;
  std::vector<HuffmanJob> hj;
  std::vector<TreeSerJob> tj;
  uint32_t num_entries = 0;
};

uint32_t put_area(std::vector<uint32_t>& area, const std::vector<uint32_t>& v) {
  const uint32_t off = uint32_t(area.size());
  area.insert(area.end(), v.begin(), v.end());
  return off;
}

// Lays out the header, the prefix-code jobs and the uint32 area (vbr_m5_abi.h).
void plan_block(BlockPlan& p, const M5AInfo& a, uint32_t len, const HostSplit (&sp)[3],
                const std::vector<uint32_t>& lit_map, uint32_t lit_trees,
                const std::vector<uint32_t>& dist_map, uint32_t dist_trees) {
  M5Desc& d = p.d;
  d = M5Desc{};
  p.area.clear();
  p.hj.clear();
  p.tj.clear();
  d.len = len;
  d.num_cmds = a.num_cmds;
  d.num_lits = a.num_lits;
  d.num_dists = a.num_dists;
  d.dist_alphabet = a.dist_alphabet;
  d.npostfix = a.npostfix;
  d.ndirect = a.ndirect;
  d.ctx_mode = a.ctx_mode;

  uint32_t h = 0;  // histogram / depth / code offset
  auto add_job = [&](uint32_t alpha, uint32_t alpha_reserve, uint32_t bits, uint32_t e_off) {
    HuffmanJob j{h, alpha, 15, h};
    TreeSerJob t{h, alpha, bits, 0, e_off, VBR_TREESER_MAX_ENTRIES(alpha_reserve)};
    p.hj.push_back(j);
    p.tj.push_back(t);
    h += alpha_reserve;
    return uint32_t(p.hj.size() - 1);
  };

  uint32_t e = 3;
  // Category codes (jobs for their codes come after the trees in the job list, but their
  // entry ranges sit here in the header).
  uint32_t type_e[3] = {}, len_e[3] = {};
  for (int k = 0; k < 3; ++k) {
    M5Cat& c = d.cat[k];
    c.nblocks = uint32_t(sp[k].start.size());
    c.ntypes = sp[k].ntypes;
    c.starts = put_area(p.area, sp[k].start);
    c.types = put_area(p.area, sp[k].type);
    c.lens = put_area(p.area, sp[k].len);
    c.e_nbl = e++;
    if (c.ntypes >= 2) {
      type_e[k] = e;
      e += VBR_TREESER_MAX_ENTRIES(c.ntypes + 2);
      len_e[k] = e;
      e += VBR_TREESER_MAX_ENTRIES(26);
      c.e_first = e;
      e += 2;
    }
  }
  d.e_dparams = e++;
  d.e_cmode = e;
  e += d.cat[0].ntypes;
  uint32_t map_e[2] = {};
  const std::vector<uint32_t>* maps[2] = {&lit_map, &dist_map};
  const uint32_t ntrees[2] = {lit_trees, dist_trees};
  for (int k = 0; k < 2; ++k) {
    M5Map& m = d.map[k];
    m.size = uint32_t(maps[k]->size());
    m.ntrees = ntrees[k];
    m.map = put_area(p.area, *maps[k]);
    m.rle = uint32_t(p.area.size());
    p.area.resize(p.area.size() + m.size, 0);
    m.e_ntrees = e++;
    if (m.ntrees >= 2) {
      m.e_rlemax = e++;
      map_e[k] = e;
      e += VBR_TREESER_MAX_ENTRIES(m.ntrees + VBR_M5_MAP_ALPHA_EXTRA);
      m.e_syms = e;
      e += 2 * m.size;
      m.e_imtf = e++;
    }
  }
  // Trees: literal, command, distance.
  d.h_lit = h;
  for (uint32_t t = 0; t < lit_trees; ++t) {
    add_job(256, 256, 8, e);
    e += VBR_TREESER_MAX_ENTRIES(256);
  }
  d.h_cmd = h;
  for (uint32_t t = 0; t < d.cat[1].ntypes; ++t) {
    add_job(704, 704, 10, e);
    e += VBR_TREESER_MAX_ENTRIES(704);
  }
  d.h_dist = h;
  const uint32_t da = a.dist_alphabet;
  for (uint32_t t = 0; t < dist_trees; ++t) {
    add_job(da, da, treeser_alphabet_bits(da), e);
    e += VBR_TREESER_MAX_ENTRIES(da);
  }
  d.hdr = e;
  for (int k = 0; k < 3; ++k) {
    M5Cat& c = d.cat[k];
    if (c.ntypes < 2) continue;
    c.h_type = h;
    add_job(c.ntypes + 2, c.ntypes + 2, treeser_alphabet_bits(c.ntypes + 2), type_e[k]);
    c.h_len = h;
    add_job(26, 26, treeser_alphabet_bits(26), len_e[k]);
  }
  for (int k = 0; k < 2; ++k) {
    M5Map& m = d.map[k];
    if (m.ntrees < 2) continue;
    m.h_map = h;
    // Alphabet NTREES + RLEMAX is set by m5_cmap; reserve the maximum.
    m.job = add_job(m.ntrees + VBR_M5_MAP_ALPHA_EXTRA, m.ntrees + VBR_M5_MAP_ALPHA_EXTRA, 0, map_e[k]);
  }
  d.num_jobs = uint32_t(p.hj.size());
  if (h > VBR_M5_MAX_SYMS || d.num_jobs > kMaxJobs) {
    throw std::logic_error("Compressor: prefix-code plan exceeds its buffers");
  }
  const uint32_t switches = (d.cat[0].nblocks - 1) + (d.cat[1].nblocks - 1) + (d.cat[2].nblocks - 1);
  p.num_entries = d.hdr + 5 * a.num_cmds + a.num_lits + 3 * switches;
  d.num_entries = p.num_entries;
}

// Appends a BlockSplitter result (blocks shifted by shift_start symbols, types by shift_type).
void to_host_split(HostSplit& s, const BlockSplitResult& r, uint32_t shift_start,
                   uint32_t shift_type) {
  if (r.block_start.empty()) return;
  for (size_t i = 0; i < r.block_start.size(); ++i) {
    s.start.push_back(r.block_start[i] + shift_start);
    s.len.push_back(r.block_len[i]);
    s.type.push_back(r.block_type[i] + shift_type);
  }
  s.ntypes = r.num_types + shift_type;
}

}  // namespace

// =============================================================================================
// Multi-stream waves (Milestone 7 Phase A-lite).
//
// A wave = W streams in W slots. Each slot owns the per-stream working set (sized for the largest
// stream it has seen, grow-only) with lifetime-based aliasing:
//   mf arena   MatchFinder index (4 x 4 B/byte + sort scratch); after the candidates (dead) it
//              hosts the long-match 12-byte-hash index and the ZopfliParser main / fin arrays
//              (single-meta-block or self-contained streams; a multi-block stream keeps its
//              whole-input index alive, so those get their own buffers: SlotSize::sep)
//   c arena    MatchCandidate[blk * K] (dead after the DP / q9 score), then the command-encoder
//              output + scratch, the M5 per-command / per-literal arrays and (if they fit) the
//              bit-packer entries + scratch
//   own        everything else (dictionary candidates, tokens, literals, zopfli warm / mark /
//              litf / tokpos / region histograms, M5 phase-C tables, per-block slots, bits)
// Shared by all slots: pipelines, the static dictionary tables, ONE Q9Parser (q9 parse and the
// q10 / q11 cost calibration; its score + parse run stream after stream with barriers), the wave
// input buffer (inputs packed, one upload) and the wave output buffer (one download).
// Stages are recorded stage-major (CmdTape capture + Context::replay): stage s of every stream of
// the wave back to back, one barrier, stage s + 1. Long stages are split into several
// submissions (stream groups of <= kGroupBytes; DP tile chunks of <= kDpTilesPerWave tiles).
// =============================================================================================

namespace {

constexpr VkDeviceSize kAlign = 256;
VkDeviceSize al(VkDeviceSize x) { return (x + kAlign - 1) & ~(kAlign - 1); }
// Non-DP heavy stages: one submission per group of streams with <= this many block bytes (at
// least one stream). Candidates run at ~12 (q10) / ~22 (q11) ms/MB on the RX 9060 XT.
constexpr uint64_t kGroupBytes = 2u << 20;
constexpr uint64_t kIndexGroupBytes = 16u << 20;  // match index (~0.4 ms/MB)
// Candidates: the index entries (or, for multi-block streams, the positions) are split into
// ranges (each position's candidates depend only on the index and the data, so any split is
// exact) and packed into submissions. Sorted-index ranges (single-block / self-contained
// streams) are sized by ESTIMATED GPU time from the index's work density (MatchFinder heavy
// counts per 256 sorted entries): ~(4 + R / 64) ns per ordinary entry (RX 9060 XT json-batch:
// ~10 ns at R = 512, ~18 ns at R = 2048) and kCandHeavyNs per entry that repeats >= 256 bytes of
// its nearest occurrence (zeros / short periods measured ~30-45 ns), <= kCandSubmitMs per
// submission, and never more than kCandMaxEntries entries: work the density probe cannot see
// (long matches behind short nearest ones; Phase A-lite saw up to ~210 ms per MiB on
// repetitive web data) then still stays near 100 ms. Whole-input-index position ranges
// (multi-block streams): <= kCandSubmitBytes positions per submission.
constexpr double kCandSubmitMs = 25.0;
constexpr double kCandHeavyNs = 100.0;
constexpr uint32_t kCandMaxEntries = 512u << 10;
double cand_entry_ns(uint32_t R) { return 4.0 + double(R) / 64.0; }
constexpr uint64_t kCandSubmitBytes = 256u << 10;
constexpr uint32_t kCandChunkMulti = 512u << 10;
// DP: <= this many tiles per submission over all streams of the wave (~1 MiB of DP at q11 is
// ~40-50 ms), and <= kDpTilesPerSubmit per stream.
constexpr uint32_t kDpTilesPerWave = 512;

// Slot readback (host buffer) layout.
constexpr VkDeviceSize kRbAInfo = 0;   // M5AInfo (64 bytes)
constexpr VkDeviceSize kRbErr = 64;    // uint32[4]: q9 parser, zopfli, cmd encoder, m5 scan errors
constexpr VkDeviceSize kRbResult = 80; // uint32[4] (m3_layout result)
constexpr VkDeviceSize kRbCtot = 128;  // uint32[256 * 64]
constexpr VkDeviceSize kRbTsres = kRbCtot + 256 * 64 * 4;
constexpr VkDeviceSize kRbBlocks = kRbTsres + VkDeviceSize(kMaxJobs) * sizeof(TreeSerResult);
constexpr VkDeviceSize kRbPerBlock = sizeof(CmdEncState) + 16 + sizeof(Q9Counts);
static_assert(sizeof(M5AInfo) <= 64);
// MatchFinder heavy counts of the slot's index (uint32 per 256 sorted entries) behind the blocks.
VkDeviceSize rb_heavy_off(uint32_t nb1) { return (kRbBlocks + VkDeviceSize(nb1) * kRbPerBlock + 15) & ~VkDeviceSize(15); }

// Upper bound of the compressed stream (m3_layout output) of n bytes in nb meta-blocks
// (+ the self-contained index terms, always reserved).
VkDeviceSize out_bound(uint32_t n, uint32_t nb) {
  return VkDeviceSize(n) + VkDeviceSize(nb) * 32 + 16 + 20 * VkDeviceSize(nb) + 64;
}

// Working-set dimensions of one slot (component-wise max = grow-only sizing).
struct SlotSize {
  uint32_t n = 0;        // input bytes
  uint32_t blk = 0;      // largest meta-block (>= 4096)
  uint32_t nb = 0;       // meta-blocks
  uint32_t n_mf = 0;     // match-finder index length (whole input, or a block if self-contained)
  uint32_t lm = 0;       // long-match index length when it has its own buffer (sep)
  uint32_t regions = 0;  // zopfli cost regions (0 = no zopfli workspace)
  uint32_t zp_tiles = 0;  // zopfli DP tiles of a block (Options::zopfli_tile geometry)
  uint32_t zp_warm = 0;   // ... warm-up entries (tiles x warm)
  bool litctx = false;   // Options::zopfli_litctx oracle buffers
  bool sep = false;      // index must survive across blocks: no mf-arena aliasing
  bool two_pass = false; // q11: the candidates live until the second DP pass
  bool covers(const SlotSize& o) const {
    return n >= o.n && blk >= o.blk && nb >= o.nb && n_mf >= o.n_mf && lm >= o.lm &&
           regions >= o.regions && zp_tiles >= o.zp_tiles && zp_warm >= o.zp_warm &&
           (litctx || !o.litctx) &&
           (sep || !o.sep) && (two_pass || !o.two_pass);
  }
  void merge(const SlotSize& o) {
    n = std::max(n, o.n);
    blk = std::max(blk, o.blk);
    nb = std::max(nb, o.nb);
    n_mf = std::max(n_mf, o.n_mf);
    lm = std::max(lm, o.lm);
    regions = std::max(regions, o.regions);
    zp_tiles = std::max(zp_tiles, o.zp_tiles);
    zp_warm = std::max(zp_warm, o.zp_warm);
    litctx = litctx || o.litctx;
    sep = sep || o.sep;
    two_pass = two_pass || o.two_pass;
  }
};

uint32_t blocks_of(uint32_t n, const Compressor::Options& o) {
  return (n + o.block_size - 1) / o.block_size;
}

// Ablation knobs (Options, 0 = quality default). fast_ok = the device runs the subgroup fast
// kernels (ZopfliParser::fast_subgroup_ok); without it the auto DP kernel is the Phase B one.
// Geometry-only callers may leave it false: the fast mask never changes tile / warm.
constexpr uint32_t kZpFastDefault = kZpFastNoShort | kZpFastUni;  // M7 Phase D Track 1 (f9)
ZopfliVariant zp_variant(const Compressor::Options& o, bool fast_ok = false) {
  ZopfliVariant v;
  if (o.zopfli_tile != 0) v.tile = o.zopfli_tile;
  if (o.zopfli_warm != 0) v.warm = o.zopfli_warm;
  v.ncache = o.zopfli_ncache;
  v.counters = o.zopfli_counters;
  // a forced zopfli_dp_tt (the automatic one is chosen per DP round: Impl::dp_plan)
  v.tt = o.zopfli_tt != Compressor::Options::kZopfliTtAuto ? o.zopfli_tt : 0;
  if (v.tt == 8) {
    v.skip = o.zopfli_tt_skip;
    v.skip_mode = o.zopfli_tt_skip_mode;
    v.nokey = o.zopfli_tt_nokey;
  }
  if (o.zopfli_dp_fast == Compressor::Options::kZopfliDpFastAuto) {
    const bool eligible = fast_ok && v.same_geometry_as_default() && v.ncache == 0 && !v.counters &&
                          o.zopfli_litctx == 0 && v.tt == 0;
    v.fast = eligible ? kZpFastDefault : 0;
  } else {
    v.fast = o.zopfli_dp_fast;
  }
  v.prof = o.zopfli_prof;
  return v;
}
// Cost-region size in DP tiles of the variant geometry.
uint32_t region_tiles_of(const Compressor::Options& o) {
  if (o.zopfli_region_tiles != 0) return o.zopfli_region_tiles;
  return zp_variant(o).region_tiles(VBR_ZP_DEFAULT_REGION_TILES);
}
uint32_t dp_passes(const Compressor::Options& o) {
  if (o.zopfli_passes != 0) return o.zopfli_passes;
  return o.quality >= 11 ? 2u : 1u;
}

SlotSize size_for(uint32_t n, const Compressor::Options& o) {
  SlotSize z;
  const bool zq = o.quality >= 10;
  const bool sc = o.self_contained;
  z.n = n;
  z.blk = std::min(o.block_size, std::max(n, 4096u));
  z.nb = blocks_of(n, o);
  z.n_mf = sc ? std::min(z.blk, n) : n;
  z.sep = !sc && z.nb > 1;
  z.two_pass = zq && dp_passes(o) >= 2;
  const uint32_t window = (1u << effective_lgwin(o.lgwin, n)) - 16u;
  if (zq && long_matches_on(o, n) && z.sep) {
    z.lm = uint32_t(std::min<uint64_t>(n, uint64_t(window) + z.blk));
  }
  if (zq) {
    const ZopfliVariant v = zp_variant(o);
    z.regions = ZopfliParser::regions(z.blk, region_tiles_of(o), v.tile);
    z.zp_tiles = ZopfliParser::tiles(z.blk, v.tile);
    z.zp_warm = z.zp_tiles * v.warm;
    z.litctx = o.zopfli_litctx != 0;
  }
  return z;
}

uint32_t token_cap_any(uint32_t blk) { return std::max(q9_token_cap(blk), ZopfliParser::token_cap(blk)); }

// Part sizes of the c-arena reuse after the parse (order: ce_out, ce_scratch, csym, ctok, dscan,
// dsym, dctx, lsym, lpp).
std::array<VkDeviceSize, 9> ce_parts(uint32_t blk) {
  const VkDeviceSize cap = token_cap_any(blk);
  return {cap * sizeof(CmdEncResult), CmdEncoder::scratch_bytes(uint32_t(cap)), cap * 2 + 16,
          cap * 4 + 16, (cap + 1) * 4 + 16, cap * 2 + 16, cap + 16, VkDeviceSize(blk) * 2 + 16,
          VkDeviceSize(blk) * 2 + 16};
}
VkDeviceSize ce_total(uint32_t blk) {
  VkDeviceSize t = 0;
  for (VkDeviceSize p : ce_parts(blk)) t += al(p);
  return t;
}
VkDeviceSize bits_bytes(uint32_t n, uint32_t nb) {
  return (VkDeviceSize(n) / 4 + 65 * VkDeviceSize(std::max(nb, 1u)) + 1) * 4;
}

// RAII guard for Context::begin_capture.
struct CaptureGuard {
  explicit CaptureGuard(CmdTape* t) { Context::begin_capture(t); }
  ~CaptureGuard() { Context::begin_capture(nullptr); }
};

}  // namespace

struct Compressor::Impl {
  // One wave slot: a stream's working set + its per-wave run state.
  struct Slot {
    SlotSize sz;  // what the buffers are sized for
    std::vector<std::pair<std::string, Buffer*>> owned;
    std::vector<std::pair<std::string, Buffer*>> views;
    Buffer mf_arena, c_arena, lk_arena, zp_mf;
    Buffer ccounts, dcands, tokens, lits;
    Buffer zp_warm, zp_join, zp_mark, zp_litf, zp_tokpos, zp_hist, zp_costs, zp_status;
    Buffer zp_ctxh, zp_litc;  // Options::zopfli_litctx oracle only
    Buffer enc_status, m5_status;
    Buffer mode_hist, dcost, ainfo, ctot, counts, depths, codes, hres, hjobs, tsjobs, tsres, bufs;
    Buffer qcounts, metas, states, status, info, runs, result, bits;
    Buffer chist, desc, entries_own, bp_own;  // grow-only, data dependent
    Buffer rb;                                // host readback
    // Views.
    Buffer input, out;  // of the wave buffers
    Buffer cands, ce_out, ce_scratch, csym, ctok, dscan, dsym, dctx, lsym, lpp, entries, bp_scratch;
    MatchFinderWorkspace mfws, lkws;
    ZopfliWorkspace zws;
    std::unique_ptr<BlockSplitJob> jobs[3];
    M5Bufs bufs_h{};
    bool bufs_valid = false;

    // ---- run state (per wave / per block) ----
    uint32_t idx = 0, n = 0, nb = 0, blk = 0, lgwin = 22, window = 0;
    std::vector<uint32_t> info_h, word_off;
    Stats st;
    uint32_t b = 0, bs = 0, len = 0, cap = 0, ne = 0;
    M5AInfo a{};
    uint32_t k0 = 0;
    HostSplit sp[3];
    std::vector<uint32_t> lit_map, dist_map, ctot_h, cl_idx;
    uint32_t lit_trees = 1, ntl = 1;
    BlockPlan plan;
    bool lit_split = false, clustering = false;

    uint64_t bytes() const {
      uint64_t t = 0;
      for (const auto& [name, b] : owned) t += b->size;
      return t;
    }
    M5Push mpush() const { return M5Push{bufs.address, b, cap, len, 0, 0, 0}; }
    uint8_t* rbp(VkDeviceSize off) const { return static_cast<uint8_t*>(rb.mapped) + off; }
    template <class T>
    const T& rbv(VkDeviceSize off) const { return *reinterpret_cast<const T*>(rbp(off)); }
  };

  Context& ctx;
  StaticTables tables;
  PrefixCodeLUT lut;
  MatchFinder mf;
  DictMatcher dm;
  HuffmanBuilderGpu huff;
  TreeSerializerGpu treeser;
  BitPackerGpu bitpack;
  BlockSplitter splitter;
  ZopfliParser zp;  // pipelines only
  CmdEncoder enc;   // pipelines (+ an unused tiny status)
  GpuScan scan;     // pipeline (+ an unused tiny status)
  std::unique_ptr<Q9Parser> parser;  // shared by all slots
  uint32_t parser_n = 0;

  Pipeline p_score, p_tokfix, p_blockfin, p_layout, p_concat;
  Pipeline p_prep, p_lit, p_dparam, p_achoose, p_drewrite, p_ctxhist, p_hist, p_cmap, p_header,
      p_emit, p_emitlit, p_rleopt, p_lkeys, p_lmatch, p_zmerge, p_tokhist, p_calcosts;
  std::vector<std::pair<std::string, Pipeline>> p_tokhist_v;  // ZopfliVariant geometries
  Pipeline p_ctxlit, p_ctxcost;  // Options::zopfli_litctx oracle (created on first use)
  Buffer tt_scr;                 // Options::zopfli_tt DP scratch (grow-only, first use)
  Buffer ctx_lut, blen_tab;  // shared constant tables

  std::vector<std::unique_ptr<Slot>> slots;
  Buffer wave_in, wave_out;  // per slot: in_stride / out_stride bytes
  VkDeviceSize in_stride = 0, out_stride = 0;
  uint32_t wave_slots = 0;   // slots the wave buffers are laid out for
  Buffer up_h;               // host staging (inputs + small per-step uploads)
  VkDeviceSize up_used = 0;
  struct Pending {
    VkBuffer dst;
    VkDeviceSize src_off, dst_off, size;
  };
  std::vector<Pending> pending;
  Buffer dl_h;  // host: output download
  uint32_t last_slot = ~0u;  // slot of the last stream of the last wave (diagnostics)

  // Per-wave submission bookkeeping.
  struct WaveRun {
    std::unique_ptr<StageProfiler> prof;
    double stage_ms[kNumStages] = {};
    uint32_t submissions = 0;
    uint32_t queue_waits = 0;  // host waits for the queue depth (kQueueDepth)
    double gpu_ms = 0.0, max_submit_ms = 0.0;
    double abort_ms = 0.0;
    double abort_hit = 0.0;  // slowest submission above abort_ms (sync() throws)
    double log_ms = 0.0;  // VBR_LOG_SUBMIT_MS: report slower submissions on stderr
    uint32_t last_stage = ~0u;
    // DP kernel selection (BatchStats::dp_*, Wave::dp_tiles / dp_tt)
    uint32_t dp_submissions = 0, dp_tt_submissions = 0;
    uint64_t dp_tiles = 0, dp_tt_tiles = 0;
    uint32_t round_tiles = 0, round_tt = 0;
  } wr;
  std::vector<CmdTape> tapes;
  std::vector<Slot*> rb_slots;  // slots whose readback must be invalidated after a submission
  // Queued submissions: timeline value of the last one, of the last one the host synced with,
  // of the last one that read up_h; the last stage recorded by each one not yet retired.
  uint64_t last_q = 0, synced_q = 0, up_busy = 0;
  bool submit_sync_each = false;  // VBR_SUBMIT_SYNC
  // Queued submissions in flight at most (VBR_QUEUE_DEPTH). 2 = double buffering: the next
  // command buffer is always queued behind the running one, so the GPU never idles between
  // them, but the host blocks (without the GPU waiting) before queueing a third. Deeper queues
  // were slower on the Radeon 8060S iGPU (2026-12-09, match-v5-new q11: depth 2 17.2 MB/s,
  // 4 17.0, 16 16.2, unlimited 15.7, blocking 16.9; same clocks, lower GPU power).
  static constexpr uint32_t kQueueDepth = 2;
  uint32_t queue_depth = kQueueDepth;
  struct InFlight {
    uint64_t value;
    uint32_t stage;
  };
  std::deque<InFlight> q_inflight;

  explicit Impl(Context& c)
      : ctx(c),
        tables(build_static_tables()),
        lut(build_prefix_code_lut()),
        mf(c),
        dm(c, tables),
        huff(c),
        treeser(c),
        bitpack(c),
        splitter(c),
        zp(c),
        enc(c, 1),
        scan(c, 1) {
    auto mk = [&](const char* name, uint32_t bytes) {
      return ctx.create_compute_pipeline(shader_path(name), bytes);
    };
    p_score = mk("m3_score.spv", sizeof(M3ScorePush));
    p_tokfix = mk("m3_tokfix.spv", sizeof(M3TokFixPush));
    p_blockfin = mk("m3_blockfin.spv", sizeof(M3BlockFinPush));
    p_layout = mk("m3_layout.spv", sizeof(M3LayoutPush));
    p_concat = mk("m3_concat.spv", sizeof(M3ConcatPush));
    p_prep = mk("m5_prep.spv", sizeof(M5Push));
    p_lit = mk("m5_lit.spv", sizeof(M5Push));
    p_dparam = mk("m5_dparam.spv", sizeof(M5Push));
    p_achoose = mk("m5_achoose.spv", sizeof(M5Push));
    p_drewrite = mk("m5_drewrite.spv", sizeof(M5Push));
    p_ctxhist = mk("m5_ctxhist.spv", sizeof(M5Push));
    p_hist = mk("m5_hist.spv", sizeof(M5Push));
    p_cmap = mk("m5_cmap.spv", sizeof(M5Push));
    p_header = mk("m5_header.spv", sizeof(M5Push));
    p_emit = mk("m5_emit.spv", sizeof(M5Push));
    p_emitlit = mk("m5_emit_lit.spv", sizeof(M5Push));
    p_rleopt = mk("m5_rleopt.spv", sizeof(M5Push));
    p_lkeys = mk("zp_lkeys.spv", sizeof(ZpLKeysPush));
    p_lmatch = mk("zp_lmatch.spv", sizeof(ZpLMatchPush));
    p_zmerge = mk("zp_merge.spv", sizeof(ZpMergePush));
    p_tokhist = mk("zp_tokhist.spv", sizeof(ZpTokHistPush));
    p_calcosts = mk("zp_calcosts.spv", sizeof(ZpCalCostsPush));

    ctx_lut = ctx.create_device_buffer(VBR_CONTEXT_LUT_BYTES);
    ctx.upload(ctx_lut, lut.context_lut, VBR_CONTEXT_LUT_BYTES);
    uint32_t bt[52];
    for (int k = 0; k < 26; ++k) {
      bt[k] = lut.block_len_offset[k];
      bt[26 + k] = lut.block_len_nbits[k];
    }
    blen_tab = ctx.create_device_buffer(sizeof(bt));
    ctx.upload(blen_tab, bt, sizeof(bt));
    // Largest possible prefix-code set: 256 literal trees, 256 command trees, 256 distance trees,
    // 3 x (block type + block count) codes, 2 context-map codes.
    static_assert(VBR_M5_MAX_SYMS ==
                  256u * (256u + 704u + kMaxDistAlphabet) + 3u * (258u + 26u) + 2u * (256u + 16u));
    if (const char* e = std::getenv("VBR_ABORT_SUBMIT_MS")) wr.abort_ms = std::atof(e);
    if (const char* e = std::getenv("VBR_LOG_SUBMIT_MS")) wr.log_ms = std::atof(e);
    // VBR_SUBMIT_SYNC=1: the host waits after every submission (the behaviour before queued
    // submissions; diagnostics / A/B only, never changes the output).
    if (const char* e = std::getenv("VBR_SUBMIT_SYNC")) submit_sync_each = std::atoi(e) != 0;
    // VBR_QUEUE_DEPTH=N: at most N queued submissions in flight (0 = Context::kMaxQueued).
    if (const char* e = std::getenv("VBR_QUEUE_DEPTH")) queue_depth = uint32_t(std::atoi(e));
  }

  ~Impl() {
    try {
      drain();
    } catch (...) {  // device lost: the Context's teardown waits for the device anyway
    }
    for (auto& s : slots) free_slot(*s);
    for (Buffer* b : {&ctx_lut, &blen_tab, &wave_in, &wave_out, &up_h, &dl_h}) ctx.destroy_buffer(*b);
    for (Pipeline* p : {&p_score, &p_tokfix, &p_blockfin, &p_layout, &p_concat, &p_prep, &p_lit,
                        &p_dparam, &p_achoose, &p_drewrite, &p_ctxhist, &p_hist, &p_cmap,
                        &p_header, &p_emit, &p_emitlit, &p_rleopt, &p_lkeys, &p_lmatch, &p_zmerge,
                        &p_tokhist, &p_calcosts}) {
      ctx.destroy_pipeline(*p);
    }
    for (auto& [name, p] : p_tokhist_v) ctx.destroy_pipeline(p);
    ctx.destroy_pipeline(p_ctxlit);
    ctx.destroy_pipeline(p_ctxcost);
    ctx.destroy_buffer(tt_scr);
  }

  // Diagnostic ZopfliParser variant of the options: pipelines (zp + zp_tokhist geometry).
  void prepare_variant(const Options& o) {
    if (o.quality < 10) return;
    const ZopfliVariant v = zp_variant(o, zp.fast_subgroup_ok());
    zp.prepare_variant(v);
    if (o.zopfli_litctx != 0) {
      if (o.zopfli_litctx > 5 || !v.same_geometry_as_default() || v.counters) {
        throw std::invalid_argument("Compressor: zopfli_litctx needs 1..5, the default geometry, no counters");
      }
      ZopfliVariant vl = v;
      vl.litpos = true;
      zp.prepare_variant(vl);
      if (p_ctxlit.pipeline == VK_NULL_HANDLE) {
        p_ctxlit = ctx.create_compute_pipeline(shader_path("zp_ctxlit.spv"), sizeof(ZpCtxLitPush));
        p_ctxcost = ctx.create_compute_pipeline(shader_path("zp_ctxcost.spv"), sizeof(ZpCtxCostPush));
      }
    }
    const std::string g = v.geo_suffix();
    if (g.empty()) return;
    for (const auto& [name, p] : p_tokhist_v) {
      if (name == g) return;
    }
    p_tokhist_v.emplace_back(g, ctx.create_compute_pipeline(shader_path("zp_tokhist" + g + ".spv"),
                                                            sizeof(ZpTokHistPush)));
  }
  const Pipeline& tokhist_for(const Options& o) const {
    const std::string g = zp_variant(o).geo_suffix();
    for (const auto& [name, p] : p_tokhist_v) {
      if (name == g) return p;
    }
    return p_tokhist;
  }

  // ---- automatic DP kernel (zopfli_dp_tt) and wave size ----------------------------------------

  // Lanes of the automatic zopfli_dp_tt for o (0 = not selectable: zopfli_dp only).
  uint32_t tt_auto_lanes(const Options& o) const {
    if (o.quality < 10 || o.zopfli_tt != Options::kZopfliTtAuto) return 0;
    if (o.zopfli_dp_fast != Options::kZopfliDpFastAuto || o.zopfli_prof != 0 || o.zopfli_litctx != 0 ||
        o.zopfli_counters) {
      return 0;
    }
    const ZopfliVariant v = zp_variant(o);
    if (!v.same_geometry_as_default() || v.ncache != 0) return 0;
    return zp.tt_subgroup_ok(kTtAutoLanes) ? kTtAutoLanes : 0;
  }
  // zopfli_dp_tt lanes the DP of o may use (forced or automatic; 0 = none).
  uint32_t tt_lanes(const Options& o) const {
    if (o.quality < 10) return 0;
    const uint32_t f = zp_variant(o).tt;
    return f != 0 ? f : tt_auto_lanes(o);
  }
  static ZopfliVariant tt_variant(const Options& o, uint32_t lanes) {
    ZopfliVariant v = zp_variant(o);
    v.fast = 0;
    v.prof = 0;
    v.tt = lanes;
    v.skip = lanes == 8 ? o.zopfli_tt_skip : 0;
    v.skip_mode = v.skip != 0 ? o.zopfli_tt_skip_mode : 0;
    v.nokey = lanes == 8 && o.zopfli_tt_nokey;
    return v;
  }
  static uint32_t tt_min_tiles(const Options& o) {
    if (o.zopfli_tt_min_tiles != 0) return o.zopfli_tt_min_tiles;
    return o.quality >= 11 ? kTtMinTilesQ11 : kTtMinTilesQ10;
  }
  static uint32_t tt_wave_tiles(const Options& o) {
    return o.zopfli_tt_wave != 0 ? o.zopfli_tt_wave : kTtTilesPerSubmit;
  }
  // DP tiles of one meta-block round of a stream of n bytes (its largest meta-block).
  static uint32_t round_tiles_of(uint32_t n, const Options& o) {
    return ZopfliParser::tiles(std::min(n, o.block_size), zp_variant(o).tile);
  }
  // Auto wave size (Options::wave_size 0): with zopfli_dp_tt selectable, the streams per wave
  // that reach kTtTilesInFlight DP tiles per round (see compress_batch); else kDefaultWave.
  static uint32_t tt_inflight(const Options& o) {
    return o.zopfli_tt_inflight != 0 ? o.zopfli_tt_inflight : kTtTilesInFlight;
  }
  bool auto_wave(const Options& o) const { return o.wave_size == 0 && tt_lanes(o) != 0; }
  uint32_t auto_wave_for(uint32_t n, const Options& o) const {
    const uint32_t t = std::max(round_tiles_of(n, o), 1u);
    const uint32_t wmax =
        n > o.block_size ? std::max<uint32_t>(kDefaultWave, uint32_t(kMultiWaveBytes / n)) : kMaxAutoWave;
    return std::clamp<uint32_t>(tt_inflight(o) / t, 1, std::min(wmax, kMaxAutoWave));
  }
  // Grows the zopfli_dp_tt scratch to `bytes` if the device memory budget allows (forced: always
  // tries). False = it does not fit (the caller runs zopfli_dp).
  bool ensure_tt_scratch(VkDeviceSize bytes, bool forced) {
    if (tt_scr.size >= bytes) return true;
    if (!forced) {
      const uint64_t budget = budget_bytes();
      const uint64_t headroom = std::max<uint64_t>(64ull << 20, budget / 16);
      const uint64_t in_use = ctx.memory_in_use_bytes();
      const uint64_t after = (in_use > tt_scr.size ? in_use - tt_scr.size : 0) + bytes;
      if (after + headroom > budget) return false;
    }
    sync();
    ctx.destroy_buffer(tt_scr);
    tt_scr = ctx.create_device_buffer(bytes);
    return true;
  }
  // DP plan of one meta-block round over streams of tiles[i] DP tiles: zopfli_dp_tt lanes (0 =
  // zopfli_dp) and the per-stream tile chunk of each submission. zopfli_dp_tt: the largest chunk
  // whose submission holds <= tt_wave_tiles tiles over all streams, evened out over the
  // submissions it needs; used when the mean tiles per submission reach tt_min_tiles (forced:
  // always) and its scratch (per stream the groups of its chunk) fits the memory budget.
  struct DpPlan {
    uint32_t tt = 0;
    uint32_t chunk = 0;
  };
  DpPlan dp_plan(const std::vector<uint32_t>& tiles, const Options& o) {
    DpPlan p;
    uint32_t max_nt = 0;
    uint64_t total = 0;
    for (uint32_t t : tiles) {
      max_nt = std::max(max_nt, t);
      total += t;
    }
    const uint32_t A = std::max<uint32_t>(uint32_t(tiles.size()), 1);
    p.chunk = std::max<uint32_t>(1, std::min<uint32_t>(kDpTilesPerSubmit, kDpTilesPerWave / A));
    const uint32_t forced = zp_variant(o).tt;
    const uint32_t lanes = forced != 0 ? forced : tt_auto_lanes(o);
    if (lanes == 0 || max_nt == 0) return p;
    const uint64_t cap = tt_wave_tiles(o);
    auto fill = [&](uint32_t c) {
      uint64_t f = 0;
      for (uint32_t t : tiles) f += std::min(t, c);
      return f;
    };
    uint32_t lo = 1, hi = max_nt;  // the largest c with fill(c) <= cap (at least 1)
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo + 1) / 2;
      if (fill(mid) <= cap) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const uint32_t k = (max_nt + lo - 1) / lo;  // submissions per pass
    const uint32_t c = (max_nt + k - 1) / k;
    if (forced == 0 && total / k < tt_min_tiles(o)) return p;
    const ZopfliVariant v = tt_variant(o, lanes);
    VkDeviceSize scr = 0;
    for (uint32_t t : tiles) scr += ZopfliParser::tt_scratch_bytes(std::min(t, c), v);
    if (!ensure_tt_scratch(scr, forced != 0)) return p;
    zp.prepare_variant(v);
    p.tt = lanes;
    p.chunk = c;
    return p;
  }

  static void dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* pc, uint64_t items) {
    const uint64_t groups = (items + 255) / 256;
    Context::cmd_dispatch(cmd, p, pc, uint32_t(std::clamp<uint64_t>(groups, 1, 65535)));
  }

  // ---- slot memory -----------------------------------------------------------------------------

  void free_slot(Slot& s) {
    for (auto& [name, b] : s.owned) ctx.destroy_buffer(*b);
    s.owned.clear();
    s.views.clear();
    s.sz = SlotSize{};
    s.bufs_valid = false;
  }

  // Lays out (dry: only sums the bytes) a slot for z. Returns the bytes of the owned buffers.
  uint64_t layout(Slot* s, const SlotSize& z) {
    uint64_t total = 0;
    auto mk = [&](const char* name, Buffer& b, VkDeviceSize bytes) {
      bytes = std::max<VkDeviceSize>(al(bytes), kAlign);
      total += bytes;
      if (s != nullptr) {
        b = ctx.create_device_buffer(bytes);
        s->owned.emplace_back(name, &b);
      }
    };
    auto view = [&](const char* name, Buffer& v, const Buffer& parent, VkDeviceSize off, VkDeviceSize bytes) {
      if (s == nullptr) return;
      v = parent.view(off, al(bytes));
      s->views.emplace_back(name, &v);
    };
    const uint32_t blk = std::max(z.blk, 4096u);
    const uint32_t cap = token_cap_any(blk);
    const uint32_t K = k_for(blk);
    const uint32_t nb1 = std::max(z.nb, 1u);
    // mf arena (+ aliases).
    const VkDeviceSize zp_main = al(VkDeviceSize(blk) * 8), zp_fin = al((VkDeviceSize(blk) + 1) * 8);
    VkDeviceSize mf_bytes = MatchFinder::workspace_bytes(std::max(z.n_mf, 1u));
    if (!z.sep && z.regions > 0) mf_bytes = std::max(mf_bytes, zp_main + zp_fin);
    Buffer dummy;
    mk("mf_arena", s ? s->mf_arena : dummy, mf_bytes);
    if (z.sep && z.lm > 0) mk("lk_arena", s ? s->lk_arena : dummy, MatchFinder::workspace_bytes(z.lm));
    if (z.sep && z.regions > 0) mk("zp_main_fin", s ? s->zp_mf : dummy, zp_main + zp_fin);
    // c arena: candidates, then the post-parse arrays (+ room for typical bit-packer entries).
    // (A smaller block of a later stream may use K = 8 where this blk uses K = 4.)
    const VkDeviceSize cands_bytes =
        std::max(VkDeviceSize(blk) * K, VkDeviceSize(std::min(blk, 4u << 20)) * 8) * 8 + 16;
    const VkDeviceSize post = ce_total(blk) + al(VkDeviceSize(1) << 20) + al(BitPackerGpu::scratch_bytes(1u << 17));
    const VkDeviceSize c_bytes = std::max(al(cands_bytes), post);
    mk("c_arena", s ? s->c_arena : dummy, c_bytes);
    // q10 (one DP pass): the zopfli finish arrays mark / litf / tokpos live in the c arena behind
    // the post-parse arrays (the candidates are dead once the DP is done; the bit-packer entries
    // that later use that space come after the finish).
    std::vector<VkDeviceSize> zpp;
    if (z.regions > 0) {
      zpp = ZopfliParser::workspace_parts(blk, z.regions);
      zpp[1] = std::max<VkDeviceSize>(zpp[1], VkDeviceSize(z.zp_warm) * 8);  // variant geometry
      zpp[2] = std::max<VkDeviceSize>(zpp[2], VkDeviceSize(z.zp_tiles) * 16);
    }
    const bool zp_tail = z.regions > 0 && !z.two_pass &&
                         ce_total(blk) + al(zpp[4]) + al(zpp[5]) + al(zpp[6]) <= c_bytes;
    mk("ccounts", s ? s->ccounts : dummy, VkDeviceSize(blk) + 16);
    mk("dcands", s ? s->dcands : dummy, VkDeviceSize(blk) * 8 + 16);
    mk("tokens", s ? s->tokens : dummy, VkDeviceSize(cap) * sizeof(BrotliToken));
    mk("lits", s ? s->lits : dummy, VkDeviceSize(blk) + 16);
    if (z.regions > 0) {
      mk("zp_warm", s ? s->zp_warm : dummy, zpp[1]);
      mk("zp_join", s ? s->zp_join : dummy, zpp[2]);
      if (!zp_tail) {
        mk("zp_mark", s ? s->zp_mark : dummy, zpp[4]);
        mk("zp_litf", s ? s->zp_litf : dummy, zpp[5]);
        mk("zp_tokpos", s ? s->zp_tokpos : dummy, zpp[6]);
      }
      mk("zp_hist", s ? s->zp_hist : dummy, zpp[7]);
      mk("zp_costs", s ? s->zp_costs : dummy, zpp[8]);
      mk("zp_scan_status", s ? s->zp_status : dummy, zpp[9]);
      if (z.litctx) {
        mk("zp_ctxh", s ? s->zp_ctxh : dummy, VkDeviceSize(z.regions) * kCtxHistStride * 4);
        mk("zp_litc", s ? s->zp_litc : dummy, VkDeviceSize(blk) * 4 + 16);
      }
    }
    mk("enc_scan_status", s ? s->enc_status : dummy, GpuScan::status_bytes(uint64_t(cap) + 1));
    mk("m5_scan_status", s ? s->m5_status : dummy, GpuScan::status_bytes(uint64_t(cap) + 1));
    mk("mode_hist", s ? s->mode_hist : dummy, 4 * 64 * 256 * 4);
    mk("dcost", s ? s->dcost : dummy, VBR_M5_NUM_DPARAMS * 8);
    mk("ainfo", s ? s->ainfo : dummy, sizeof(M5AInfo));
    mk("ctot", s ? s->ctot : dummy, 256 * 64 * 4);
    mk("counts", s ? s->counts : dummy, VkDeviceSize(VBR_M5_MAX_SYMS) * 4);
    mk("depths", s ? s->depths : dummy, VBR_M5_MAX_SYMS);
    mk("codes", s ? s->codes : dummy, VkDeviceSize(VBR_M5_MAX_SYMS) * 2);
    mk("hres", s ? s->hres : dummy, kMaxJobs * sizeof(HuffmanResult));
    mk("hjobs", s ? s->hjobs : dummy, kMaxJobs * sizeof(HuffmanJob));
    mk("tsjobs", s ? s->tsjobs : dummy, kMaxJobs * sizeof(TreeSerJob));
    mk("tsres", s ? s->tsres : dummy, kMaxJobs * sizeof(TreeSerResult));
    mk("bufs", s ? s->bufs : dummy, sizeof(M5Bufs));
    mk("qcounts", s ? s->qcounts : dummy, nb1 * sizeof(Q9Counts));
    mk("metas", s ? s->metas : dummy, nb1 * sizeof(CmdEncMeta));
    mk("states", s ? s->states : dummy, nb1 * sizeof(CmdEncState));
    mk("status", s ? s->status : dummy, nb1 * sizeof(BitpackStatus));
    mk("info", s ? s->info : dummy, nb1 * 16);
    mk("runs", s ? s->runs : dummy, nb1 * 24);
    mk("result", s ? s->result : dummy, 16);
    mk("bits", s ? s->bits : dummy, bits_bytes(z.n, z.nb));
    mk("chist", s ? s->chist : dummy, 64 * 256 * 4);
    mk("desc", s ? s->desc : dummy, VBR_M5_DESC_BYTES + 4096);
    // Host readback.
    const VkDeviceSize rb_bytes =
        rb_heavy_off(nb1) + VkDeviceSize(MatchFinderWorkspace::heavy_tiles(std::max(z.n_mf, 1u))) * 4;
    total += al(rb_bytes);
    if (s != nullptr) {
      s->rb = ctx.create_host_buffer(al(rb_bytes), true);
      s->owned.emplace_back("host_readback", &s->rb);
    }
    if (s == nullptr) return total;

    // Views.
    s->mfws = MatchFinder::workspace_at(s->mf_arena.address, std::max(z.n_mf, 1u));
    view("cands", s->cands, s->c_arena, 0, cands_bytes);
    {
      const auto parts = ce_parts(blk);
      Buffer* v[9] = {&s->ce_out, &s->ce_scratch, &s->csym, &s->ctok, &s->dscan,
                      &s->dsym,   &s->dctx,       &s->lsym, &s->lpp};
      const char* names[9] = {"ce_out", "ce_scratch", "csym", "ctok", "dscan", "dsym", "dctx", "lsym", "lpp"};
      VkDeviceSize off = 0;
      for (int i = 0; i < 9; ++i) {
        view(names[i], *v[i], s->c_arena, off, parts[size_t(i)]);
        off += al(parts[size_t(i)]);
      }
    }
    if (z.regions > 0) {
      ZopfliWorkspace& w = s->zws;
      w.max_n = blk;
      w.max_regions = z.regions;
      const Buffer& mfb = z.sep ? s->zp_mf : s->mf_arena;
      view("zp_main", w.main, mfb, 0, VkDeviceSize(blk) * 8);
      view("zp_fin", w.fin, mfb, zp_main, (VkDeviceSize(blk) + 1) * 8);
      w.warm = s->zp_warm;
      w.join = s->zp_join;
      if (zp_tail) {
        const VkDeviceSize t0 = ce_total(blk);
        view("zp_mark", w.mark, s->c_arena, t0, zpp[4]);
        view("zp_litf", w.litf, s->c_arena, t0 + al(zpp[4]), zpp[5]);
        view("zp_tokpos", w.tokpos, s->c_arena, t0 + al(zpp[4]) + al(zpp[5]), zpp[6]);
      } else {
        w.mark = s->zp_mark;
        w.litf = s->zp_litf;
        w.tokpos = s->zp_tokpos;
      }
      w.hist = s->zp_hist;
      w.costs = s->zp_costs;
      w.scan_status = s->zp_status;
    }
    if (z.sep) {
      if (z.lm > 0) s->lkws = MatchFinder::workspace_at(s->lk_arena.address, z.lm);
    } else {
      s->lkws = s->mfws;  // alias: the index is dead once the candidates are collected
    }
    s->entries = Buffer{};
    s->bp_scratch = Buffer{};
    s->sz = z;
    s->bufs_valid = false;
    return total;
  }

  // Grows slot s to cover z (re-lays out every buffer of the slot when anything grows).
  void ensure_slot(Slot& s, const SlotSize& z) {
    if (!s.owned.empty() && s.sz.covers(z)) return;
    SlotSize nz = s.owned.empty() ? z : s.sz;
    nz.merge(z);
    free_slot(s);
    layout(&s, nz);
  }

  // Per-slot device + host bytes beyond layout(): block-split / cluster jobs (grow-only,
  // data dependent) and the wave buffer strides.
  // dp: Options::block_refine (DP splitter: labels + block list of up to one block per symbol,
  // 13 B per literal / command / distance symbol).
  static uint64_t extra_bytes(const SlotSize& z, bool dp) {
    return (4u << 20) + 3 * uint64_t(std::max(z.blk, 4096u)) + al(VkDeviceSize(z.n) + 64) +
           al(out_bound(z.n, z.nb) + 16) + (dp ? 26 * uint64_t(std::max(z.blk, 4096u)) : 0);
  }
  uint64_t slot_footprint(const SlotSize& z, bool dp) { return layout(nullptr, z) + extra_bytes(z, dp); }

  uint64_t held_bytes(size_t from) const {
    uint64_t t = 0;
    for (size_t i = from; i < slots.size(); ++i) {
      t += slots[i]->bytes();
      std::vector<std::pair<std::string, uint64_t>> r;
      for (const auto& j : slots[i]->jobs) {
        if (j) j->memory_report(r, "");
      }
      for (const auto& [name, bytes] : r) t += bytes;
    }
    return t;
  }

  // W for a wave whose largest stream needs z: limited by want and by the device memory budget.
  uint32_t pick_wave(const SlotSize& z, uint32_t want, const Options& o) {
    const uint64_t budget = budget_bytes();
    const uint64_t in_use = ctx.memory_in_use_bytes();
    // zopfli_dp_tt scratch (when the DP may select it): its share of one stream's round tiles
    // counts per slot like the slot buffers (kTtTilesInFlight tiles: ~70 KiB per tile)
    const uint32_t ttl = tt_lanes(o);
    const uint64_t tt_fp =
        ttl != 0 ? ZopfliParser::tt_scratch_bytes(round_tiles_of(z.blk, o), tt_variant(o, ttl)) : 0;
    const uint64_t held = held_bytes(0) + wave_in.size + wave_out.size + up_h.size + dl_h.size +
                          (ttl != 0 ? tt_scr.size : 0);
    const uint64_t fixed = in_use > held ? in_use - held : 0;
    uint64_t parser_extra = 0;
    if ((o.quality < 10 || o.calibrate_costs) && z.blk > parser_n) {
      parser_extra = uint64_t(z.blk) * 36 + (1u << 20);  // Q9Parser: ~31 B/byte + scan status
      if (parser) parser_extra = parser_extra > uint64_t(parser_n) * 36 ? parser_extra - uint64_t(parser_n) * 36 : 0;
    }
    const uint64_t headroom = std::max<uint64_t>(64ull << 20, budget / 16);
    const uint64_t fp = slot_footprint(z, q_block_refine(o)) + al(VkDeviceSize(z.n) + 64) +  // + staging of its input
                        tt_fp;
    const uint64_t used = fixed + parser_extra + headroom;
    const uint64_t avail = budget > used ? budget - used : 0;
    const uint64_t w = fp != 0 ? avail / fp : want;
    return uint32_t(std::clamp<uint64_t>(w, 1, std::max(want, 1u)));
  }

  // Makes slots [0, W) cover z, the wave buffers big enough, and the shared parser.
  uint64_t budget_bytes() const {
    // min(VBR_MAX_VRAM_MB / heap size, in use + what VK_EXT_memory_budget reports free now)
    return ctx.memory_available_bytes();
  }

  // Makes slots [0, W) cover z, the wave buffers big enough, and the shared parser. Buffers are
  // grow-only while everything fits the device memory budget; when keeping them would not fit
  // (e.g. slots sized for a 50 MB multi-block stream before a wave of smaller ones), the slots
  // beyond W are released and oversized slots / wave buffers are re-laid out for exactly z.
  void prepare(uint32_t W, const SlotSize& z, const Options& o) {
    drain();  // (a wave that threw may have left queued work)
    const uint64_t budget = budget_bytes();
    const uint64_t headroom = std::max<uint64_t>(64ull << 20, budget / 16);
    const uint64_t lz = layout(nullptr, z);
    auto growth = [&]() {
      uint64_t g = 0;
      for (uint32_t i = 0; i < W; ++i) {
        if (i >= slots.size() || slots[i]->owned.empty()) {
          g += lz;
        } else if (!slots[i]->sz.covers(z)) {
          SlotSize m = slots[i]->sz;
          m.merge(z);
          const uint64_t lm = layout(nullptr, m), h = slots[i]->bytes();
          g += lm > h ? lm - h : 0;
        }
      }
      // Wave buffers + staging for W streams of up to z.n bytes.
      return g + uint64_t(W) * (al(VkDeviceSize(z.n) + 64) * 2 + al(out_bound(z.n, z.nb) + 16) * 2);
    };
    bool fits = ctx.memory_in_use_bytes() + growth() + headroom <= budget;
    if (!fits && slots.size() > W) {
      for (size_t i = W; i < slots.size(); ++i) free_slot(*slots[i]);
      slots.resize(W);
      fits = ctx.memory_in_use_bytes() + growth() + headroom <= budget;
    }
    const bool exact = !fits;
    if (exact) {
      for (size_t i = 0; i < std::min<size_t>(W, slots.size()); ++i) {
        Slot& s = *slots[i];
        if (!s.sz.covers(z) || s.bytes() > lz + lz / 4 + (16u << 20)) free_slot(s);
      }
      for (Buffer* b : {&wave_in, &wave_out, &up_h, &dl_h}) ctx.destroy_buffer(*b);
      in_stride = out_stride = 0;
      wave_slots = 0;
    }
    while (slots.size() < W) {
      slots.push_back(std::make_unique<Slot>());
      Slot& s = *slots.back();
      for (auto& j : s.jobs) j = std::make_unique<BlockSplitJob>(splitter);
    }
    for (uint32_t i = 0; i < W; ++i) ensure_slot(*slots[i], z);
    // Wave buffers: in / out strides for the largest slot of the wave.
    VkDeviceSize is = 0, os = 0;
    for (uint32_t i = 0; i < W; ++i) {
      is = std::max(is, al(VkDeviceSize(slots[i]->sz.n) + 64));
      os = std::max(os, al(out_bound(slots[i]->sz.n, slots[i]->sz.nb) + 16));
    }
    if (is > in_stride || os > out_stride || W > wave_slots) {
      in_stride = std::max(in_stride, is);
      out_stride = std::max(out_stride, os);
      wave_slots = std::max(wave_slots, W);
      ctx.destroy_buffer(wave_in);
      ctx.destroy_buffer(wave_out);
      wave_in = ctx.create_device_buffer(in_stride * wave_slots);
      wave_out = ctx.create_device_buffer(out_stride * wave_slots);
    }
    for (uint32_t i = 0; i < W; ++i) {
      slots[i]->input = wave_in.view(in_stride * i, in_stride);
      slots[i]->out = wave_out.view(out_stride * i, out_stride);
      slots[i]->bufs_valid = false;
    }
    if ((o.quality < 10 || o.calibrate_costs) && parser_n < z.blk) {
      parser.reset();
      parser = std::make_unique<Q9Parser>(ctx, z.blk);
      parser_n = z.blk;
    }
    // Staging: every input of the wave + small per-step uploads.
    ensure_host(up_h, in_stride * W + (1u << 20), false);
  }

  void ensure_host(Buffer& b, VkDeviceSize bytes, bool readback) {
    if (b.buffer != VK_NULL_HANDLE && b.size >= bytes) return;
    sync();  // no queued submission may still use a buffer that is destroyed
    ctx.destroy_buffer(b);
    b = ctx.create_host_buffer(al(bytes), readback);
  }

  // ---- staging uploads (copied at the start of the next submission) ----------------------------

  uint8_t* stage_upload(const Buffer& dst, VkDeviceSize dst_off, VkDeviceSize bytes) {
    if (dst_off + bytes > dst.size) throw std::logic_error("Compressor: staged upload out of range");
    if (up_busy > synced_q) sync();  // a queued submission still reads up_h from offset 0
    const VkDeviceSize off = al(up_used);
    if (off + bytes > up_h.size) {
      Buffer nb = ctx.create_host_buffer(al(std::max(up_h.size * 2, off + bytes)), false);
      if (up_used) std::memcpy(nb.mapped, up_h.mapped, up_used);
      ctx.destroy_buffer(up_h);
      up_h = nb;
    }
    pending.push_back(Pending{dst.buffer, off, dst.offset + dst_off, bytes});
    up_used = off + bytes;
    return static_cast<uint8_t*>(up_h.mapped) + off;
  }
  void stage_upload(const Buffer& dst, VkDeviceSize dst_off, const void* src, VkDeviceSize bytes) {
    if (bytes == 0) return;
    std::memcpy(stage_upload(dst, dst_off, bytes), src, bytes);
  }

  void sync_bufs(Slot& s) {
    M5Bufs b{};
    b.tokens = s.tokens.address;
    b.lits = s.lits.address;
    b.in_bytes = s.input.address;
    b.qcounts = s.qcounts.address;
    b.metas = s.metas.address;
    b.results = s.ce_out.address;
    b.ce_scratch = s.ce_scratch.address;
    b.csym = s.csym.address;
    b.ctok = s.ctok.address;
    b.dscan = s.dscan.address;
    b.dsym = s.dsym.address;
    b.dctx = s.dctx.address;
    b.lsym = s.lsym.address;
    b.lpp = s.lpp.address;
    b.mode_hist = s.mode_hist.address;
    b.dcost = s.dcost.address;
    b.ainfo = s.ainfo.address;
    b.ctx_lut = ctx_lut.address;
    b.blen_tab = blen_tab.address;
    b.chist = s.chist.address;
    b.ctot = s.ctot.address;
    b.desc = s.desc.address;
    b.counts = s.counts.address;
    b.depths = s.depths.address;
    b.codes = s.codes.address;
    b.hres = s.hres.address;
    b.hjobs = s.hjobs.address;
    b.tsjobs = s.tsjobs.address;
    b.entries = s.entries.address;
    b.states = s.states.address;
    if (!s.bufs_valid || std::memcmp(&b, &s.bufs_h, sizeof(b)) != 0) {
      stage_upload(s.bufs, 0, &b, sizeof(b));
      s.bufs_h = b;
      s.bufs_valid = true;
    }
  }

  // Grow-only own buffer (data-dependent sizes: chist, desc, entries, bp scratch).
  void grow(Slot& s, Buffer& b, const char* name, VkDeviceSize bytes) {
    bytes = std::max<VkDeviceSize>(al(bytes), kAlign);
    if (b.buffer != VK_NULL_HANDLE && b.size >= bytes) return;
    sync();
    const bool listed = b.buffer != VK_NULL_HANDLE;
    ctx.destroy_buffer(b);
    b = ctx.create_device_buffer(bytes);
    if (!listed) {
      bool found = false;
      for (const auto& [n, p] : s.owned) found = found || p == &b;
      if (!found) s.owned.emplace_back(name, &b);
    }
  }

  // ---- submissions -------------------------------------------------------------------------------

  void stamp(VkCommandBuffer cmd, uint32_t st) {
    if (st < kNumStages) wr.last_stage = st;
    if (wr.prof && st < kNumStages) wr.prof->stamp(cmd, st);
  }

  // Queued submission (Context::submit_queued): no host wait. The staged uploads are copied at
  // its start; its GPU time (timestamps) feeds the wave's submission statistics when it retires.
  // The host waits only in sync(), right before it reads back.
  void submit(const std::function<void(VkCommandBuffer)>& rec) {
    if (wr.prof && wr.prof->full()) sync();
    if (queue_depth != 0 && q_inflight.size() >= queue_depth) {
      ctx.poll_queued();  // retire the finished ones first
      if (q_inflight.size() >= queue_depth) {
        // The GPU keeps running the newer queued submissions meanwhile.
        ctx.wait_queued(q_inflight[q_inflight.size() - queue_depth].value);
        ++wr.queue_waits;
      }
    }
    if (up_used != 0) vmaFlushAllocation(ctx.allocator(), up_h.allocation, 0, VK_WHOLE_SIZE);
    wr.last_stage = ~0u;
    uint32_t last_stage = ~0u;
    const bool staged = !pending.empty();
    const size_t nslots = rb_slots.size();
    const uint64_t v = ctx.submit_queued(
        [&](VkCommandBuffer cmd) {
          if (staged) {
            for (const Pending& p : pending) {
              const VkBufferCopy r{up_h.offset + p.src_off, p.dst_off, p.size};
              vkCmdCopyBuffer(cmd, up_h.buffer, p.dst, 1, &r);
            }
            Context::cmd_barrier(cmd);
          }
          if (wr.prof) wr.prof->begin(cmd);
          rec(cmd);
          last_stage = wr.last_stage;
          Context::cmd_host_read_barrier(cmd);
        },
        [this, nslots](double ms) { on_retired(ms, nslots); });
    pending.clear();
    up_used = 0;
    if (staged) up_busy = v;  // up_h is read by this submission
    last_q = v;
    ++wr.submissions;
    q_inflight.push_back(InFlight{v, last_stage});
    if (submit_sync_each) sync();
  }
  // A queued submission retired (in submission order): GPU execution time ms.
  void on_retired(double ms, size_t nslots) {
    const uint32_t st = q_inflight.empty() ? ~0u : q_inflight.front().stage;
    if (!q_inflight.empty()) q_inflight.pop_front();
    wr.gpu_ms += ms;
    wr.max_submit_ms = std::max(wr.max_submit_ms, ms);
    if (wr.log_ms > 0 && ms > wr.log_ms) {
      std::fprintf(stderr, "vbrotli: submission %.1f ms (last stage: %s, %zu streams in the wave)\n", ms,
                   stage_name(st), nslots);
    }
    if (wr.abort_ms > 0 && ms > wr.abort_ms) wr.abort_hit = std::max(wr.abort_hit, ms);
  }
  // Host sync point: waits for every queued submission (no-op if none is outstanding), then
  // makes the readbacks visible and collects the profile.
  void sync() {
    if (last_q > synced_q) {
      ctx.wait_queued(last_q);
      synced_q = last_q;
      for (Slot* s : rb_slots) vmaInvalidateAllocation(ctx.allocator(), s->rb.allocation, 0, VK_WHOLE_SIZE);
      if (wr.prof) wr.prof->collect(wr.stage_ms);
    }
    if (wr.abort_hit > 0) {
      throw std::runtime_error("Compressor: a submission took " + std::to_string(wr.abort_hit) +
                               " ms (> VBR_ABORT_SUBMIT_MS)");
    }
  }
  // Waits for every queued submission without the readback / abort handling of sync().
  void drain() {
    if (last_q > synced_q) {
      ctx.wait_queued(last_q);
      synced_q = last_q;
      if (wr.prof) wr.prof->collect(wr.stage_ms);
    }
  }

  // Records rec(slot) for every slot of ss stage-major (see Context::replay), then stamps st.
  template <class F>
  void run_stage(VkCommandBuffer cmd, const std::vector<Slot*>& ss, uint32_t st, F&& rec) {
    run_items(cmd, ss, st, [&](VkCommandBuffer c, Slot* s) { rec(c, *s); });
  }
  // Same over arbitrary independent work items (e.g. position ranges of several streams).
  template <class T, class F>
  void run_items(VkCommandBuffer cmd, const std::vector<T>& xs, uint32_t st, F&& rec) {
    if (tapes.size() < xs.size()) tapes.resize(xs.size());
    std::vector<CmdTape*> tp;
    for (size_t i = 0; i < xs.size(); ++i) {
      CmdTape& t = tapes[i];
      t.clear();
      {
        CaptureGuard g(&t);
        rec(VkCommandBuffer(VK_NULL_HANDLE), xs[i]);
      }
      tp.push_back(&t);
    }
    Context::replay(cmd, tp);
    stamp(cmd, st);
  }
  struct CandItem {
    Slot* s;
    uint32_t a, b;      // sorted: index entries [a, b); else block-relative positions [a, b)
    bool sorted, last;  // last: the stream's final sorted range (records its count pass)
  };
  template <class F>
  void run_stage(VkCommandBuffer cmd, const std::vector<CandItem>& xs, uint32_t st, F&& rec) {
    run_items(cmd, xs, st, rec);
  }

  static void rb_copy(VkCommandBuffer cmd, const Buffer& src, VkDeviceSize src_off, const Slot& s,
                      VkDeviceSize rb_off, VkDeviceSize bytes) {
    if (bytes == 0) return;
    const VkBufferCopy r{src.offset + src_off, s.rb.offset + rb_off, bytes};
    Context::cmd_copy(cmd, src.buffer, s.rb.buffer, {&r, 1});
  }

  // Copies the heavy counts of s's index over n entries (after record_index) to the readback.
  static void rb_heavy(VkCommandBuffer cmd, const Slot& s, uint32_t n) {
    rb_copy(cmd, s.mf_arena, s.mfws.heavy() - s.mf_arena.address, s, rb_heavy_off(std::max(s.nb, 1u)),
            VkDeviceSize(MatchFinderWorkspace::heavy_tiles(n)) * 4);
  }

  // Consecutive groups of ss with <= cap bytes (by key) each (>= 1 slot).
  template <class Key>
  static std::vector<std::vector<Slot*>> groups(const std::vector<Slot*>& ss, uint64_t cap, Key key) {
    std::vector<std::vector<Slot*>> g;
    uint64_t acc = 0;
    for (Slot* s : ss) {
      const uint64_t k = key(*s);
      if (g.empty() || (!g.back().empty() && acc + k > cap)) {
        g.emplace_back();
        acc = 0;
      }
      g.back().push_back(s);
      acc += k;
    }
    return g;
  }

  // Lock-step block-split / cluster jobs: one submission (and one host round trip) per step.
  uint32_t lockstep(const std::vector<BlockSplitJob*>& jobs, uint32_t st) {
    uint32_t steps = 0;
    std::vector<CmdTape> jt;
    for (;;) {
      std::vector<BlockSplitJob*> act;
      for (BlockSplitJob* j : jobs) {
        if (!j->done()) act.push_back(j);
      }
      if (act.empty()) break;
      if (jt.size() < act.size()) jt.resize(act.size());
      submit([&](VkCommandBuffer cmd) {
        std::vector<CmdTape*> tp;
        for (size_t i = 0; i < act.size(); ++i) {
          jt[i].clear();
          {
            CaptureGuard g(&jt[i]);
            act[i]->record_step(VK_NULL_HANDLE);
          }
          tp.push_back(&jt[i]);
        }
        Context::replay(cmd, tp);
        stamp(cmd, st);
      });
      sync();
      for (BlockSplitJob* j : act) j->finish_step();
      ++steps;
    }
    return steps;
  }

  // ---- stage recorders (one stream; captured) -----------------------------------------------------

  void rec_long_matches(VkCommandBuffer cmd, const Slot& s, uint32_t n_cap, bool sc, uint32_t K,
                        const Options& o) {
    const uint32_t bs = s.bs, len = s.len, window = s.window;
    const uint32_t lo = sc ? bs : (bs > window ? bs - window : 0u);
    const uint32_t m = bs + len - lo;
    if (len == 0 || m < 2) return;
    if (m > s.lkws.capacity) throw std::logic_error("Compressor: long-match workspace too small");
    const MatchFinderWorkspace& w = s.lkws;
    uint32_t gx = 0, gy = 0;
    GpuScan::grid_for((uint64_t(m) + 255) / 256, gx, gy);
    const ZpLKeysPush kp{s.input.address, w.keys_a, w.vals_a, lo, m, n_cap, 0};
    Context::cmd_dispatch(cmd, p_lkeys, &kp, gx, gy);
    Context::cmd_barrier(cmd);
    RadixSortArgs ra;
    ra.keys_a = w.keys_a;
    ra.vals_a = w.vals_a;
    ra.keys_b = w.keys_b;
    ra.vals_b = w.vals_b;
    ra.scratch = w.scratch;
    ra.n = m;
    ra.key_bits = 32;
    const bool in_a = mf.sorter().record(cmd, ra);
    const ZpLMatchPush lp{s.input.address,
                          in_a ? w.keys_a : w.keys_b,
                          in_a ? w.vals_a : w.vals_b,
                          s.cands.address,
                          m,
                          n_cap,
                          bs,
                          bs + len,
                          window,
                          kMaxMatchLen,
                          o.long_match_r != 0 ? o.long_match_r : (o.quality >= 11 ? kLongR : kLongRQ10),
                          K,
                          s.dcands.address};  // coverage written by the candidate pass
    Context::cmd_dispatch(cmd, p_lmatch, &lp, gx, gy);
    Context::cmd_barrier(cmd);
  }

  M3ScorePush score_push(const Slot& s, uint32_t K, bool sc, const Options& o) const {
    return M3ScorePush{s.cands.address, s.ccounts.address, s.dcands.address,
                       parser->best_score().address, parser->best_len().address,
                       parser->best_key().address, s.len, K, sc ? 0u : s.bs, s.bs, s.window,
                       o.dictionary ? 1u : 0u};
  }

  ZopfliDpArgs dp_args(const Slot& s, uint32_t K, bool sc, const Options& o) const {
    ZopfliDpArgs da;
    da.n = s.len;
    da.K = K;
    da.cand_base = 0;
    da.cand_end = s.len;
    da.window = s.window;
    da.max_zopfli_len = o.max_zopfli_len != 0 ? o.max_zopfli_len : (o.quality >= 11 ? kMaxZQ11 : kMaxZQ10);
    da.region_tiles = region_tiles_of(o);
    da.variant = zp_variant(o, zp.fast_subgroup_ok());
    da.abs_base = s.bs;
    da.back_base = sc ? 0u : s.bs;
    da.short_mask = q_short_mask(o);
    da.data = s.input.address;
    da.cands = s.cands.address;
    da.dcands = o.dictionary ? s.dcands.address : 0;
    return da;
  }

  ZopfliFinishArgs finish_args(const Slot& s, const Options& o) const {
    ZopfliFinishArgs fa;
    fa.n = s.len;
    fa.region_tiles = region_tiles_of(o);
    fa.variant = zp_variant(o, zp.fast_subgroup_ok());
    fa.window = s.window;
    fa.abs_base = s.bs;
    fa.data = s.input.address + s.bs;
    fa.tokens = s.tokens.address;
    fa.lits = s.lits.address;
    fa.counts = s.qcounts.address + uint64_t(s.b) * sizeof(Q9Counts);
    return fa;
  }

  // Tail shared by both parsers: tokens -> absolute offsets + padding, command encoding, M5
  // analysis (three stages); the ainfo readback.
  void record_tail(VkCommandBuffer cmd, const std::vector<Slot*>& A, const Options& o, bool fills) {
    run_stage(cmd, A, kStTokFix, [&](VkCommandBuffer c, Slot& s) {
      if (fills) {
        Context::cmd_fill(c, s.dscan.buffer, s.dscan.offset, (VkDeviceSize(s.cap) + 1) * 4, 0);
        Context::cmd_fill(c, s.mode_hist, 0);
      }
      const uint64_t qc = s.qcounts.address + uint64_t(s.b) * sizeof(Q9Counts);
      M3TokFixPush tf{s.tokens.address, qc, s.cap, s.bs, s.len, 0};
      dispatch(c, p_tokfix, &tf, s.cap);
      Context::cmd_barrier(c);
    });
    run_stage(cmd, A, kStCmdEnc, [&](VkCommandBuffer c, Slot& s) {
      CmdEncBuffers eb;
      eb.tokens = s.tokens.address;
      eb.out = s.ce_out.address;
      eb.meta = s.metas.address + uint64_t(s.b) * sizeof(CmdEncMeta);
      eb.scratch = s.ce_scratch.address;
      eb.state = s.states.address + uint64_t(s.b) * sizeof(CmdEncState);
      eb.n = s.cap;
      enc.record(c, eb, s.enc_status);
      Context::cmd_barrier(c);
    });
    run_stage(cmd, A, kStAnalysis, [&](VkCommandBuffer c, Slot& s) {
      const M5Push mpush = s.mpush();
      dispatch(c, p_prep, &mpush, s.cap);
      dispatch(c, p_lit, &mpush, s.len);
      Context::cmd_barrier(c);
      scan.record(c, s.dscan.address, s.dscan.address, uint64_t(s.cap) + 1, s.m5_status);
      Context::cmd_barrier(c);
      M5Push ap = mpush;
      ap.mode = o.distance_params ? 0u : 1u;  // 1: only candidate 0 (NPOSTFIX = NDIRECT = 0)
      Context::cmd_dispatch(c, p_dparam, &ap, o.distance_params ? VBR_M5_NUM_DPARAMS : 1);
      Context::cmd_barrier(c);
      Context::cmd_dispatch(c, p_achoose, &ap, 1);
      Context::cmd_barrier(c);
      dispatch(c, p_drewrite, &mpush, s.cap);
      Context::cmd_barrier(c);
    });
    for (Slot* s : A) rb_copy(cmd, s->ainfo, 0, *s, kRbAInfo, sizeof(M5AInfo));
  }

  // m3_layout + m3_concat of the finished streams F, and their final readbacks.
  void record_finalize(VkCommandBuffer cmd, const std::vector<Slot*>& F, bool sc, bool zq) {
    if (F.empty()) return;
    run_stage(cmd, F, kStLayout, [&](VkCommandBuffer c, Slot& s) {
      M3LayoutPush lyp{s.info.address, s.status.address, s.runs.address, s.out.address,
                       s.result.address, s.bits.address, s.input.address, s.lgwin, sc ? 1u : 0u,
                       s.nb, 0};
      Context::cmd_dispatch(c, p_layout, &lyp, 1);
      Context::cmd_barrier(c);
    });
    std::vector<Slot*> C;
    for (Slot* s : F) {
      if (s->nb > 0) C.push_back(s);
    }
    if (!C.empty()) {
      run_stage(cmd, C, kStConcat, [&](VkCommandBuffer c, Slot& s) {
        uint32_t max_words = 0;
        for (uint32_t k = 0; k < s.nb; ++k) max_words = std::max(max_words, bit_words(s.info_h[4 * k + 1]));
        M3ConcatPush cp{s.runs.address, s.out.address, s.nb, 0};
        Context::cmd_dispatch(c, p_concat, &cp, std::clamp<uint32_t>((max_words + 255) / 256, 1, 65535), s.nb);
        Context::cmd_barrier(c);
      });
    }
    for (Slot* s : F) {
      rb_copy(cmd, s->result, 0, *s, kRbResult, 16);
      if (s->nb == 0) continue;
      const VkDeviceSize nb = s->nb;
      rb_copy(cmd, s->states, 0, *s, kRbBlocks, nb * sizeof(CmdEncState));
      rb_copy(cmd, s->info, 0, *s, kRbBlocks + nb * sizeof(CmdEncState), nb * 16);
      rb_copy(cmd, s->qcounts, 0, *s, kRbBlocks + nb * (sizeof(CmdEncState) + 16), nb * sizeof(Q9Counts));
      if (zq) rb_copy(cmd, s->zp_status, 4, *s, kRbErr + 4, 4);
      rb_copy(cmd, s->enc_status, 4, *s, kRbErr + 8, 4);
      rb_copy(cmd, s->m5_status, 4, *s, kRbErr + 12, 4);
    }
  }

  // ---- one wave ---------------------------------------------------------------------------------

  struct Item {
    uint32_t idx;
    std::span<const uint8_t> in;
  };

  void run_wave(const std::vector<Item>& items, const Options& o,
                std::vector<std::vector<uint8_t>>& outputs, std::vector<Stats>* stream_stats,
                BatchStats* bs);
};

void Compressor::Impl::run_wave(const std::vector<Item>& items, const Options& o,
                                std::vector<std::vector<uint8_t>>& outputs,
                                std::vector<Stats>* stream_stats, BatchStats* bstats) {
  const auto t_wave = std::chrono::steady_clock::now();
  const uint32_t W = uint32_t(items.size());
  const bool zq = o.quality >= 10;  // ZopfliParser (optimal parse) instead of the q9 lazy parse
  const bool sc = o.self_contained;
  SlotSize z;
  for (const Item& it : items) z.merge(size_for(uint32_t(it.in.size()), o));
  prepare(W, z, o);
  {
    std::unique_ptr<StageProfiler> prof = std::move(wr.prof);
    const double abort_ms = wr.abort_ms, log_ms = wr.log_ms;
    wr = WaveRun{};
    wr.prof = std::move(prof);
    wr.abort_ms = abort_ms;
    wr.log_ms = log_ms;
    if (o.profile && !wr.prof) wr.prof = std::make_unique<StageProfiler>(ctx, 32 * StageProfiler::kSeg);
    if (!o.profile) wr.prof.reset();
  }
  const uint64_t waits0 = ctx.sync_stats().waits;

  std::vector<Slot*> all(W);
  uint32_t max_nb = 0;
  for (uint32_t i = 0; i < W; ++i) {
    Slot& s = *slots[i];
    all[i] = &s;
    s.idx = items[i].idx;
    s.n = uint32_t(items[i].in.size());
    s.nb = blocks_of(s.n, o);
    s.blk = std::min(o.block_size, std::max(s.n, 4096u));
    s.lgwin = effective_lgwin(o.lgwin, s.n);  // per stream: the smallest window covering it
    s.window = (1u << s.lgwin) - 16u;
    s.st = Stats{};
    s.st.blocks = s.nb;
    max_nb = std::max(max_nb, s.nb);
    const uint32_t nb1 = std::max(s.nb, 1u);
    s.word_off.assign(size_t(s.nb) + 1, 0);
    s.info_h.assign(size_t(nb1) * 4, 0);
    for (uint32_t b = 0; b < s.nb; ++b) {
      const uint32_t bsb = b * o.block_size, len = std::min(o.block_size, s.n - bsb);
      s.word_off[b + 1] = s.word_off[b] + bit_words(len);
      s.info_h[4 * b + 0] = bsb;
      s.info_h[4 * b + 1] = len;
      s.info_h[4 * b + 2] = s.word_off[b];
    }
    if (VkDeviceSize(std::max<uint32_t>(s.word_off[s.nb], 1)) * 4 > s.bits.size ||
        out_bound(s.n, s.nb) + 16 > s.out.size) {
      throw std::logic_error("Compressor: slot buffers too small");
    }
  }
  rb_slots = all;

  // ---- uploads: inputs (packed, one copy), per-block command-encoder metas, block info --------
  const auto t_up = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < W; ++i) {
    Slot& s = *all[i];
    uint8_t* p = stage_upload(s.input, 0, VkDeviceSize(s.n) + 64);
    if (s.n) std::memcpy(p, items[i].in.data(), s.n);
    std::memset(p + s.n, 0, 64);
    const uint32_t nb1 = std::max(s.nb, 1u);
    auto* m = reinterpret_cast<CmdEncMeta*>(stage_upload(s.metas, 0, sizeof(CmdEncMeta) * nb1));
    for (uint32_t b = 0; b < nb1; ++b) {
      CmdEncMeta x{};
      x.lgwin = s.lgwin;
      // Normal streams: block 0 starts from the RFC ring; later blocks get theirs from
      // m3_blockfin on the GPU. Self-contained: no usable ring in any block.
      const uint32_t* ring = sc ? kRingNone : kRingStart;
      for (int k = 0; k < 4; ++k) x.ring_init[k] = ring[k];
      for (int k = 0; k < VBR_NUM_INS_COPY_CODES; ++k) {
        x.ins_base[k] = lut.insert_len_base[k];
        x.ins_extra[k] = lut.insert_len_extra[k];
        x.copy_base[k] = lut.copy_len_base[k];
        x.copy_extra[k] = lut.copy_len_extra[k];
      }
      for (int k = 0; k < 32; ++k) x.dict_size_bits[k] = tables.lut.size_bits_by_length[k];
      std::memcpy(&m[b], &x, sizeof(x));
    }
    stage_upload(s.info, 0, s.info_h.data(), s.info_h.size() * 4);
    s.entries = Buffer{};  // placed per block
    sync_bufs(s);
    if (bstats) bstats->upload_bytes += uint64_t(s.n) + 64;
  }
  const double up_ms = ms_since(t_up);

  // ---- stream initialisation (one submission incl. the upload copies) -------------------------
  std::vector<Slot*> empty;
  for (Slot* s : all) {
    if (s->nb == 0) empty.push_back(s);
  }
  submit([&](VkCommandBuffer cmd) {
    run_stage(cmd, all, ~0u, [&](VkCommandBuffer c, Slot& s) {
      Context::cmd_fill(c, s.bits, 0);
      Context::cmd_fill(c, s.out, 0);
    });
    record_finalize(cmd, empty, sc, zq);
  });
  // The global match index (not self-contained: over the whole input).
  if (!sc) {
    std::vector<Slot*> I;
    for (Slot* s : all) {
      if (s->n > 0) I.push_back(s);
    }
    for (const auto& g : groups(I, kIndexGroupBytes, [](const Slot& s) { return uint64_t(s.n); })) {
      submit([&](VkCommandBuffer cmd) {
        run_stage(cmd, g, kStIndex, [&](VkCommandBuffer c, Slot& s) {
          mf.record_index(c, s.input.address, s.n, s.mfws);
          rb_heavy(c, s, s.n);
        });
      });
    }
  }

  // ---- meta-blocks, all streams of the wave in lock step ----------------------------------------
  for (uint32_t b = 0; b < max_nb; ++b) {
    std::vector<Slot*> A;
    for (Slot* s : all) {
      if (s->nb > b) A.push_back(s);
    }
    for (Slot* s : A) {
      s->b = b;
      s->bs = s->info_h[4 * b];
      s->len = s->info_h[4 * b + 1];
      s->cap = token_cap(s->len, zq);
    }
    auto kK = [&](const Slot& s) {
      return o.match_k != 0 ? std::min(o.match_k, k_for(s.blk))
                            : (o.quality == 10 ? std::min(4u, k_for(s.blk)) : k_for(s.blk));
    };
    auto mparams = [&](const Slot& s) {
      MatchFindParams mp;
      mp.window = s.window;
      mp.max_len = kMaxMatchLen;
      mp.R = o.match_r != 0 ? o.match_r : (o.quality >= 11 ? kRQ11 : (zq ? kRQ10 : kR));
      mp.K = kK(s);
      mp.min_len = 4;
      return mp;
    };
    auto len_key = [](const Slot& s) { return uint64_t(s.len); };
    const auto G = groups(A, kGroupBytes, len_key);

    // ---- phase A: (per-block index), candidates, (long matches), dictionary ------------------
    if (sc) {
      for (const auto& g : G) {
        submit([&](VkCommandBuffer cmd) {
          run_stage(cmd, g, kStIndex, [&](VkCommandBuffer c, Slot& s) {
            mf.record_index(c, s.input.address + s.bs, s.len, s.mfws);
            rb_heavy(c, s, s.len);
          });
        });
      }
    }
    {
      // Work items packed into submissions (see kCandSubmitMs). A stream whose index covers
      // exactly its block (self-contained, or a single-block stream) is split into ranges of its
      // SORTED index (every thread does useful work; its count pass follows its last range), cut
      // at 256-entry tiles by the estimated time of the index's work density; a multi-block
      // stream's whole-input index into block-relative position ranges [a, b) (every dispatch
      // passes over all n index entries), <= kCandSubmitBytes positions per submission.
      std::vector<std::vector<CandItem>> subs(1);
      const double budget_ns = kCandSubmitMs * 1e6;
      double acc_ns = 0;
      uint64_t acc = 0, acc_entries = 0;
      for (Slot* s : A) {
        const bool sorted = sc || s->nb == 1;
        if (sorted) {
          const double entry_ns = cand_entry_ns(mparams(*s).R);
          sync();  // heavy counts of the index submission(s)
          const auto* hv = reinterpret_cast<const uint32_t*>(s->rbp(rb_heavy_off(std::max(s->nb, 1u))));
          const uint32_t T = MatchFinderWorkspace::kHeavyTile;
          uint32_t a = 0;
          for (uint32_t t = 0; t * T < s->len; ++t) {
            const uint32_t e = std::min(s->len, (t + 1) * T), h = std::min(hv[t], e - t * T);
            const double cost = double(e - t * T - h) * entry_ns + double(h) * kCandHeavyNs;
            if (acc_entries > 0 && (acc_ns + cost > budget_ns || acc_entries + (e - t * T) > kCandMaxEntries)) {
              if (t * T > a) subs.back().push_back(CandItem{s, a, t * T, true, false});
              a = t * T;
              subs.emplace_back();
              acc_ns = 0;
              acc_entries = 0;
            }
            acc_ns += cost;
            acc_entries += e - t * T;
          }
          subs.back().push_back(CandItem{s, a, s->len, true, true});
          continue;
        }
        // The walk cost per position grows with R: above R = 512 the chunk and the per-submission
        // position budget shrink by R / 512 (q11 R = 2048: 128 KiB; a 512 KiB chunk of repetitive
        // web data took ~100 ms on the RX 9060 XT). Position ranges never change the candidates.
        const uint32_t rscale = std::max(1u, mparams(*s).R / 512u);
        const uint32_t chunk = kCandChunkMulti / rscale;
        const uint64_t pos_budget = kCandSubmitBytes / rscale;
        for (uint32_t a = 0; a < s->len; a += chunk) {
          const uint32_t e = std::min(s->len, a + chunk);
          if (!subs.back().empty() && acc + (e - a) > pos_budget) {
            subs.emplace_back();
            acc = 0;
          }
          subs.back().push_back(CandItem{s, a, e, false, false});
          acc += e - a;
        }
      }
      for (const auto& items : subs) {
        if (items.empty()) continue;
        submit([&](VkCommandBuffer cmd) {
          run_stage(cmd, items, kStCands, [&](VkCommandBuffer c, const CandItem& it) {
            Slot& s = *it.s;
            const uint32_t K = kK(s);
            // q10 / q11 long matches: the coverage distances go to dcands (free until the
            // dictionary pass, which runs after the long-match pass).
            const uint64_t cover = (zq && long_matches_on(o, s.n)) ? s.dcands.address : 0;
            if (it.sorted) {
              // Index entries [a, b) of the block's (sc) or the whole single-block input's index.
              const uint32_t pb = sc ? 0u : s.bs;
              mf.record_candidates_sorted(c, s.input.address + (sc ? s.bs : 0u), sc ? s.len : s.n,
                                          mparams(s), pb, pb + s.len, it.a, it.b, s.cands.address,
                                          s.mfws, cover);
              if (it.last) mf.record_counts(c, s.cands.address, s.ccounts.address, s.len, K);
              return;
            }
            const uint64_t out = s.cands.address + uint64_t(it.a) * K * sizeof(MatchCandidate);
            const uint64_t cnt = s.ccounts.address + it.a;
            mf.record_candidates(c, s.input.address, s.n, mparams(s), s.bs + it.a, s.bs + it.b, out, cnt,
                                 s.mfws, cover != 0 ? cover + uint64_t(it.a) * 4 : 0);
          });
        });
      }
    }
    for (const auto& g : G) {
      submit([&](VkCommandBuffer cmd) {
        if (zq && o.long_matches) {
          run_stage(cmd, g, kStLongMatch, [&](VkCommandBuffer c, Slot& s) {
            if (long_matches_on(o, s.n)) rec_long_matches(c, s, sc ? s.bs + s.len : s.n, sc, kK(s), o);
          });
        }
        run_stage(cmd, g, kStDict, [&](VkCommandBuffer c, Slot& s) {
          if (o.dictionary) dm.record(c, s.input.address + s.bs, s.len, s.dcands.address);
          Context::cmd_barrier(c);
        });
      });
    }

    if (!zq) {
      // q9: score + lazy parse stream after stream (shared Q9Parser), then the tail.
      submit([&](VkCommandBuffer cmd) {
        for (Slot* s : A) {
          const M3ScorePush sp = score_push(*s, kK(*s), sc, o);
          dispatch(cmd, p_score, &sp, s->len);
          Context::cmd_barrier(cmd);
          stamp(cmd, kStScore);
          Q9ParseArgs pa;
          pa.n = s->len;
          pa.data = s->input.address + s->bs;
          pa.tokens = s->tokens.address;
          pa.lits = s->lits.address;
          pa.counts = s->qcounts.address + uint64_t(b) * sizeof(Q9Counts);
          parser->record_parse(cmd, pa);
          stamp(cmd, kStParse);
          rb_copy(cmd, parser->scan_status(), 4, *s, kRbErr + 0, 4);
          Context::cmd_barrier(cmd);
        }
        record_tail(cmd, A, o, true);
      });
    } else {
      // q10 / q11: ZopfliParser over the block frame [bs, bs + len); references may reach
      // before bs (not in self-contained mode).
      if (o.calibrate_costs) {
        // Cost calibration: the q9 lazy parse of the block (shared parser, stream after stream),
        // its region histograms -> cost tables for the first DP pass.
        submit([&](VkCommandBuffer cmd) {
          for (Slot* s : A) {
            const M3ScorePush sp = score_push(*s, kK(*s), sc, o);
            dispatch(cmd, p_score, &sp, s->len);
            Context::cmd_barrier(cmd);
            Q9ParseArgs pa;
            pa.n = s->len;
            pa.data = s->input.address + s->bs;
            pa.tokens = s->tokens.address;
            pa.lits = s->lits.address;
            pa.counts = s->qcounts.address + uint64_t(b) * sizeof(Q9Counts);
            parser->record_parse(cmd, pa);
          }
          run_stage(cmd, A, kStParse, [&](VkCommandBuffer c, Slot& s) {
            const ZopfliDpArgs da = dp_args(s, kK(s), sc, o);
            const uint64_t qc = s.qcounts.address + uint64_t(b) * sizeof(Q9Counts);
            Context::cmd_fill(c, s.zws.hist, 0);
            Context::cmd_barrier(c);
            const ZpTokHistPush hp{s.tokens.address, s.lits.address, qc,
                                   s.zws.hist.address, s.window, s.bs, da.region_tiles, 0};
            uint32_t gx = 0, gy = 0;
            GpuScan::grid_for((uint64_t(q9_token_cap(s.len)) + 255) / 256, gx, gy);
            Context::cmd_dispatch(c, tokhist_for(o), &hp, gx, gy);
            Context::cmd_barrier(c);
            const uint32_t nreg = ZopfliParser::regions(s.len, da.region_tiles, da.variant.tile);
            const ZpCalCostsPush cp{s.zws.hist.address, s.zws.costs.address, nreg, o.calibrate_mix};
            GpuScan::grid_for(nreg, gx, gy);
            Context::cmd_dispatch(c, p_calcosts, &cp, gx, gy);
            Context::cmd_barrier(c);
          });
        });
      }
      const int passes = int(dp_passes(o));
      const uint32_t T = zp_variant(o).tile;
      // DP kernel of this round (Options::zopfli_tt): zopfli_dp_tt with enough tiles in flight
      std::vector<uint32_t> nt;
      uint32_t max_nt = 0, sum_nt = 0;
      for (Slot* s : A) {
        nt.push_back(ZopfliParser::tiles(s->len, T));
        max_nt = std::max(max_nt, nt.back());
        sum_nt += nt.back();
      }
      const DpPlan plan = dp_plan(nt, o);
      const uint32_t chunk = plan.chunk;
      const ZopfliVariant tv = tt_variant(o, plan.tt);
      if (sum_nt >= wr.round_tiles) {
        wr.round_tiles = sum_nt;
        wr.round_tt = plan.tt;
      }
      for (int pass = 1; pass <= passes; ++pass) {
        for (uint32_t t0 = 0; t0 < max_nt; t0 += chunk) {
          std::vector<Slot*> D;
          std::vector<VkDeviceSize> scr;  // zopfli_dp_tt scratch offset per stream of D
          VkDeviceSize off = 0;
          uint32_t sub_tiles = 0;
          for (Slot* s : A) {
            const uint32_t t = ZopfliParser::tiles(s->len, T);
            if (t0 >= t) continue;
            D.push_back(s);
            scr.push_back(off);
            const uint32_t n = std::min(t, t0 + chunk) - t0;
            sub_tiles += n;
            if (plan.tt != 0) off += ZopfliParser::tt_scratch_bytes(n, tv);
          }
          if (off > tt_scr.size) throw std::logic_error("Compressor: zopfli_dp_tt scratch too small");
          ++wr.dp_submissions;
          wr.dp_tiles += sub_tiles;
          if (plan.tt != 0) {
            ++wr.dp_tt_submissions;
            wr.dp_tt_tiles += sub_tiles;
          }
          submit([&](VkCommandBuffer cmd) {
            run_stage(cmd, D, kStZopfliDp, [&](VkCommandBuffer c, Slot& s) {
              ZopfliDpArgs da = dp_args(s, kK(s), sc, o);
              da.use_costs = pass >= 2 || o.calibrate_costs;
              if (pass >= 2 && o.zopfli_litctx != 0) {
                da.variant.litpos = true;
                da.litpos = s.zp_litc.address;
              }
              da.tile_begin = t0;
              da.tile_end = std::min(ZopfliParser::tiles(s.len, T), t0 + chunk);
              if (plan.tt != 0) {
                const size_t si = size_t(std::find(D.begin(), D.end(), &s) - D.begin());
                da.variant = tv;
                da.tt_scratch = tt_scr.address + scr[si];
              }
              zp.record_dp(c, da, s.zws);
            });
          });
        }
        if (pass < passes) {
          submit([&](VkCommandBuffer cmd) {
            run_stage(cmd, A, kStZopfliFinish, [&](VkCommandBuffer c, Slot& s) {
              ZopfliFinishArgs fa = finish_args(s, o);
              fa.collect_hist = true;
              zp.record_finish(c, fa, s.zws);
            });
            run_stage(cmd, A, kStZopfliCosts, [&](VkCommandBuffer c, Slot& s) {
              const uint32_t rt = finish_args(s, o).region_tiles;
              if (o.pass2_mix > 0.0f) {
                const uint32_t nreg = ZopfliParser::regions(s.len, rt, T);
                const ZpCalCostsPush cp{s.zws.hist.address, s.zws.costs.address, nreg, o.pass2_mix};
                uint32_t gx = 0, gy = 0;
                GpuScan::grid_for(nreg, gx, gy);
                Context::cmd_dispatch(c, p_calcosts, &cp, gx, gy);
                Context::cmd_barrier(c);
              } else {
                zp.record_costs(c, s.len, rt, s.zws, T);
              }
              if (o.zopfli_litctx != 0) {  // diagnostic literal-cost oracle for the next pass
                const uint32_t mode = o.zopfli_litctx - 1;
                Context::cmd_fill(c, s.zp_ctxh, 0);
                Context::cmd_barrier(c);
                const ZpCtxLitPush lp{s.tokens.address, s.lits.address, finish_args(s, o).counts,
                                      s.input.address, ctx_lut.address, s.zp_ctxh.address, s.bs, rt,
                                      mode, 0};
                uint32_t gx = 0, gy = 0;
                GpuScan::grid_for((uint64_t(s.cap) + 255) / 256, gx, gy);
                Context::cmd_dispatch(c, p_ctxlit, &lp, gx, gy);
                Context::cmd_barrier(c);
                const ZpCtxCostPush cp{s.input.address, ctx_lut.address, s.zp_ctxh.address,
                                       s.zp_litc.address, s.len, s.bs, rt, mode,
                                       o.zopfli_litctx_alpha, 0};
                GpuScan::grid_for((uint64_t(s.len) + 255) / 256, gx, gy);
                Context::cmd_dispatch(c, p_ctxcost, &cp, gx, gy);
                Context::cmd_barrier(c);
              }
            });
          });
        }
      }
      submit([&](VkCommandBuffer cmd) {
        run_stage(cmd, A, kStZopfliFinish, [&](VkCommandBuffer c, Slot& s) {
          Context::cmd_fill(c, s.dscan.buffer, s.dscan.offset, (VkDeviceSize(s.cap) + 1) * 4, 0);
          Context::cmd_fill(c, s.mode_hist, 0);
          ZopfliFinishArgs fa = finish_args(s, o);
          fa.collect_hist = false;
          zp.record_finish(c, fa, s.zws);
          const ZpMergePush zm{s.tokens.address, fa.counts};
          uint32_t gx = 0, gy = 0;
          GpuScan::grid_for((uint64_t(s.cap) + 255) / 256, gx, gy);
          Context::cmd_dispatch(c, p_zmerge, &zm, gx, gy);
          Context::cmd_barrier(c);
        });
        record_tail(cmd, A, o, false);
      });
    }
    sync();  // ainfo of the tail submission
    for (Slot* s : A) {
      M5AInfo& a = s->a;
      std::memcpy(&a, s->rbp(kRbAInfo), sizeof(a));
      if (!o.distance_params && (a.npostfix != 0 || a.ndirect != 0)) {
        throw std::runtime_error("Compressor: distance parameters chosen while disabled");
      }
      if (a.num_lits > s->len || a.num_cmds > s->cap || a.num_dists > a.num_cmds || a.num_cmds == 0) {
        throw std::runtime_error("Compressor: inconsistent phase-A counts in block " + std::to_string(b));
      }
      s->st.npostfix_blocks += a.npostfix != 0 ? 1u : 0u;
      s->st.ndirect_blocks += a.ndirect != 0 ? 1u : 0u;
      ++s->st.ctx_mode_blocks[a.ctx_mode & 3];
    }

    // ---- block splits: literals / commands / distances of every stream, lock-step jobs -------
    const auto t_split = std::chrono::steady_clock::now();
    {
      std::vector<BlockSplitJob*> jobs;
      // Options::block_refine: the DP splitter at q10 / q11.
      BlockSplitOptions dpo;
      if (q_block_refine(o)) {
        dpo.dp_passes_pre = o.block_refine_pre != 0 ? o.block_refine_pre : 5u;
        dpo.dp_passes_post = o.block_refine_post != 0 ? o.block_refine_post : 2u;
        dpo.dp_max_codes = o.block_refine_codes != 0 ? o.block_refine_codes : 32u;
      }
      for (Slot* s : A) {
        const M5AInfo& a = s->a;
        // Self-contained blocks: the literals at block positions 0 and 1 have context bytes from
        // before the block, which an isolated decoder does not have. They form a block of their
        // own type 0 whose context map entries all point at tree 0 (context-free).
        s->k0 = sc ? std::min<uint32_t>(2u, std::min(a.first_lit_run, a.num_lits)) : 0u;
        for (HostSplit& h : s->sp) h = HostSplit{};
        const uint32_t rest = a.num_lits - s->k0;
        s->lit_split = rest > 0 && o.block_split;
        if (s->lit_split) {
          BlockSplitOptions bo = dpo;
          bo.alphabet_size = 256;
          s->jobs[0]->start_split(s->lsym.address + VkDeviceSize(s->k0) * 2, rest, bo, false);
          jobs.push_back(s->jobs[0].get());
        }
        if (o.block_split) {
          BlockSplitOptions bo = dpo;
          bo.alphabet_size = 704;
          s->jobs[1]->start_split(s->csym.address, a.num_cmds, bo, false);
          jobs.push_back(s->jobs[1].get());
          if (a.num_dists > 0) {
            bo.alphabet_size = a.dist_alphabet;
            s->jobs[2]->start_split(s->dsym.address, a.num_dists, bo, false);
            jobs.push_back(s->jobs[2].get());
          }
        }
      }
      const uint32_t steps = lockstep(jobs, kStBlockSplit);
      if (bstats) bstats->split_steps += steps;
      for (Slot* s : A) {
        const M5AInfo& a = s->a;
        const uint32_t k0 = s->k0;
        HostSplit& h = s->sp[0];
        const uint32_t rest = a.num_lits - k0;
        if (k0 > 0) {
          h.start = {0};
          h.len = {k0};
          h.type = {0};
          h.ntypes = 1;
        }
        bool done = false;
        if (s->lit_split) {
          const BlockSplitResult& r = s->jobs[0]->result();
          if (r.num_types + (k0 > 0 ? 1u : 0u) <= 256u) {
            to_host_split(h, r, k0, k0 > 0 ? 1u : 0u);
            done = true;
          }
        }
        if (!done) {
          if (k0 > 0 && rest > 0) {
            h.start.push_back(k0);
            h.len.push_back(rest);
            h.type.push_back(1);
            h.ntypes = 2;
          } else if (k0 == 0) {
            h.single(a.num_lits);
          }
        }
        if (o.block_split) {
          to_host_split(s->sp[1], s->jobs[1]->result(), 0, 0);
          if (a.num_dists > 0) to_host_split(s->sp[2], s->jobs[2]->result(), 0, 0);
        }
        if (s->sp[1].start.empty()) s->sp[1].single(a.num_cmds);
        if (s->sp[2].start.empty()) s->sp[2].single(a.num_dists);
        for (int k = 0; k < 3; ++k) {
          s->st.block_types[k] += s->sp[k].ntypes;
          s->st.block_switches[k] += uint32_t(s->sp[k].start.size()) - 1;
        }
      }
    }
    const double split_ms = ms_since(t_split);

    // ---- literal context map ------------------------------------------------------------------
    const auto t_cl = std::chrono::steady_clock::now();
    {
      std::vector<Slot*> C;
      for (Slot* s : A) {
        const M5AInfo& a = s->a;
        s->ntl = s->sp[0].ntypes;
        s->lit_map.assign(size_t(s->ntl) * 64, 0);
        s->lit_trees = 1;
        s->clustering = false;
        if (!o.context_modeling) {
          for (uint32_t t = 0; t < s->ntl; ++t) {
            for (uint32_t c = 0; c < 64; ++c) s->lit_map[t * 64 + c] = t;
          }
          s->lit_trees = s->ntl;
        } else if (a.num_lits > s->k0) {
          // Plan with a provisional map so m5_ctxhist can read cat[0] / ctx_mode / num_lits.
          s->dist_map.assign(4, 0);
          plan_block(s->plan, a, s->len, s->sp, s->lit_map, 1, s->dist_map, 1);
          grow(*s, s->desc, "desc", VBR_M5_DESC_BYTES + s->plan.area.size() * 4);
          grow(*s, s->chist, "chist", VkDeviceSize(s->ntl) * 64 * 256 * 4);
          sync_bufs(*s);
          stage_upload(s->desc, 0, &s->plan.d, sizeof(M5Desc));
          stage_upload(s->desc, VBR_M5_DESC_BYTES, s->plan.area.data(), s->plan.area.size() * 4);
          s->clustering = true;
          C.push_back(s);
        }
      }
      if (!C.empty()) {
        submit([&](VkCommandBuffer cmd) {
          run_stage(cmd, C, kStCtxHist, [&](VkCommandBuffer c, Slot& s) {
            Context::cmd_fill(c, s.chist.buffer, s.chist.offset, VkDeviceSize(s.ntl) * 64 * 256 * 4, 0);
            Context::cmd_fill(c, s.ctot.buffer, s.ctot.offset, VkDeviceSize(s.ntl) * 64 * 4, 0);
            Context::cmd_barrier(c);
            M5Push cp = s.mpush();
            cp.p0 = s.k0;
            dispatch(c, p_ctxhist, &cp, s.a.num_lits - s.k0);
            Context::cmd_barrier(c);
          });
          for (Slot* s : C) rb_copy(cmd, s->ctot, 0, *s, kRbCtot, VkDeviceSize(s->ntl) * 64 * 4);
        });
        sync();
        std::vector<BlockSplitJob*> jobs;
        for (Slot* s : C) {
          const uint32_t* ct = reinterpret_cast<const uint32_t*>(s->rbp(kRbCtot));
          s->ctot_h.assign(ct, ct + size_t(s->ntl) * 64);
          s->cl_idx.clear();
          for (uint32_t h = (s->k0 > 0 ? 64u : 0u); h < s->ntl * 64; ++h) {
            if (s->ctot_h[h] != 0) s->cl_idx.push_back(h);
          }
          if (!s->cl_idx.empty()) {
            s->jobs[0]->start_cluster(s->chist, s->cl_idx, 256, false);
            jobs.push_back(s->jobs[0].get());
          }
        }
        const uint32_t steps = lockstep(jobs, kStCluster);
        if (bstats) bstats->cluster_steps += steps;
        for (Slot* s : C) {
          const HistClusterResult cr = s->cl_idx.empty() ? HistClusterResult{} : s->jobs[0]->cluster_result();
          s->lit_trees = std::max<uint32_t>(cr.num_clusters, 1);
          for (size_t i = 0; i < s->cl_idx.size(); ++i) s->lit_map[s->cl_idx[i]] = cr.cluster_of[i];
          // Empty contexts copy their predecessor in the type (cheap MTF/RLE runs).
          std::vector<uint32_t>& lit_map = s->lit_map;
          const std::vector<uint32_t>& ctot_h = s->ctot_h;
          for (uint32_t t = (s->k0 > 0 ? 1u : 0u); t < s->ntl; ++t) {
            uint32_t first = ~0u;
            for (uint32_t c = 0; c < 64 && first == ~0u; ++c) {
              if (ctot_h[t * 64 + c] != 0) first = lit_map[t * 64 + c];
            }
            uint32_t prev = first == ~0u ? (t > 0 ? lit_map[t * 64 - 1] : 0u) : first;
            for (uint32_t c = 0; c < 64; ++c) {
              if (ctot_h[t * 64 + c] != 0) prev = lit_map[t * 64 + c];
              else lit_map[t * 64 + c] = prev;
            }
          }
          ++s->st.clustered_blocks;
        }
      }
      for (Slot* s : A) {
        s->st.lit_trees += s->lit_trees;
        // Distance context map: trivial (tree = block type).
        const uint32_t ntd = s->sp[2].ntypes;
        s->dist_map.assign(size_t(ntd) * 4, 0);
        for (uint32_t t = 0; t < ntd; ++t) {
          for (uint32_t c = 0; c < 4; ++c) s->dist_map[t * 4 + c] = t;
        }
      }
    }
    const double cluster_ms = ms_since(t_cl);
    for (Slot* s : A) {
      s->st.split_ms += split_ms;
      s->st.cluster_ms += cluster_ms;
    }

    // ---- phase C: prefix codes, header, command stream, bits (+ layout of finished streams) ---
    std::vector<Slot*> F;
    for (Slot* s : A) {
      plan_block(s->plan, s->a, s->len, s->sp, s->lit_map, s->lit_trees, s->dist_map, s->sp[2].ntypes);
      s->ne = s->plan.num_entries;
      const VkDeviceSize eb = VkDeviceSize(s->ne) * sizeof(BitpackEntry);
      const VkDeviceSize bb = BitPackerGpu::scratch_bytes(s->ne);
      const VkDeviceSize ce = ce_total(std::max(s->sz.blk, 4096u));
      if (ce + al(eb) + al(bb) <= s->c_arena.size) {
        s->entries = s->c_arena.view(ce, al(eb));
        s->bp_scratch = s->c_arena.view(ce + al(eb), al(bb));
      } else {
        grow(*s, s->entries_own, "entries", eb);
        grow(*s, s->bp_own, "bp_scratch", bb);
        s->entries = s->entries_own;
        s->bp_scratch = s->bp_own;
      }
      grow(*s, s->desc, "desc", VBR_M5_DESC_BYTES + s->plan.area.size() * 4);
      sync_bufs(*s);
      stage_upload(s->desc, 0, &s->plan.d, sizeof(M5Desc));
      stage_upload(s->desc, VBR_M5_DESC_BYTES, s->plan.area.data(), s->plan.area.size() * 4);
      stage_upload(s->hjobs, 0, s->plan.hj.data(), s->plan.hj.size() * sizeof(HuffmanJob));
      stage_upload(s->tsjobs, 0, s->plan.tj.data(), s->plan.tj.size() * sizeof(TreeSerJob));
      if (s->nb == b + 1) F.push_back(s);
    }
    submit([&](VkCommandBuffer cmd) {
      run_stage(cmd, A, kStHist, [&](VkCommandBuffer c, Slot& s) {
        const BlockPlan& plan = s.plan;
        const uint32_t hsyms = plan.hj.back().counts_offset + VBR_TREESER_MAX_ALPHABET;
        Context::cmd_fill(c, s.counts.buffer, s.counts.offset,
                          std::min<VkDeviceSize>(VkDeviceSize(hsyms) * 4, s.counts.size), 0);
        Context::cmd_fill(c, s.entries.buffer, s.entries.offset, VkDeviceSize(s.ne) * sizeof(BitpackEntry), 0);
        Context::cmd_barrier(c);
        const M5Push mpush = s.mpush();
        dispatch(c, p_hist, &mpush, std::max(s.a.num_lits, s.cap));
        Context::cmd_dispatch(c, p_cmap, &mpush, 2);
        Context::cmd_barrier(c);
        if (o.optimize_histograms) {
          const uint32_t ntrees = s.lit_trees + s.sp[1].ntypes + s.sp[2].ntypes;
          Context::cmd_dispatch(c, p_rleopt, &mpush, (ntrees + 63) / 64);
          Context::cmd_barrier(c);
        }
      });
      run_stage(cmd, A, kStHuffman, [&](VkCommandBuffer c, Slot& s) {
        HuffmanBuilderGpu::Args ha;
        ha.counts = s.counts.address;
        ha.jobs = s.hjobs.address;
        ha.depths = s.depths.address;
        ha.codes = s.codes.address;
        ha.results = s.hres.address;
        ha.num_jobs = s.plan.d.num_jobs;
        huff.record(c, ha);
        Context::cmd_barrier(c);
      });
      run_stage(cmd, A, kStTrees, [&](VkCommandBuffer c, Slot& s) {
        const BlockPlan& plan = s.plan;
        const M5Push mpush = s.mpush();
        const uint32_t nhdr = std::max({plan.d.num_jobs, plan.d.map[0].size, plan.d.map[1].size});
        dispatch(c, p_header, &mpush, nhdr);
        Context::cmd_barrier(c);
        TreeSerializerGpu::Args ta;
        ta.lengths = s.depths.address;
        ta.jobs = s.tsjobs.address;
        ta.entries = s.entries.address;
        ta.results = s.tsres.address;
        ta.num_jobs = plan.d.num_jobs;
        treeser.record(c, ta);
        Context::cmd_barrier(c);
      });
      run_stage(cmd, A, kStEmit, [&](VkCommandBuffer c, Slot& s) {
        const M5Push mpush = s.mpush();
        dispatch(c, p_emit, &mpush, s.a.num_cmds);
      });
      run_stage(cmd, A, kStEmitLit, [&](VkCommandBuffer c, Slot& s) {
        const M5Push mpush = s.mpush();
        dispatch(c, p_emitlit, &mpush, s.a.num_lits);
        Context::cmd_barrier(c);
      });
      run_stage(cmd, A, kStBitpack, [&](VkCommandBuffer c, Slot& s) {
        BitPackerGpu::Args ba;
        ba.entries = s.entries.address;
        ba.num_entries = s.ne;
        ba.scratch = s.bp_scratch.address;
        ba.out = s.bits.address + uint64_t(s.word_off[s.b]) * 4;
        ba.out_capacity_words = bit_words(s.len);
        ba.initial_bit_offset = 0;
        ba.status = s.status.address + uint64_t(s.b) * sizeof(BitpackStatus);
        bitpack.record(c, ba);
        Context::cmd_barrier(c);
      });
      run_stage(cmd, A, kStBlockFin, [&](VkCommandBuffer c, Slot& s) {
        M3BlockFinPush fp{s.status.address, s.states.address, s.metas.address, s.info.address,
                          s.b, s.nb, sc ? 1u : 0u, 0};
        Context::cmd_dispatch(c, p_blockfin, &fp, 1);
        Context::cmd_barrier(c);
      });
      for (Slot* s : A) rb_copy(cmd, s->tsres, 0, *s, kRbTsres, VkDeviceSize(s->plan.d.num_jobs) * sizeof(TreeSerResult));
      record_finalize(cmd, F, sc, zq);
    });
    sync();
    // Error reports of this block.
    for (Slot* s : A) {
      const auto* tr = reinterpret_cast<const TreeSerResult*>(s->rbp(kRbTsres));
      for (uint32_t j = 0; j < s->plan.d.num_jobs; ++j) {
        if (tr[j].flags & (VBR_TREESER_FLAG_ERROR | VBR_TREESER_FLAG_OVERFLOW)) {
          throw std::runtime_error("Compressor: tree serializer error in block " + std::to_string(b));
        }
      }
    }
  }
  sync();  // (a wave of empty streams only has not synced yet)
  const double gpu_wall = wr.gpu_ms;

  // ---- read back: ONE download of every stream of the wave --------------------------------------
  const auto t_dn = std::chrono::steady_clock::now();
  std::vector<VkDeviceSize> dl_off(W);
  VkDeviceSize dl_total = 0;
  for (uint32_t i = 0; i < W; ++i) {
    Slot& s = *all[i];
    const uint32_t r0 = s.rbv<uint32_t>(kRbResult);
    if (VkDeviceSize(r0) > out_bound(s.n, s.nb)) {
      throw std::runtime_error("Compressor: output size " + std::to_string(r0) +
                               " exceeds the buffer bound");
    }
    dl_off[i] = dl_total;
    dl_total += al(r0);
  }
  ensure_host(dl_h, std::max<VkDeviceSize>(dl_total, kAlign), true);
  ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    for (uint32_t i = 0; i < W; ++i) {
      const Slot& s = *all[i];
      const uint32_t r0 = s.rbv<uint32_t>(kRbResult);
      if (r0 == 0) continue;
      const VkBufferCopy r{s.out.offset, dl_h.offset + dl_off[i], r0};
      vkCmdCopyBuffer(cmd, s.out.buffer, dl_h.buffer, 1, &r);
    }
    Context::cmd_host_read_barrier(cmd);
  });
  vmaInvalidateAllocation(ctx.allocator(), dl_h.allocation, 0, VK_WHOLE_SIZE);
  for (uint32_t i = 0; i < W; ++i) {
    const Slot& s = *all[i];
    const uint32_t r0 = s.rbv<uint32_t>(kRbResult);
    const uint8_t* src = static_cast<const uint8_t*>(dl_h.mapped) + dl_off[i];
    outputs[s.idx].assign(src, src + r0);
    if (bstats) {
      bstats->download_bytes += r0;
      bstats->output_bytes += r0;
    }
  }
  const double dn_ms = ms_since(t_dn);

  // Error reports + statistics.
  for (uint32_t i = 0; i < W; ++i) {
    Slot& s = *all[i];
    Stats& st = s.st;
    if (s.nb > 0) {
      const VkDeviceSize nb = s.nb;
      const auto* cs = reinterpret_cast<const CmdEncState*>(s.rbp(kRbBlocks));
      const auto* inf = reinterpret_cast<const uint32_t*>(s.rbp(kRbBlocks + nb * sizeof(CmdEncState)));
      const auto* qc = reinterpret_cast<const Q9Counts*>(s.rbp(kRbBlocks + nb * (sizeof(CmdEncState) + 16)));
      for (uint32_t k = 0; k < s.nb; ++k) {
        if (cs[k].error_bits != 0) {
          throw std::runtime_error("Compressor: command encoder error bits " +
                                   std::to_string(cs[k].error_bits) + " in block " +
                                   std::to_string(k));
        }
        st.uncompressed_blocks += inf[4 * k + 3] != 0 ? 1u : 0u;
        st.tokens += qc[k].num_tokens;
        st.literals += qc[k].num_literals;
        st.copies += qc[k].num_copies;
      }
      // (Only the parser that ran: the other one's scan status may never have been written.)
      const uint32_t* err = reinterpret_cast<const uint32_t*>(s.rbp(kRbErr));
      const uint32_t perr = zq ? err[1] : err[0];
      if (perr != 0 || err[2] != 0 || err[3] != 0) {
        throw std::runtime_error("Compressor: GPU scan look-back failure (parser " +
                                 std::to_string(perr) + " enc " + std::to_string(err[2]) +
                                 " m5 " + std::to_string(err[3]) + ")");
      }
    }
    st.upload_ms = up_ms;
    st.gpu_ms = gpu_wall;
    st.download_ms = dn_ms;
    st.submissions = wr.submissions;
    for (uint32_t k = 0; k < kNumStages; ++k) st.stage_ms[k] = wr.stage_ms[k];
    st.total_ms = ms_since(t_wave);
    if (stream_stats) (*stream_stats)[s.idx] = st;
  }
  last_slot = W - 1;
  if (bstats) {
    BatchStats::Wave wv;
    wv.streams = W;
    for (Slot* s : all) {
      wv.max_n = std::max(wv.max_n, s->n);
      wv.bytes += s->n;
      if (s->nb > 1) ++bstats->multi_block_streams;
    }
    wv.blocks = max_nb;
    wv.submissions = wr.submissions;
    wv.round_trips = uint32_t(ctx.sync_stats().waits - waits0);
    wv.wall_ms = ms_since(t_wave);
    wv.max_submit_ms = wr.max_submit_ms;
    wv.dp_tiles = wr.round_tiles;
    wv.dp_tt = wr.round_tt;
    bstats->wave.push_back(wv);
    bstats->dp_submissions += wr.dp_submissions;
    bstats->dp_tt_submissions += wr.dp_tt_submissions;
    bstats->dp_tiles += wr.dp_tiles;
    bstats->dp_tt_tiles += wr.dp_tt_tiles;
    ++bstats->waves;
    bstats->max_wave = std::max(bstats->max_wave, W);
    bstats->streams += W;
    bstats->input_bytes += wv.bytes;
    bstats->upload_ms += up_ms;
    bstats->download_ms += dn_ms;
    bstats->gpu_ms += gpu_wall;
    bstats->max_submit_ms = std::max(bstats->max_submit_ms, wr.max_submit_ms);
    bstats->submissions += wr.submissions;
    bstats->queue_waits += wr.queue_waits;
    bstats->round_trips += uint32_t(ctx.sync_stats().waits - waits0);
    for (uint32_t k = 0; k < kNumStages; ++k) bstats->stage_ms[k] += wr.stage_ms[k];
  }
  rb_slots.clear();
}

// ---- batch driver ---------------------------------------------------------------------------------

namespace {
void check_options(const Compressor::Options& o) {
  if (o.quality < 9 || o.quality > 11) {
    throw std::invalid_argument("Compressor: quality must be 9, 10 or 11");
  }
  if (o.lgwin < 10 || o.lgwin > 24) throw std::invalid_argument("Compressor: lgwin must be 10..24");
  if (o.block_size < 4096 || o.block_size > (1u << 24) || o.block_size % 4096 != 0) {
    throw std::invalid_argument("Compressor: block_size must be a multiple of 4096 in [4096, 2^24]");
  }
}
}  // namespace

std::vector<std::vector<uint8_t>> Compressor::compress_batch(
    std::span<const std::span<const uint8_t>> inputs, const Options& o, BatchStats* stats) {
  const auto t0 = std::chrono::steady_clock::now();
  check_options(o);
  for (const auto& in : inputs) {
    if (in.size() > kMaxInput) throw std::invalid_argument("Compressor: input too large");
  }
  Impl& m = *impl_;
  if (stats) {
    *stats = BatchStats{};
    stats->stream.assign(inputs.size(), Stats{});
  }
  m.prepare_variant(o);
  if (o.zopfli_counters && o.quality >= 10) m.zp.reset_counters();
  if (o.zopfli_prof && o.quality >= 10) m.zp.reset_prof();
  std::vector<std::vector<uint8_t>> out(inputs.size());
  // Size-sorted order; single-meta-block streams first, then multi-block ones (their own waves).
  std::vector<uint32_t> order(inputs.size());
  for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
  auto multi = [&](uint32_t i) { return blocks_of(uint32_t(inputs[i].size()), o) > 1; };
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    const bool ma = multi(a), mb = multi(b);
    if (ma != mb) return !ma;
    return inputs[a].size() < inputs[b].size();
  });
  const uint32_t want = o.wave_size != 0 ? o.wave_size : kDefaultWave;
  // Auto W (wave_size 0 with zopfli_dp_tt selectable): size-sorted streams while their DP tiles
  // per meta-block round stay within kTtTilesInFlight (<= kMaxAutoWave streams, at least one).
  const bool autow = m.auto_wave(o);
  size_t i = 0;
  while (i < order.size()) {
    // W from the footprint of the largest stream the wave could contain (sorted ascending).
    size_t j = i;
    if (autow) {
      // multi-meta-block streams: beyond kDefaultWave streams only while the wave's inputs stay
      // within kMultiWaveBytes (their slots hold the whole input: 12 Silesia files at 4 KiB tiles
      // would need ~20 GiB). DP tiles of 2 KiB (512 per 1 MiB meta-block) never ask for more.
      const bool mi = multi(order[i]);
      uint64_t tiles = Impl::round_tiles_of(uint32_t(inputs[order[i]].size()), o);
      uint64_t bytes = inputs[order[i]].size();
      while (j + 1 < order.size() && j + 1 < i + kMaxAutoWave && multi(order[j + 1]) == mi) {
        const uint32_t t = Impl::round_tiles_of(uint32_t(inputs[order[j + 1]].size()), o);
        if (tiles + t > Impl::tt_inflight(o)) break;
        const uint64_t b = inputs[order[j + 1]].size();
        if (mi && j + 1 >= i + kDefaultWave && bytes + b > kMultiWaveBytes) break;
        tiles += t;
        bytes += b;
        ++j;
      }
    } else {
      while (j + 1 < order.size() && j + 1 < i + want && multi(order[j + 1]) == multi(order[i])) ++j;
    }
    const SlotSize zmax = size_for(uint32_t(inputs[order[j]].size()), o);
    const uint32_t W = std::min<uint32_t>(m.pick_wave(zmax, uint32_t(j - i + 1), o), uint32_t(j - i + 1));
    std::vector<Impl::Item> items;
    for (size_t k = i; k < i + W; ++k) items.push_back(Impl::Item{order[k], inputs[order[k]]});
    m.run_wave(items, o, out, stats ? &stats->stream : nullptr, stats);
    i += W;
  }
  if (o.zopfli_counters && o.quality >= 10) {
    static_assert(kZcNum == 16);
    uint64_t c[kZcNum] = {};
    m.zp.read_counters(c);
    if (stats) {
      for (uint32_t k = 0; k < kZcNum; ++k) stats->zp_counters[k] = c[k];
    }
  }
  if (o.zopfli_prof && o.quality >= 10) {
    static_assert(ZopfliParser::kZpProfWords == sizeof(BatchStats::zp_prof) / 8);
    if (stats) {
      m.zp.read_prof(stats->zp_prof);
    } else {
      m.zp.reset_prof();
    }
  }
  if (stats) stats->total_ms = ms_since(t0);
  return out;
}

uint32_t Compressor::reserve(uint32_t max_n, const Options& o, uint32_t wave) {
  check_options(o);
  Impl& m = *impl_;
  const uint32_t want = wave != 0 ? wave
                       : o.wave_size != 0 ? o.wave_size
                       : m.auto_wave(o) ? m.auto_wave_for(max_n, o)
                                        : kDefaultWave;
  const SlotSize z = size_for(max_n, o);
  const uint32_t W = m.pick_wave(z, want, o);
  m.prepare(W, z, o);
  if (m.tt_lanes(o) != 0) {
    // the zopfli_dp_tt pipeline and scratch of a round of W streams of max_n (if selected)
    m.prepare_variant(o);
    (void)m.dp_plan(std::vector<uint32_t>(W, Impl::round_tiles_of(max_n, o)), o);
  }
  return W;
}

std::vector<uint8_t> Compressor::compress(std::span<const uint8_t> input, const Options& opts,
                                          Stats* stats) {
  const std::span<const uint8_t> one[1] = {input};
  BatchStats bs;
  auto r = compress_batch(one, opts, stats ? &bs : nullptr);
  if (stats) {
    *stats = bs.stream[0];
    stats->total_ms = bs.total_ms;
  }
  return std::move(r[0]);
}

Compressor::Compressor(Context& ctx) : impl_(std::make_unique<Impl>(ctx)) {}
Compressor::~Compressor() = default;

std::vector<std::pair<std::string, uint64_t>> Compressor::memory_report() const {
  std::vector<std::pair<std::string, uint64_t>> r;
  const Impl& m = *impl_;
  r.emplace_back("Compressor.ctx_lut", m.ctx_lut.size);
  r.emplace_back("Compressor.blen_tab", m.blen_tab.size);
  r.emplace_back("Compressor.wave_in", m.wave_in.size);
  r.emplace_back("Compressor.wave_out", m.wave_out.size);
  r.emplace_back("Compressor.host_staging", m.up_h.size);
  r.emplace_back("Compressor.host_download", m.dl_h.size);
  for (size_t i = 0; i < m.slots.size(); ++i) {
    const Impl::Slot& s = *m.slots[i];
    const std::string p = "Slot" + std::to_string(i) + ".";
    for (const auto& [name, b] : s.owned) r.emplace_back(p + name, b->size);
    for (const auto& [name, b] : s.views) r.emplace_back(p + name + " (alias)", 0);
    const char* jn[3] = {"split_lit.", "split_cmd.", "split_dist."};
    for (int k = 0; k < 3; ++k) {
      if (s.jobs[k]) s.jobs[k]->memory_report(r, p + jn[k]);
    }
  }
  m.mf.memory_report(r, "MatchFinder.");
  m.dm.memory_report(r, "DictMatcher.");
  m.splitter.memory_report(r, "BlockSplitter.");
  if (m.parser) m.parser->memory_report(r, "Q9Parser(shared).");
  m.zp.memory_report(r, "ZopfliParser.");
  r.emplace_back("CmdEncoder.scan_status", m.enc.device_bytes());
  r.emplace_back("GpuScan(m5).status", m.scan.device_bytes());
  return r;
}

void Compressor::last_parse_output(std::vector<uint8_t>& tokens, std::vector<uint8_t>& lits) const {
  const Impl& m = *impl_;
  tokens.clear();
  lits.clear();
  if (m.last_slot >= m.slots.size()) return;
  const Impl::Slot& s = *m.slots[m.last_slot];
  if (s.nb == 0) return;
  Q9Counts qc{};
  m.ctx.download(s.qcounts, &qc, sizeof(qc), VkDeviceSize(s.nb - 1) * sizeof(Q9Counts));
  tokens.resize(size_t(qc.num_tokens) * sizeof(BrotliToken));
  lits.resize(qc.num_literals);
  if (!tokens.empty()) m.ctx.download(s.tokens, tokens.data(), tokens.size());
  if (!lits.empty()) m.ctx.download(s.lits, lits.data(), lits.size());
}

// --- CPU index reader --------------------------------------------------------------------------

namespace {
struct BitReader {
  std::span<const uint8_t> d;
  uint64_t pos = 0;
  bool ok = true;
  uint32_t get(uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; ++i, ++pos) {
      if ((pos >> 3) >= d.size()) {
        ok = false;
        return 0;
      }
      v |= uint32_t((d[pos >> 3] >> (pos & 7)) & 1u) << i;
    }
    return v;
  }
};
uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
}  // namespace

std::optional<BlockIndex> read_block_index(std::span<const uint8_t> br) {
  BitReader r{br};
  uint32_t lgwin = 16;
  if (r.get(1)) {
    const uint32_t a = r.get(3);
    if (a != 0) {
      lgwin = 17 + a;
    } else {
      const uint32_t m = r.get(3);
      if (m == 1) return std::nullopt;  // large window: not produced by vbr::Compressor
      lgwin = m == 0 ? 17 : 8 + m;
    }
  }
  if (r.get(1) != 0) return std::nullopt;  // ISLAST
  if (r.get(2) != 3) return std::nullopt;  // not a metadata block
  if (r.get(1) != 0) return std::nullopt;  // reserved
  const uint32_t nbytes = r.get(2);
  if (nbytes == 0) return std::nullopt;
  const uint32_t len = r.get(8 * nbytes) + 1;
  if (!r.ok) return std::nullopt;
  const uint64_t start = (r.pos + 7) / 8;
  if (start + len > br.size() || len < sizeof(VbrIndexHeader)) return std::nullopt;
  const uint8_t* p = br.data() + start;
  BlockIndex idx;
  idx.header = {le32(p), le32(p + 4), le32(p + 8), le32(p + 12)};
  const bool v2 = idx.header.version == VBR_INDEX_VERSION;
  const uint64_t per_block = sizeof(VbrIndexEntry) + (v2 ? 4u : 0u);
  if (idx.header.magic != VBR_INDEX_MAGIC ||
      (!v2 && idx.header.version != VBR_INDEX_VERSION_1) || idx.header.lgwin != lgwin ||
      uint64_t(len) != sizeof(VbrIndexHeader) + uint64_t(idx.header.count) * per_block) {
    return std::nullopt;
  }
  idx.entries.resize(idx.header.count);
  idx.prev.assign(idx.header.count, 0);
  for (uint32_t k = 0; k < idx.header.count; ++k) {
    const uint8_t* e = p + 16 + 16 * size_t(k);
    idx.entries[k] = {le32(e), le32(e + 4), le32(e + 8), le32(e + 12)};
    if (v2) idx.prev[k] = le32(p + 16 + 16 * size_t(idx.header.count) + 4 * size_t(k));
  }
  return idx;
}

}  // namespace vbr
