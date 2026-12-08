// wave_probe — Milestone 7 Phase 0 spike (measurement only, no production code path).
//
// Question: how much does GPU time per MB drop when W independent json-batch streams run in the
// SAME submission, stage-major (stage s dispatched for all W streams back to back with no barrier
// between independent streams, one barrier, then stage s + 1)?
//
// Method
//   * Inputs: the bench_compress json-batch profile: match-v4 (evenly spaced sample, default 500)
//     + match-v5 (all) pairs from the match data dir (READ-ONLY), packed as JSON.stringify({s,t}),
//     packed size in [150, 800] KiB, sorted by size. For each W a deterministic sample of
//     ceil(min_streams / W) * W streams evenly spaced over that sorted list; waves = W consecutive
//     streams of the sample.
//   * Per stream the q10 / q11 phase-A work of vbr::Compressor::compress() for a single meta-block
//     (block 0, bs = 0, len = n; every json-batch stream is < 1 MiB = one meta-block), using the
//     components directly, one instance per wave slot (MatchFinder, ZopfliParser, buffers), a
//     shared DictMatcher (read-only tables) and a shared Q9Parser (cost calibration only):
//       index        MatchFinder::record_index
//       candidates   MatchFinder::record_candidates (R = 512 / 2048, K = 8)
//       long matches zp_lkeys + RadixSortGpu + zp_lmatch (duplicate of Compressor::Impl::
//                    record_long_matches; zp_lmatch merges into the candidate list)
//       dictionary   DictMatcher::record
//       [calibration score + q9 parse + zp_tokhist + zp_calcosts: per stream, NOT batched, its own
//                    submissions, outside the stage timings (shared Q9Parser)]
//       dp           ZopfliParser::record_dp, pass 1 (+ pass 2 at q11)
//       finish1/costs q11 only: pass-1 record_finish (histograms) + record_costs
//       finish       record_finish + zp_merge
//   * Stage-major recording without touching the components: the component record_* calls are
//     CAPTURED into a per-stream tape by temporarily pointing volk's global vkCmd* function
//     pointers at capture stubs (a barrier closes a step), then REPLAYED into the real command
//     buffer: step k of every stream back to back, one barrier, step k + 1 (so internal
//     dependencies of a component are kept, independent streams never wait for each other).
//   * One GPU timestamp pair per stage-submission (= per stage per wave, or per stage per group
//     of the wave when a stage is split into several submissions to keep each submission short:
//     --group-mib for index / candidates / long matches / dictionary / finish, --dp-tiles and
//     --dp-chunk for the DP). ms/MB = sum of stage GPU ms / input MB (10^6 bytes).
//   * Correctness guard: every stream's ZopfliParser + zp_merge output (tokens [0, num_tokens),
//     literals, counts) hashed and compared with vbr::Compressor::compress() of the same stream
//     (Compressor::last_parse_output) and across W.
//   * --memreport: Compressor::memory_report() for the p50 / p95 (and max) json-batch stream at
//     q10 / q11 (fresh compressor per stream), and Wmax = floor((budget - fixed) / per-stream).
//
// Run only through scripts/res_run.sh (--lvp first, then --gpu).
#include "compressor.h"
#include "dict_matcher.h"
#include "gpu_scan.h"
#include "match_finder.h"
#include "q9_parser.h"
#include "rfc7932_tables.h"
#include "vbr_parse_abi.h"
#include "vbr_shared.h"
#include "vbr_zopfli_abi.h"
#include "vk_context.h"
#include "zopfli_parser.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace vbr;

namespace {

// ---- push-constant mirrors (copied from compressor.cpp) -------------------------------------
struct M3ScorePush {
  uint64_t cands, counts, dcands, best_score, best_len, best_key;
  uint32_t n, K, back_base, abs_base, window, flags;
};
static_assert(sizeof(M3ScorePush) == 72);
struct ZpLKeysPush {
  uint64_t data, keys, vals;
  uint32_t base, m, n, pad;
};
static_assert(sizeof(ZpLKeysPush) == 40);
struct ZpLMatchPush {
  uint64_t data, keys, vals, cands;
  uint32_t m, n, begin, end, window, max_len, R, K;
  uint64_t cover;  // 0: no MatchFinder coverage skip
};
static_assert(sizeof(ZpLMatchPush) == 72);
struct ZpTokHistPush {
  uint64_t tokens, lits, counts, hist;
  uint32_t window, abs_base, region_tiles, pad;
};
static_assert(sizeof(ZpTokHistPush) == 48);
struct ZpCalCostsPush {
  uint64_t hist, costs;
  uint32_t regions;
  float mix;
};
static_assert(sizeof(ZpCalCostsPush) == 24);
struct ZpMergePush {
  uint64_t tokens, counts;
};
static_assert(sizeof(ZpMergePush) == 16);

// Compressor constants (compressor.cpp) for a <= 1 MiB single meta-block, lgwin 22.
constexpr uint32_t kK = 8;             // k_for(blk <= 4 MiB)
constexpr uint32_t kRZopfli = 512;     // q10 match-finder R
constexpr uint32_t kRQ11 = 2048;       // q11
constexpr uint32_t kLongR = 1024;
constexpr uint32_t kMaxMatchLen = 16384;
constexpr uint32_t kDpTilesPerSubmit = 128;  // Compressor's DP tiles per submission
constexpr float kCalibrateMix = 0.5f;

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// ---- command tapes ----------------------------------------------------------------------------
struct TapeCmd {
  enum Kind : uint8_t { Bind, Push, Dispatch, Fill } kind;
  VkPipeline pipe = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkShaderStageFlags stages = 0;
  uint32_t off = 0, size = 0;
  uint8_t pc[128] = {};
  uint32_t g[3] = {};
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceSize foff = 0, fsize = 0;
  uint32_t fdata = 0;
};
struct Tape {
  std::vector<std::vector<TapeCmd>> steps{1};
  void barrier() { steps.emplace_back(); }
  std::vector<TapeCmd>& cur() { return steps.back(); }
};

Tape* g_tape = nullptr;

VKAPI_ATTR void VKAPI_CALL cap_bind(VkCommandBuffer, VkPipelineBindPoint, VkPipeline p) {
  TapeCmd c{};
  c.kind = TapeCmd::Bind;
  c.pipe = p;
  g_tape->cur().push_back(c);
}
VKAPI_ATTR void VKAPI_CALL cap_push(VkCommandBuffer, VkPipelineLayout l, VkShaderStageFlags s,
                                    uint32_t off, uint32_t size, const void* data) {
  if (off + size > 128) std::abort();
  TapeCmd c{};
  c.kind = TapeCmd::Push;
  c.layout = l;
  c.stages = s;
  c.off = off;
  c.size = size;
  std::memcpy(c.pc + off, data, size);
  g_tape->cur().push_back(c);
}
VKAPI_ATTR void VKAPI_CALL cap_dispatch(VkCommandBuffer, uint32_t x, uint32_t y, uint32_t z) {
  TapeCmd c{};
  c.kind = TapeCmd::Dispatch;
  c.g[0] = x;
  c.g[1] = y;
  c.g[2] = z;
  g_tape->cur().push_back(c);
}
VKAPI_ATTR void VKAPI_CALL cap_fill(VkCommandBuffer, VkBuffer b, VkDeviceSize off, VkDeviceSize size,
                                    uint32_t data) {
  TapeCmd c{};
  c.kind = TapeCmd::Fill;
  c.buf = b;
  c.foff = off;
  c.fsize = size;
  c.fdata = data;
  g_tape->cur().push_back(c);
}
VKAPI_ATTR void VKAPI_CALL cap_barrier2(VkCommandBuffer, const VkDependencyInfo*) {
  g_tape->barrier();
}
[[noreturn]] void cap_trap(const char* what) {
  std::fprintf(stderr, "wave_probe: unexpected %s while capturing a tape\n", what);
  std::abort();
}
VKAPI_ATTR void VKAPI_CALL trap_copy(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) {
  cap_trap("vkCmdCopyBuffer");
}
VKAPI_ATTR void VKAPI_CALL trap_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize) {
  cap_trap("vkCmdDispatchIndirect");
}
VKAPI_ATTR void VKAPI_CALL trap_barrier1(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
                                         VkDependencyFlags, uint32_t, const VkMemoryBarrier*,
                                         uint32_t, const VkBufferMemoryBarrier*, uint32_t,
                                         const VkImageMemoryBarrier*) {
  cap_trap("vkCmdPipelineBarrier");
}
VKAPI_ATTR void VKAPI_CALL trap_ts2(VkCommandBuffer, VkPipelineStageFlags2, VkQueryPool, uint32_t) {
  cap_trap("vkCmdWriteTimestamp2");
}
VKAPI_ATTR void VKAPI_CALL trap_reset(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {
  cap_trap("vkCmdResetQueryPool");
}
VKAPI_ATTR void VKAPI_CALL trap_update(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) {
  cap_trap("vkCmdUpdateBuffer");
}

// Points volk's global vkCmd* pointers at the capture stubs for the scope's lifetime.
class Capture {
 public:
  explicit Capture(Tape& t) {
    g_tape = &t;
    s_bind = vkCmdBindPipeline;
    s_push = vkCmdPushConstants;
    s_disp = vkCmdDispatch;
    s_fill = vkCmdFillBuffer;
    s_bar2 = vkCmdPipelineBarrier2;
    s_copy = vkCmdCopyBuffer;
    s_ind = vkCmdDispatchIndirect;
    s_bar1 = vkCmdPipelineBarrier;
    s_ts2 = vkCmdWriteTimestamp2;
    s_reset = vkCmdResetQueryPool;
    s_upd = vkCmdUpdateBuffer;
    vkCmdBindPipeline = cap_bind;
    vkCmdPushConstants = cap_push;
    vkCmdDispatch = cap_dispatch;
    vkCmdFillBuffer = cap_fill;
    vkCmdPipelineBarrier2 = cap_barrier2;
    vkCmdCopyBuffer = trap_copy;
    vkCmdDispatchIndirect = trap_indirect;
    vkCmdPipelineBarrier = trap_barrier1;
    vkCmdWriteTimestamp2 = trap_ts2;
    vkCmdResetQueryPool = trap_reset;
    vkCmdUpdateBuffer = trap_update;
  }
  ~Capture() {
    vkCmdBindPipeline = s_bind;
    vkCmdPushConstants = s_push;
    vkCmdDispatch = s_disp;
    vkCmdFillBuffer = s_fill;
    vkCmdPipelineBarrier2 = s_bar2;
    vkCmdCopyBuffer = s_copy;
    vkCmdDispatchIndirect = s_ind;
    vkCmdPipelineBarrier = s_bar1;
    vkCmdWriteTimestamp2 = s_ts2;
    vkCmdResetQueryPool = s_reset;
    vkCmdUpdateBuffer = s_upd;
    g_tape = nullptr;
  }
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  static VkCommandBuffer dummy() { return reinterpret_cast<VkCommandBuffer>(uintptr_t(0xC0FFEE0)); }

 private:
  PFN_vkCmdBindPipeline s_bind;
  PFN_vkCmdPushConstants s_push;
  PFN_vkCmdDispatch s_disp;
  PFN_vkCmdFillBuffer s_fill;
  PFN_vkCmdPipelineBarrier2 s_bar2;
  PFN_vkCmdCopyBuffer s_copy;
  PFN_vkCmdDispatchIndirect s_ind;
  PFN_vkCmdPipelineBarrier s_bar1;
  PFN_vkCmdWriteTimestamp2 s_ts2;
  PFN_vkCmdResetQueryPool s_reset;
  PFN_vkCmdUpdateBuffer s_upd;
};

template <class F>
Tape capture(F&& f) {
  Tape t;
  {
    Capture c(t);
    f(Capture::dummy());
  }
  while (t.steps.size() > 1 && t.steps.back().empty()) t.steps.pop_back();  // trailing barrier
  return t;
}

// Replays the tapes stage-major: step k of every tape, one barrier, step k + 1; ends with a
// barrier. Returns the number of barriers recorded.
uint32_t replay(VkCommandBuffer cmd, const std::vector<const Tape*>& tapes) {
  size_t steps = 0;
  for (const Tape* t : tapes) steps = std::max(steps, t->steps.size());
  for (size_t k = 0; k < steps; ++k) {
    for (const Tape* t : tapes) {
      if (k >= t->steps.size()) continue;
      for (const TapeCmd& c : t->steps[k]) {
        switch (c.kind) {
          case TapeCmd::Bind: vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe); break;
          case TapeCmd::Push: vkCmdPushConstants(cmd, c.layout, c.stages, c.off, c.size, c.pc + c.off); break;
          case TapeCmd::Dispatch: vkCmdDispatch(cmd, c.g[0], c.g[1], c.g[2]); break;
          case TapeCmd::Fill: vkCmdFillBuffer(cmd, c.buf, c.foff, c.fsize, c.fdata); break;
        }
      }
    }
    Context::cmd_barrier(cmd);
  }
  return uint32_t(steps);
}

// ---- json-batch corpus (same construction as bench_compress, read-only) -----------------------
void json_quote(std::vector<uint8_t>& out, const std::vector<uint8_t>& s) {
  static const char hex[] = "0123456789abcdef";
  out.push_back('"');
  for (const uint8_t c : s) {
    char e = 0;
    switch (c) {
      case '"': e = '"'; break;
      case '\\': e = '\\'; break;
      case 0x08: e = 'b'; break;
      case 0x0C: e = 'f'; break;
      case 0x0A: e = 'n'; break;
      case 0x0D: e = 'r'; break;
      case 0x09: e = 't'; break;
      default: break;
    }
    if (e) {
      out.push_back('\\');
      out.push_back(uint8_t(e));
    } else if (c < 0x20) {
      const uint8_t u[6] = {'\\', 'u', '0', '0', uint8_t(hex[c >> 4]), uint8_t(hex[c & 15])};
      out.insert(out.end(), u, u + 6);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
}
std::vector<uint8_t> pack_match(const std::vector<uint8_t>& s, const std::vector<uint8_t>& t) {
  std::vector<uint8_t> out;
  out.reserve(s.size() + t.size() + (s.size() + t.size()) / 4 + 16);
  static const char a[] = "{\"s\":", b[] = ",\"t\":";
  out.insert(out.end(), a, a + 5);
  json_quote(out, s);
  out.insert(out.end(), b, b + 5);
  json_quote(out, t);
  out.push_back('}');
  return out;
}
std::vector<uint8_t> read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> v(size_t(std::max<std::streamoff>(n, 0)));
  if (n > 0 && !f.read(reinterpret_cast<char*>(v.data()), n)) throw std::runtime_error("read " + p.string());
  return v;
}

struct Stream {
  std::string name;
  std::vector<uint8_t> data;
};

// bench_compress scan_match + json-batch filter: match-v4 / match-v5 pairs in numeric mid order,
// evenly spaced samples per version, packed size in [lo, hi]; sorted by packed size (stable).
std::vector<Stream> load_json_batch(const std::string& dir, size_t sample4, size_t sample5,
                                    uint64_t lo, uint64_t hi) {
  const fs::path md = fs::path(dir) / "match", td = fs::path(dir) / "match-timeline";
  struct Pair {
    std::string mid;
    fs::path m, t;
  };
  std::vector<Pair> pairs;
  for (const auto& e : fs::directory_iterator(md)) {
    if (!e.is_regular_file() || e.path().extension() != ".json") continue;
    const fs::path t = td / e.path().filename();
    std::error_code ec;
    if (!fs::is_regular_file(t, ec)) continue;
    pairs.push_back({e.path().stem().string(), e.path(), t});
  }
  std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
    if (a.mid.size() != b.mid.size()) return a.mid.size() < b.mid.size();
    return a.mid < b.mid;
  });
  std::vector<Pair> p4, p5;
  for (Pair& p : pairs) {
    char head[11] = {};
    std::ifstream f(p.m, std::ios::binary);
    f.read(head, sizeof(head));
    const bool v5 = f.gcount() == 11 && std::memcmp(head, "{\"metadata\"", 11) == 0;
    (v5 ? p5 : p4).push_back(std::move(p));
  }
  std::vector<Stream> out;
  auto take = [&](std::vector<Pair>& src, size_t sample, const char* tag) {
    const size_t n = src.size();
    const size_t k = sample > 0 ? std::min(sample, n) : n;
    for (size_t i = 0; i < k; ++i) {
      const Pair& p = src[sample > 0 ? size_t(uint64_t(i) * n / k) : i];
      std::vector<uint8_t> s = pack_match(read_file(p.m), read_file(p.t));
      if (s.size() < lo || s.size() > hi) continue;
      out.push_back({std::string(tag) + "/" + p.mid, std::move(s)});
    }
  };
  take(p4, sample4, "v4");
  take(p5, sample5, "v5");
  std::stable_sort(out.begin(), out.end(),
                   [](const Stream& a, const Stream& b) { return a.data.size() < b.data.size(); });
  return out;
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}
uint64_t parse_hash(const std::vector<uint8_t>& tokens, const std::vector<uint8_t>& lits) {
  uint64_t h = 0xcbf29ce484222325ull;
  const uint64_t nt = tokens.size() / 16, nl = lits.size();
  h = fnv(h, &nt, 8);
  h = fnv(h, &nl, 8);
  h = fnv(h, tokens.data(), tokens.size());
  return fnv(h, lits.data(), lits.size());
}

// ---- options ------------------------------------------------------------------------------------
struct Opts {
  std::vector<int> qualities{10, 11};
  std::vector<int> ws{1, 4, 8, 16, 0};  // 0 = Wmax
  size_t min_streams = 64;
  std::string match_dir = "tests/vectors/match";
  size_t sample4 = 500, sample5 = 240;
  uint64_t lo = 150 * 1024, hi = 800 * 1024;
  double group_mib = 2.0;     // non-DP stage submissions: <= this many input MiB (>= 1 stream)
  uint32_t dp_tiles = 512;    // DP submissions: <= this many tiles in total ...
  uint32_t dp_chunk = kDpTilesPerSubmit;  // ... and <= this many per stream
  bool sweep = true, memreport = true, ref = true, validation = false;
  double abort_ms = 300.0;    // stop if a single submission exceeds this (GPU safety)
  int wmax_override = 0;
  size_t first_streams = 0;   // > 0: use only the first N (smallest) streams (lavapipe runs)
  bool extra = false;         // lgwin 22 vs file-sized lgwin check + candidate fill statistics
};

std::vector<int> int_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ',')) v.push_back(x == "max" ? 0 : std::stoi(x));
  return v;
}

// ---- GPU timer ----------------------------------------------------------------------------------
class Timer {
 public:
  explicit Timer(Context& ctx) : dev_(ctx.device()) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
    period_ns_ = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = 2;
    if (vkCreateQueryPool(dev_, &ci, nullptr, &pool_) != VK_SUCCESS) throw std::runtime_error("query pool");
  }
  ~Timer() { vkDestroyQueryPool(dev_, pool_, nullptr); }
  void begin(VkCommandBuffer cmd) {
    vkCmdResetQueryPool(cmd, pool_, 0, 2);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, 0);
  }
  void end(VkCommandBuffer cmd) { vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, 1); }
  double ms() {
    uint64_t t[2] = {};
    vkGetQueryPoolResults(dev_, pool_, 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT);
    return double(t[1] - t[0]) * double(period_ns_) * 1e-6;
  }

 private:
  VkDevice dev_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  float period_ns_ = 1.0f;
};

// ---- per-slot resources ----------------------------------------------------------------------
struct Slot {
  std::unique_ptr<MatchFinder> mf;
  std::unique_ptr<ZopfliParser> zp;
  Buffer input, cands, ccounts, dcands, tokens, lits, qc, lk_a, lv_a, lk_b, lv_b, lscr;
};

enum StageId { kIndex, kCands, kLong, kDict, kDp, kFinish1, kCosts, kFinish, kNumStageIds };

struct WRes {
  int W = 0;
  size_t streams = 0, waves = 0;
  uint64_t bytes = 0;
  double stage_ms[kNumStageIds] = {};
  double calib_ms = 0;   // GPU ms of the unbatched per-stream calibration
  double wall_ms = 0;    // sum over waves of the timed-stage submissions' wall time
  double max_sub_ms = 0; // longest single submission (GPU)
  uint32_t submissions = 0;
  uint32_t mismatches = 0, compared = 0;
};

class Probe {
 public:
  Probe(Context& ctx, const Opts& o) : ctx_(ctx), o_(o), tables_(build_static_tables()), dm_(ctx, tables_), timer_(ctx) {
    auto mk = [&](const char* name, uint32_t bytes) { return ctx.create_compute_pipeline(shader_path(name), bytes); };
    p_score_ = mk("m3_score.spv", sizeof(M3ScorePush));
    p_lkeys_ = mk("zp_lkeys.spv", sizeof(ZpLKeysPush));
    p_lmatch_ = mk("zp_lmatch.spv", sizeof(ZpLMatchPush));
    p_zmerge_ = mk("zp_merge.spv", sizeof(ZpMergePush));
    p_tokhist_ = mk("zp_tokhist.spv", sizeof(ZpTokHistPush));
    p_calcosts_ = mk("zp_calcosts.spv", sizeof(ZpCalCostsPush));
  }
  ~Probe() {
    free_slots();
    for (Pipeline* p : {&p_score_, &p_lkeys_, &p_lmatch_, &p_zmerge_, &p_tokhist_, &p_calcosts_}) ctx_.destroy_pipeline(*p);
  }

  void free_slots() {
    for (Slot& s : slots_) {
      for (Buffer* b : {&s.input, &s.cands, &s.ccounts, &s.dcands, &s.tokens, &s.lits, &s.qc, &s.lk_a,
                        &s.lv_a, &s.lk_b, &s.lv_b, &s.lscr}) {
        ctx_.destroy_buffer(*b);
      }
    }
    slots_.clear();
    q9_.reset();
  }

  // W slots sized for inputs of up to max_n bytes (the wave's worst case).
  void alloc_slots(uint32_t W, uint32_t max_n) {
    free_slots();
    const VkDeviceSize n = max_n;
    const uint32_t cap = std::max(q9_token_cap(max_n), ZopfliParser::token_cap(max_n));
    auto r256 = [](VkDeviceSize b) { return std::max<VkDeviceSize>((b + 255) & ~VkDeviceSize(255), 256); };
    slots_.resize(W);
    for (Slot& s : slots_) {
      s.mf = std::make_unique<MatchFinder>(ctx_);
      s.mf->reserve(max_n);
      s.zp = std::make_unique<ZopfliParser>(ctx_, max_n);
      s.input = ctx_.create_device_buffer(r256(n + 64));
      s.cands = ctx_.create_device_buffer(r256(n * kK * 8 + 16));
      s.ccounts = ctx_.create_device_buffer(r256(n + 16));
      s.dcands = ctx_.create_device_buffer(r256(n * 8 + 16));
      s.tokens = ctx_.create_device_buffer(r256(VkDeviceSize(cap) * sizeof(BrotliToken)));
      s.lits = ctx_.create_device_buffer(r256(n + 16));
      s.qc = ctx_.create_device_buffer(256);
      s.lk_a = ctx_.create_device_buffer(r256(n * 4));
      s.lv_a = ctx_.create_device_buffer(r256(n * 4));
      s.lk_b = ctx_.create_device_buffer(r256(n * 4));
      s.lv_b = ctx_.create_device_buffer(r256(n * 4));
      s.lscr = ctx_.create_device_buffer(r256(RadixSortGpu::scratch_bytes(max_n)));
    }
    q9_ = std::make_unique<Q9Parser>(ctx_, max_n);
  }

  // One timed submission of pre-captured tapes.
  double run_timed(const std::vector<const Tape*>& tapes, WRes& r) {
    ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
      timer_.begin(cmd);
      replay(cmd, tapes);
      timer_.end(cmd);
    });
    const double ms = timer_.ms();
    ++r.submissions;
    r.max_sub_ms = std::max(r.max_sub_ms, ms);
    if (ms > o_.abort_ms) {
      throw std::runtime_error("submission took " + std::to_string(ms) + " ms (> --abort-ms): stopping GPU work");
    }
    return ms;
  }

  // Runs one wave (streams[i] in slot i) at quality q; adds into r; returns per-stream hashes.
  std::vector<uint64_t> run_wave(const std::vector<const Stream*>& ws, int q, WRes& r) {
    const uint32_t W = uint32_t(ws.size());
    const uint32_t window = (1u << 22) - 16u;
    const uint32_t region_tiles = VBR_ZP_DEFAULT_REGION_TILES;
    MatchFindParams mp;
    mp.window = window;
    mp.max_len = kMaxMatchLen;
    mp.R = q >= 11 ? kRQ11 : kRZopfli;
    mp.K = kK;
    mp.min_len = 4;
    std::vector<uint32_t> n(W);
    for (uint32_t i = 0; i < W; ++i) {
      n[i] = uint32_t(ws[i]->data.size());
      std::vector<uint8_t> padded(size_t(n[i]) + 64, 0);
      std::memcpy(padded.data(), ws[i]->data.data(), n[i]);
      ctx_.upload(slots_[i].input, padded.data(), padded.size());
      r.bytes += n[i];
    }
    // Stream groups for the non-DP stages: consecutive, <= group_mib input each (>= 1 stream).
    std::vector<std::pair<uint32_t, uint32_t>> groups;
    {
      const uint64_t cap = uint64_t(o_.group_mib * 1048576.0);
      uint32_t b = 0;
      uint64_t acc = 0;
      for (uint32_t i = 0; i < W; ++i) {
        if (i > b && acc + n[i] > cap) {
          groups.push_back({b, i});
          b = i;
          acc = 0;
        }
        acc += n[i];
      }
      groups.push_back({b, W});
    }
    auto stage = [&](StageId sid, const std::function<void(VkCommandBuffer, uint32_t)>& rec) {
      for (const auto& [b, e] : groups) {
        std::vector<Tape> tapes;
        tapes.reserve(e - b);
        for (uint32_t i = b; i < e; ++i) tapes.push_back(capture([&](VkCommandBuffer c) { rec(c, i); }));
        std::vector<const Tape*> tp;
        for (const Tape& t : tapes) tp.push_back(&t);
        r.stage_ms[sid] += run_timed(tp, r);
      }
    };

    const auto t_wave = std::chrono::steady_clock::now();
    double calib_wall = 0;
    stage(kIndex, [&](VkCommandBuffer c, uint32_t i) { slots_[i].mf->record_index(c, slots_[i].input.address, n[i]); });
    stage(kCands, [&](VkCommandBuffer c, uint32_t i) {
      Slot& s = slots_[i];
      s.mf->record_candidates(c, s.input.address, n[i], mp, 0, n[i], s.cands.address, s.ccounts.address);
    });
    stage(kLong, [&](VkCommandBuffer c, uint32_t i) { record_long_matches(c, slots_[i], n[i], window); });
    stage(kDict, [&](VkCommandBuffer c, uint32_t i) {
      dm_.record(c, slots_[i].input.address, n[i], slots_[i].dcands.address);
      Context::cmd_barrier(c);
    });
    // Cost calibration (q9 parse of the block -> first-pass cost tables): per stream, unbatched,
    // outside the stage timings.
    {
      const auto t_c = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < W; ++i) {
        ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
          timer_.begin(cmd);
          record_calibration(cmd, slots_[i], n[i], window, region_tiles);
          timer_.end(cmd);
        });
        r.calib_ms += timer_.ms();
      }
      calib_wall = ms_since(t_c);
    }
    const int passes = q >= 11 ? 2 : 1;
    const uint32_t chunk = std::max<uint32_t>(1, std::min(o_.dp_chunk, o_.dp_tiles / W));
    for (int pass = 1; pass <= passes; ++pass) {
      std::vector<uint32_t> nt(W);
      uint32_t max_nt = 0;
      for (uint32_t i = 0; i < W; ++i) max_nt = std::max(max_nt, nt[i] = ZopfliParser::tiles(n[i]));
      for (uint32_t t0 = 0; t0 < max_nt; t0 += chunk) {
        std::vector<Tape> tapes;
        for (uint32_t i = 0; i < W; ++i) {
          if (t0 >= nt[i]) continue;
          ZopfliDpArgs da = dp_args(slots_[i], n[i], q, window, region_tiles);
          da.use_costs = true;  // pass 2, or pass 1 with calibrated costs
          da.tile_begin = t0;
          da.tile_end = std::min(nt[i], t0 + chunk);
          tapes.push_back(capture([&](VkCommandBuffer c) { slots_[i].zp->record_dp(c, da); }));
        }
        std::vector<const Tape*> tp;
        for (const Tape& t : tapes) tp.push_back(&t);
        r.stage_ms[kDp] += run_timed(tp, r);
      }
      if (pass < passes) {
        stage(kFinish1, [&](VkCommandBuffer c, uint32_t i) {
          ZopfliFinishArgs fa = finish_args(slots_[i], n[i], window, region_tiles);
          fa.collect_hist = true;
          slots_[i].zp->record_finish(c, fa);
        });
        stage(kCosts, [&](VkCommandBuffer c, uint32_t i) { slots_[i].zp->record_costs(c, n[i], region_tiles); });
      }
    }
    stage(kFinish, [&](VkCommandBuffer c, uint32_t i) {
      Slot& s = slots_[i];
      ZopfliFinishArgs fa = finish_args(s, n[i], window, region_tiles);
      fa.collect_hist = false;
      s.zp->record_finish(c, fa);
      const ZpMergePush zm{s.tokens.address, s.qc.address};
      uint32_t gx = 0, gy = 0;
      GpuScan::grid_for((uint64_t(ZopfliParser::token_cap(n[i])) + 255) / 256, gx, gy);
      Context::cmd_dispatch(c, p_zmerge_, &zm, gx, gy);
      Context::cmd_barrier(c);
    });
    r.wall_ms += ms_since(t_wave) - calib_wall;
    ++r.waves;
    r.streams += W;

    std::vector<uint64_t> h(W);
    for (uint32_t i = 0; i < W; ++i) {
      ZopfliCounts zc{};
      ctx_.download(slots_[i].qc, &zc, sizeof(zc));
      if (zc.num_tokens > ZopfliParser::token_cap(n[i]) || zc.num_literals > n[i]) {
        throw std::runtime_error("bad counts for " + ws[i]->name);
      }
      std::vector<uint8_t> tok(size_t(zc.num_tokens) * 16), lit(zc.num_literals);
      if (!tok.empty()) ctx_.download(slots_[i].tokens, tok.data(), tok.size());
      if (!lit.empty()) ctx_.download(slots_[i].lits, lit.data(), lit.size());
      h[i] = parse_hash(tok, lit);
      if (slots_[i].zp->scan_error() != 0) throw std::runtime_error("zopfli scan error");
    }
    return h;
  }

  // Filled candidate slots of slot i after run_wave (cands are not modified by the DP / finish):
  // {mean filled slots per position (of K), positions with >= 1 candidate, + dictionary}.
  std::array<double, 3> cand_fill(uint32_t i, uint32_t n) {
    std::vector<MatchCandidate> c(size_t(n) * kK), d(n);
    ctx_.download(slots_[i].cands, c.data(), c.size() * sizeof(MatchCandidate));
    ctx_.download(slots_[i].dcands, d.data(), d.size() * sizeof(MatchCandidate));
    uint64_t filled = 0, any = 0, dict = 0;
    for (uint32_t p = 0; p < n; ++p) {
      uint32_t k = 0;
      for (uint32_t j = 0; j < kK; ++j) k += (c[size_t(p) * kK + j].length_and_flags & 0xFFFFu) != 0;
      filled += k;
      any += k != 0;
      dict += (d[p].length_and_flags & 0xFFFFu) != 0;
    }
    return {double(filled) / n, double(any) / n, double(dict) / n};
  }

 private:
  ZopfliDpArgs dp_args(const Slot& s, uint32_t n, int q, uint32_t window, uint32_t region_tiles) const {
    ZopfliDpArgs da;
    da.n = n;
    da.K = kK;
    da.cand_base = 0;
    da.cand_end = n;
    da.window = window;
    da.max_zopfli_len = q >= 11 ? VBR_ZP_MAXZ_Q11 : VBR_ZP_MAXZ_Q10;
    da.region_tiles = region_tiles;
    da.abs_base = 0;
    da.back_base = 0;
    da.short_mask = 0xFFFFFFFFu;
    da.data = s.input.address;
    da.cands = s.cands.address;
    da.dcands = s.dcands.address;
    return da;
  }
  static ZopfliFinishArgs finish_args(const Slot& s, uint32_t n, uint32_t window, uint32_t region_tiles) {
    ZopfliFinishArgs fa;
    fa.n = n;
    fa.region_tiles = region_tiles;
    fa.window = window;
    fa.abs_base = 0;
    fa.data = s.input.address;
    fa.tokens = s.tokens.address;
    fa.lits = s.lits.address;
    fa.counts = s.qc.address;
    return fa;
  }

  // Compressor::Impl::record_long_matches for block 0 (bs = 0, len = n, not self-contained).
  void record_long_matches(VkCommandBuffer cmd, Slot& s, uint32_t n, uint32_t window) {
    const uint32_t m = n;
    if (m < 2) return;
    uint32_t gx = 0, gy = 0;
    GpuScan::grid_for((uint64_t(m) + 255) / 256, gx, gy);
    const ZpLKeysPush kp{s.input.address, s.lk_a.address, s.lv_a.address, 0, m, n, 0};
    Context::cmd_dispatch(cmd, p_lkeys_, &kp, gx, gy);
    Context::cmd_barrier(cmd);
    RadixSortArgs ra;
    ra.keys_a = s.lk_a.address;
    ra.vals_a = s.lv_a.address;
    ra.keys_b = s.lk_b.address;
    ra.vals_b = s.lv_b.address;
    ra.scratch = s.lscr.address;
    ra.n = m;
    ra.key_bits = 32;
    const bool in_a = s.mf->sorter().record(cmd, ra);
    const ZpLMatchPush lp{s.input.address, in_a ? s.lk_a.address : s.lk_b.address,
                          in_a ? s.lv_a.address : s.lv_b.address, s.cands.address, m, n, 0, n,
                          window, kMaxMatchLen, kLongR, kK, 0};
    Context::cmd_dispatch(cmd, p_lmatch_, &lp, gx, gy);
    Context::cmd_barrier(cmd);
  }

  // Compressor's calibrate_costs submission (bs = 0).
  void record_calibration(VkCommandBuffer cmd, Slot& s, uint32_t n, uint32_t window, uint32_t region_tiles) {
    const M3ScorePush sp{s.cands.address, s.ccounts.address, s.dcands.address,
                         q9_->best_score().address, q9_->best_len().address, q9_->best_key().address,
                         n, kK, 0u, 0u, window, 1u};
    Context::cmd_dispatch(cmd, p_score_, &sp, uint32_t(std::clamp<uint64_t>((uint64_t(n) + 255) / 256, 1, 65535)));
    Context::cmd_barrier(cmd);
    Q9ParseArgs pa;
    pa.n = n;
    pa.data = s.input.address;
    pa.tokens = s.tokens.address;
    pa.lits = s.lits.address;
    pa.counts = s.qc.address;
    q9_->record_parse(cmd, pa);
    vkCmdFillBuffer(cmd, s.zp->hist_buf().buffer, 0, VK_WHOLE_SIZE, 0);
    Context::cmd_barrier(cmd);
    const ZpTokHistPush hp{s.tokens.address, s.lits.address, s.qc.address, s.zp->hist_buf().address,
                           window, 0, region_tiles, 0};
    uint32_t gx = 0, gy = 0;
    GpuScan::grid_for((uint64_t(q9_token_cap(n)) + 255) / 256, gx, gy);
    Context::cmd_dispatch(cmd, p_tokhist_, &hp, gx, gy);
    Context::cmd_barrier(cmd);
    const uint32_t nreg = ZopfliParser::regions(n, region_tiles);
    const ZpCalCostsPush cp{s.zp->hist_buf().address, s.zp->cost_buf().address, nreg, kCalibrateMix};
    GpuScan::grid_for(nreg, gx, gy);
    Context::cmd_dispatch(cmd, p_calcosts_, &cp, gx, gy);
    Context::cmd_barrier(cmd);
  }

  Context& ctx_;
  const Opts& o_;
  StaticTables tables_;
  DictMatcher dm_;
  Timer timer_;
  std::unique_ptr<Q9Parser> q9_;
  std::vector<Slot> slots_;
  Pipeline p_score_, p_lkeys_, p_lmatch_, p_zmerge_, p_tokhist_, p_calcosts_;
};

double mib(uint64_t b) { return double(b) / 1048576.0; }

// ---- deliverable 2: memory report -------------------------------------------------------------
struct MemInfo {
  uint64_t ctx_fixed = 0;   // context (staging ring) before any compressor
  uint64_t ctor = 0;        // Compressor constructor
  uint64_t per_stream = 0;  // after compress() - after ctor
};

MemInfo memreport_one(Context& ctx, const Stream& s, int q, bool print, const char* label) {
  MemInfo mi;
  mi.ctx_fixed = ctx.memory_in_use_bytes();
  Compressor c(ctx);
  const uint64_t after_ctor = ctx.memory_in_use_bytes();
  mi.ctor = after_ctor - mi.ctx_fixed;
  std::map<std::string, uint64_t> before;
  for (const auto& [k, v] : c.memory_report()) before[k] = v;
  Compressor::Options co;
  co.quality = q;
  (void)c.compress(s.data, co);
  const uint64_t after = ctx.memory_in_use_bytes();
  mi.per_stream = after - after_ctor;
  const auto rep = c.memory_report();
  uint64_t sum = 0;
  for (const auto& [k, v] : rep) sum += v;
  if (print) {
    std::printf("\n#### %s: %s, n = %zu bytes (%.1f KiB), quality %d\n\n", label, s.name.c_str(),
                s.data.size(), s.data.size() / 1024.0, q);
    std::printf("| buffer | bytes after ctor | bytes after compress() | per input byte |\n|---|---:|---:|---:|\n");
    for (const auto& [k, v] : rep) {
      if (v == 0 && before[k] == 0) continue;
      std::printf("| %s | %llu | %llu | %.2f |\n", k.c_str(), (unsigned long long)before[k],
                  (unsigned long long)v, double(v) / double(s.data.size()));
    }
    std::printf("| **sum (memory_report)** | | %llu (%.2f MiB) | %.1f |\n", (unsigned long long)sum, mib(sum),
                double(sum) / double(s.data.size()));
    std::printf("\ncontext in-use: before ctor %.2f MiB (staging ring), ctor +%.2f MiB, compress() +%.2f MiB "
                "(memory_report sum %.2f MiB = ctor + per-stream: %s)\n",
                mib(mi.ctx_fixed), mib(mi.ctor), mib(mi.per_stream), mib(sum),
                sum == mi.ctor + mi.per_stream ? "consistent" : "MISMATCH");
  }
  return mi;
}

}  // namespace

int main(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has = i + 1 < argc;
    if (a == "--quality" && has) o.qualities = int_list(argv[++i]);
    else if (a == "--w" && has) o.ws = int_list(argv[++i]);
    else if (a == "--min-streams" && has) o.min_streams = std::stoull(argv[++i]);
    else if (a == "--match-dir" && has) o.match_dir = argv[++i];
    else if (a == "--sample-v4" && has) o.sample4 = std::stoull(argv[++i]);
    else if (a == "--sample-v5" && has) o.sample5 = std::stoull(argv[++i]);
    else if (a == "--group-mib" && has) o.group_mib = std::stod(argv[++i]);
    else if (a == "--dp-tiles" && has) o.dp_tiles = uint32_t(std::stoul(argv[++i]));
    else if (a == "--dp-chunk" && has) o.dp_chunk = uint32_t(std::stoul(argv[++i]));
    else if (a == "--abort-ms" && has) o.abort_ms = std::stod(argv[++i]);
    else if (a == "--wmax" && has) o.wmax_override = std::stoi(argv[++i]);
    else if (a == "--first-streams" && has) o.first_streams = std::stoull(argv[++i]);
    else if (a == "--no-sweep") o.sweep = false;
    else if (a == "--no-memreport") o.memreport = false;
    else if (a == "--no-ref") o.ref = false;
    else if (a == "--validation") o.validation = true;
    else if (a == "--extra") o.extra = true;
    else {
      std::fprintf(stderr,
                   "usage: wave_probe [--quality 10,11] [--w 1,4,8,16,max] [--min-streams N] [--match-dir D] "
                   "[--sample-v4 N] [--sample-v5 N] [--group-mib X] [--dp-tiles N] [--dp-chunk N] [--abort-ms X] "
                   "[--wmax N] [--first-streams N] [--no-sweep] [--no-memreport] [--no-ref] [--validation]\n");
      return 2;
    }
  }
  try {
    ContextOptions co;
    co.enable_validation = o.validation;
    auto ctx = Context::create(co);
    std::printf("# wave_probe (M7 Phase 0)\n\n- device: %s; validation %s; budget %.0f MiB\n", ctx->info().name.c_str(),
                o.validation ? "on" : "off", mib(ctx->memory_budget_bytes()));
    const auto t_load = std::chrono::steady_clock::now();
    std::vector<Stream> all = load_json_batch(o.match_dir, o.sample4, o.sample5, o.lo, o.hi);
    if (o.first_streams > 0 && all.size() > o.first_streams) all.resize(o.first_streams);
    if (all.empty()) throw std::runtime_error("no json-batch streams");
    uint64_t tot = 0;
    for (const Stream& s : all) tot += s.data.size();
    std::printf("- json-batch: %zu streams (match-v4 sample %zu, match-v5 sample %zu, packed size %llu..%llu KiB), "
                "%.1f MB, mean %.1f KiB, min %.1f, p50 %.1f, p95 %.1f, max %.1f KiB (loaded in %.1f s)\n",
                all.size(), o.sample4, o.sample5, (unsigned long long)(o.lo / 1024), (unsigned long long)(o.hi / 1024),
                tot / 1e6, tot / 1024.0 / all.size(), all.front().data.size() / 1024.0,
                all[all.size() / 2].data.size() / 1024.0, all[std::min(all.size() - 1, all.size() * 95 / 100)].data.size() / 1024.0,
                all.back().data.size() / 1024.0, ms_since(t_load) / 1000);
    std::fflush(stdout);

    // Wmax from today's per-stream footprint (largest stream; fresh Compressor each).
    std::map<int, int> wmax;
    for (int q : o.qualities) {
      const size_t p50 = all.size() / 2, p95 = std::min(all.size() - 1, all.size() * 95 / 100);
      if (o.memreport) {
        std::printf("\n### Device memory per stream (Compressor::memory_report), quality %d\n", q);
        memreport_one(*ctx, all[p50], q, true, "p50");
        memreport_one(*ctx, all[p95], q, true, "p95");
      }
      const MemInfo mx = memreport_one(*ctx, all.back(), q, o.memreport, "max");
      const uint64_t budget = ctx->memory_budget_bytes() ? ctx->memory_budget_bytes() : (4096ull << 20);
      const uint64_t fixed = mx.ctx_fixed + mx.ctor;
      int w = int((budget - fixed) / std::max<uint64_t>(mx.per_stream, 1));
      std::printf("\nWmax(q%d) = floor((%.0f MiB budget - %.1f MiB fixed [staging %.1f + ctor %.1f]) / %.1f MiB per "
                  "stream [largest stream %.1f KiB]) = %d\n",
                  q, mib(budget), mib(fixed), mib(mx.ctx_fixed), mib(mx.ctor), mib(mx.per_stream),
                  all.back().data.size() / 1024.0, w);
      if (o.wmax_override > 0) w = o.wmax_override;
      wmax[q] = std::max(w, 1);
      std::fflush(stdout);
    }
    if (o.extra) {
      // (a) lgwin: does a smaller window change anything but the stream header (and memory)?
      const size_t pick[3] = {all.size() / 2, std::min(all.size() - 1, all.size() * 95 / 100), all.size() - 1};
      const char* pname[3] = {"p50", "p95", "max"};
      std::printf("\n### lgwin check: Compressor with lgwin 22 vs 20 vs file-sized lgwin (smallest with (1 << lgwin) - 16 >= n)\n\n");
      std::printf("| stream | n | q | lgwin | .br bytes | parse hash == lgwin 22 | .br bytes == lgwin 22 except header | memory_report MiB |\n|---|---:|---:|---:|---:|---|---|---:|\n");
      for (int q : o.qualities) {
        for (int k = 0; k < 3; ++k) {
          const Stream& s = all[pick[k]];
          uint32_t lg_file = 10;
          while ((1u << lg_file) - 16u < s.data.size()) ++lg_file;
          uint64_t h22 = 0;
          std::vector<uint8_t> br22;
          for (uint32_t lg : {22u, 20u, lg_file}) {
            Compressor c(*ctx);
            Compressor::Options co;
            co.quality = q;
            co.lgwin = lg;
            const std::vector<uint8_t> br = c.compress(s.data, co);
            std::vector<uint8_t> tok, lit;
            c.last_parse_output(tok, lit);
            const uint64_t h = parse_hash(tok, lit);
            uint64_t mem = 0;
            for (const auto& [name, b] : c.memory_report()) mem += b;
            if (lg == 22) h22 = h, br22 = br;
            // Bytes after the first 2 (the WBITS header is 1 or 7 bits; meta-block header follows
            // at a different bit offset, so compare sizes and the tail only as a hint).
            const bool same_size = br.size() == br22.size();
            std::printf("| %s %s | %zu | %d | %u | %zu | %s | %s | %.2f |\n", pname[k], s.name.c_str(), s.data.size(), q, lg,
                        br.size(), h == h22 ? "yes" : "NO", lg == 22 ? "-" : (same_size ? "same size" : "size differs"),
                        mib(mem));
          }
        }
      }
      // (b) candidate fill: how much of the n * K * 8-byte candidate array is used.
      Probe probe(*ctx, o);
      std::printf("\n### Candidate fill (MatchFinder + long matches, K = %u slots per position; dictionary separate)\n\n", kK);
      std::printf("| stream | n | q | filled slots / position | positions with >= 1 | dict cand / position | compact bytes / input byte (8 B per filled slot + 4 B offset) |\n|---|---:|---:|---:|---:|---:|---:|\n");
      for (int q : o.qualities) {
        for (int k = 0; k < 3; ++k) {
          const Stream& s = all[pick[k]];
          probe.alloc_slots(1, uint32_t(s.data.size()));
          WRes tmp;
          probe.run_wave({&s}, q, tmp);
          const auto f = probe.cand_fill(0, uint32_t(s.data.size()));
          std::printf("| %s %s | %zu | %d | %.2f | %.3f | %.3f | %.1f |\n", pname[k], s.name.c_str(), s.data.size(), q, f[0], f[1],
                      f[2], 8.0 * f[0] + 4.0);
        }
      }
      probe.free_slots();
      std::fflush(stdout);
    }
    if (!o.sweep) return 0;

    Probe probe(*ctx, o);
    std::unique_ptr<Compressor> refc;
    if (o.ref) refc = std::make_unique<Compressor>(*ctx);
    uint32_t total_bad = 0, total_cmp = 0;
    for (int q : o.qualities) {
      std::map<size_t, uint64_t> ref_hash;  // stream index -> compress() parse hash
      std::map<size_t, uint64_t> w1_hash;   // stream index -> spike hash (first W that ran it)
      std::map<size_t, std::array<double, Compressor::kNumStages>> ref_stage;
      std::vector<WRes> res;
      for (int wq : o.ws) {
        const uint32_t W = uint32_t(wq == 0 ? wmax[q] : wq);
        const size_t want = std::min(all.size(), (o.min_streams + W - 1) / W * W);
        const size_t N = want / W * W;  // full waves only
        if (N == 0) continue;
        std::vector<size_t> idx(N);
        for (size_t j = 0; j < N; ++j) idx[j] = size_t(uint64_t(j) * all.size() / N);
        uint32_t max_n = 0;
        for (size_t j : idx) max_n = std::max<uint32_t>(max_n, uint32_t(all[j].data.size()));
        probe.alloc_slots(W, max_n);
        WRes r;
        r.W = int(W);
        std::fprintf(stderr, "[q%d W=%u] %zu streams, %zu waves, slots %.1f MiB in use\n", q, W, N, N / W,
                     mib(ctx->memory_in_use_bytes()));
        // Warm-up wave (untimed, results discarded): first-use pipeline / allocation effects.
        {
          WRes tmp;
          std::vector<const Stream*> ws;
          for (uint32_t i = 0; i < W; ++i) ws.push_back(&all[idx[i]]);
          probe.run_wave(ws, q, tmp);
        }
        for (size_t w0 = 0; w0 < N; w0 += W) {
          std::vector<const Stream*> ws;
          for (uint32_t i = 0; i < W; ++i) ws.push_back(&all[idx[w0 + i]]);
          const std::vector<uint64_t> h = probe.run_wave(ws, q, r);
          for (uint32_t i = 0; i < W; ++i) {
            const size_t si = idx[w0 + i];
            if (!w1_hash.count(si)) w1_hash[si] = h[i];
            else if (w1_hash[si] != h[i]) {
              ++r.mismatches;
              std::fprintf(stderr, "MISMATCH q%d W=%u stream %s: differs from an earlier W\n", q, W, all[si].name.c_str());
            }
            if (refc) {
              if (!ref_hash.count(si)) {
                Compressor::Options co;
                co.quality = q;
                co.profile = true;
                Compressor::Stats st;
                (void)refc->compress(all[si].data, co, &st);
                std::vector<uint8_t> tok, lit;
                refc->last_parse_output(tok, lit);
                ref_hash[si] = parse_hash(tok, lit);
                std::array<double, Compressor::kNumStages> a{};
                for (uint32_t k = 0; k < Compressor::kNumStages; ++k) a[k] = st.stage_ms[k];
                ref_stage[si] = a;
              }
              ++r.compared;
              if (ref_hash[si] != h[i]) {
                ++r.mismatches;
                std::fprintf(stderr, "MISMATCH q%d W=%u stream %s: spike parse != compress() parse\n", q, W,
                             all[si].name.c_str());
              }
            }
          }
        }
        std::fprintf(stderr, "[q%d W=%u] done: %u submissions, max %.1f ms, %u/%u mismatches\n", q, W, r.submissions,
                     r.max_sub_ms, r.mismatches, r.compared);
        total_bad += r.mismatches;
        total_cmp += r.compared;
        res.push_back(r);
      }
      probe.free_slots();

      // ---- tables ----
      std::printf("\n### W-sweep, quality %d: GPU ms per MB of input (10^6 bytes), stage-major waves\n\n", q);
      std::printf("| W | streams | waves | MB | index | candidates | **match-find** | **longer-match** | dictionary | "
                  "**zopfli dp**%s | **DP total** | finish+merge | total | speedup vs W=1 | calib (unbatched) | "
                  "wave wall ms | wall ms/MB | max sub ms | submissions | parse == compress() |\n",
                  q >= 11 ? " (2 passes) | finish p1 | costs" : "");
      std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|%s---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n",
                  q >= 11 ? "---:|---:|" : "");
      double base_total = 0;
      for (const WRes& r : res) {
        const double mb = r.bytes / 1e6;
        auto v = [&](int s) { return r.stage_ms[s] / mb; };
        const double dp_total = v(kDp) + v(kFinish1) + v(kCosts);
        const double total = v(kIndex) + v(kCands) + v(kLong) + v(kDict) + dp_total + v(kFinish);
        if (r.W == 1) base_total = total;
        std::printf("| %d | %zu | %zu | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |", r.W, r.streams, r.waves, mb,
                    v(kIndex), v(kCands), v(kIndex) + v(kCands), v(kLong), v(kDict), v(kDp));
        if (q >= 11) std::printf(" %.2f | %.2f |", v(kFinish1), v(kCosts));
        std::printf(" %.2f | %.2f | %.2f | %s | %.2f | %.1f | %.2f | %.1f | %u | %u/%u ok |\n", dp_total, v(kFinish), total,
                    base_total > 0 ? (std::to_string(base_total / total).substr(0, 4) + "x").c_str() : "-",
                    r.calib_ms / mb, r.wall_ms / r.waves, r.wall_ms / mb, r.max_sub_ms, r.submissions,
                    r.compared - std::min(r.compared, r.mismatches), r.compared);
      }
      // Per-stage speedups.
      if (!res.empty() && res.front().W == 1) {
        const WRes& b = res.front();
        std::printf("\nPer-stage speedup vs W=1 (ms/MB ratio):\n\n| W | match-find | longer-match | dictionary | DP total | finish+merge | total |\n|---:|---:|---:|---:|---:|---:|---:|\n");
        for (const WRes& r : res) {
          const double mb = r.bytes / 1e6, mb0 = b.bytes / 1e6;
          auto ratio = [&](std::initializer_list<int> ss) {
            double x = 0, y = 0;
            for (int s : ss) x += b.stage_ms[s] / mb0, y += r.stage_ms[s] / mb;
            return y > 0 ? x / y : 0.0;
          };
          std::printf("| %d | %.2fx | %.2fx | %.2fx | %.2fx | %.2fx | %.2fx |\n", r.W, ratio({kIndex, kCands}), ratio({kLong}),
                      ratio({kDict}), ratio({kDp, kFinish1, kCosts}), ratio({kFinish}),
                      ratio({kIndex, kCands, kLong, kDict, kDp, kFinish1, kCosts, kFinish}));
        }
      }
      // compress() --profile reference over the streams of the W=1 sample.
      if (!ref_stage.empty()) {
        double sums[Compressor::kNumStages] = {};
        uint64_t bytes = 0;
        for (const auto& [si, a] : ref_stage) {
          bytes += all[si].data.size();
          for (uint32_t k = 0; k < Compressor::kNumStages; ++k) sums[k] += a[k];
        }
        const double mb = bytes / 1e6;
        std::printf("\nReference: vbr::Compressor::compress() --profile over the %zu distinct streams above (%.2f MB), "
                    "GPU ms/MB per stage (production W=1 path; 'q9 parse' = calibration incl. score):\n\n",
                    ref_stage.size(), mb);
        std::printf("| stage | ms/MB |\n|---|---:|\n");
        double tot_ms = 0;
        for (uint32_t k = 0; k < Compressor::kNumStages; ++k) {
          if (sums[k] <= 0) continue;
          tot_ms += sums[k];
          std::printf("| %s | %.2f |\n", Compressor::stage_name(k), sums[k] / mb);
        }
        std::printf("| **all stages** | %.2f |\n", tot_ms / mb);
      }
      std::fflush(stdout);
    }
    std::printf("\ncorrectness guard: %u stream comparisons vs compress(), %u mismatch(es)\n", total_cmp, total_bad);
    if (o.validation && ctx->validation_error_count() != 0) {
      std::printf("validation errors: %u\n", ctx->validation_error_count());
      return 1;
    }
    return total_bad == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "wave_probe: %s\n", e.what());
    return 1;
  }
}
