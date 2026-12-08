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
#include <chrono>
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
};
static_assert(sizeof(ZpLMatchPush) == 64);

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
constexpr uint32_t kR = 512;
constexpr uint32_t k_for(uint32_t blk) { return blk <= (4u << 20) ? 8u : 4u; }
// q10 / q11 (ZopfliParser): neighbours examined per position.
constexpr uint32_t kRZopfli = 512;
constexpr uint32_t kRQ11 = 2048;  // q11: +0.13 % on Silesia for ~15 % time
// q10 / q11 long-match index: same-12-byte-hash occurrences examined per position.
constexpr uint32_t kLongR = 1024;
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
  void begin(VkCommandBuffer cmd) {
    stages_.clear();
    vkCmdResetQueryPool(cmd, pool_, 0, cap_);
    stamp(cmd, ~0u);
  }
  void stamp(VkCommandBuffer cmd, uint32_t stage) {
    if (stages_.size() >= cap_) return;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, uint32_t(stages_.size()));
    stages_.push_back(stage);
  }
  void collect(double* stage_ms) {
    if (stages_.empty()) return;
    std::vector<uint64_t> t(stages_.size());
    vkGetQueryPoolResults(dev_, pool_, 0, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                          VK_QUERY_RESULT_64_BIT);  // submission already waited for
    for (size_t i = 1; i < t.size(); ++i) {
      if (stages_[i] < Compressor::kNumStages) {
        stage_ms[stages_[i]] += double(t[i] - t[i - 1]) * double(period_ns_) * 1e-6;
      }
    }
  }

 private:
  VkDevice dev_;
  uint32_t cap_;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  float period_ns_ = 1.0f;
  std::vector<uint32_t> stages_;
};

const char* Compressor::stage_name(uint32_t s) {
  static const char* names[kNumStages] = {
      "index",      "candidates", "dictionary", "score",        "q9 parse",   "tokfix",
      "cmd encode", "analysis",   "ctx hist",   "histograms",   "huffman",    "header+trees",
      "emit cmds",  "emit lits",  "bitpack",    "blockfin",     "layout",     "concat",
      "zopfli dp",  "zopfli finish", "zopfli costs", "long matches"};
  return s < kNumStages ? names[s] : "?";
}

struct Compressor::Impl {
  Context& ctx;
  StaticTables tables;
  PrefixCodeLUT lut;
  MatchFinder mf;
  DictMatcher dm;
  HuffmanBuilderGpu huff;
  TreeSerializerGpu treeser;
  BitPackerGpu bitpack;
  BlockSplitter splitter;
  std::unique_ptr<Q9Parser> parser;
  std::unique_ptr<ZopfliParser> zparser;  // q10 / q11, created on first use
  std::unique_ptr<CmdEncoder> enc;
  std::unique_ptr<GpuScan> scan;
  uint32_t sized_block = 0;
  uint32_t last_nb = 0;  // meta-blocks of the last compress() (diagnostics)

  Pipeline p_score, p_tokfix, p_blockfin, p_layout, p_concat;
  Pipeline p_prep, p_lit, p_dparam, p_achoose, p_drewrite, p_ctxhist, p_hist, p_cmap, p_header,
      p_emit, p_emitlit, p_rleopt, p_lkeys, p_lmatch, p_zmerge, p_tokhist, p_calcosts;

  // Per-block working buffers (reused block after block).
  Buffer lk_a, lv_a, lk_b, lv_b, lscr;  // q10 / q11 long-match index (per meta-block window)
  Buffer input, cands, ccounts, dcands, tokens, lits, ce_out, ce_scratch, entries, bp_scratch;
  Buffer csym, ctok, dscan, dsym, dctx, lsym, lpp, mode_hist, dcost, ainfo, ctx_lut, blen_tab,
      chist, ctot, desc, counts, depths, codes, hres, hjobs, tsjobs, bufs;
  // Per-stream buffers (one slot per block).
  Buffer qcounts, metas, states, status, info, runs, tsres, bits, out, result;
  M5Bufs bufs_h{};

  explicit Impl(Context& c)
      : ctx(c),
        tables(build_static_tables()),
        lut(build_prefix_code_lut()),
        mf(c),
        dm(c, tables),
        huff(c),
        treeser(c),
        bitpack(c),
        splitter(c) {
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

    result = ctx.create_device_buffer(16);
    bufs = ctx.create_device_buffer(sizeof(M5Bufs));
    mode_hist = ctx.create_device_buffer(4 * 64 * 256 * 4);
    dcost = ctx.create_device_buffer(VBR_M5_NUM_DPARAMS * 4);
    ainfo = ctx.create_device_buffer(sizeof(M5AInfo));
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
    const VkDeviceSize max_sym = VBR_M5_MAX_SYMS;
    counts = ctx.create_device_buffer(max_sym * 4);
    depths = ctx.create_device_buffer(max_sym);
    codes = ctx.create_device_buffer(max_sym * 2);
    const VkDeviceSize max_jobs = kMaxJobs;
    hres = ctx.create_device_buffer(max_jobs * sizeof(HuffmanResult));
    hjobs = ctx.create_device_buffer(max_jobs * sizeof(HuffmanJob));
    tsjobs = ctx.create_device_buffer(max_jobs * sizeof(TreeSerJob));
    ctot = ctx.create_device_buffer(256 * 64 * 4);
    tsres = ctx.create_device_buffer(max_jobs * sizeof(TreeSerResult));
  }

  ~Impl() {
    for (Buffer* b : {&lk_a, &lv_a, &lk_b, &lv_b, &lscr, &input, &cands, &ccounts, &dcands, &tokens, &lits, &ce_out, &ce_scratch,
                      &entries, &bp_scratch, &csym, &ctok, &dscan, &dsym, &dctx, &lsym, &lpp,
                      &mode_hist, &dcost, &ainfo, &ctx_lut, &blen_tab, &chist, &ctot, &desc,
                      &counts, &depths, &codes, &hres, &hjobs, &tsjobs, &bufs, &qcounts, &metas,
                      &states, &status, &info, &runs, &tsres, &bits, &out, &result}) {
      ctx.destroy_buffer(*b);
    }
    for (Pipeline* p : {&p_score, &p_tokfix, &p_blockfin, &p_layout, &p_concat, &p_prep, &p_lit,
                        &p_dparam, &p_achoose, &p_drewrite, &p_ctxhist, &p_hist, &p_cmap,
                        &p_header, &p_emit, &p_emitlit, &p_rleopt, &p_lkeys, &p_lmatch, &p_zmerge, &p_tokhist, &p_calcosts}) {
      ctx.destroy_pipeline(*p);
    }
  }

  void ensure(Buffer& b, VkDeviceSize bytes) {
    bytes = std::max<VkDeviceSize>((bytes + 255) & ~VkDeviceSize(255), 256);
    if (b.buffer != VK_NULL_HANDLE && b.size >= bytes) return;
    ctx.destroy_buffer(b);
    b = ctx.create_device_buffer(bytes);
  }

  void size_for_block(uint32_t blk, bool zopfli) {
    const uint32_t cap = std::max(q9_token_cap(blk), ZopfliParser::token_cap(blk));
    if (sized_block < blk) {
      parser.reset();
      zparser.reset();
      enc.reset();
      scan.reset();
      parser = std::make_unique<Q9Parser>(ctx, blk);
      enc = std::make_unique<CmdEncoder>(ctx, cap);
      scan = std::make_unique<GpuScan>(ctx, uint64_t(cap) + 1);
      sized_block = blk;
    }
    if (zopfli && !zparser) zparser = std::make_unique<ZopfliParser>(ctx, sized_block);
    ensure(cands, VkDeviceSize(blk) * k_for(blk) * 8 + 16);
    ensure(ccounts, VkDeviceSize(blk) + 16);
    ensure(dcands, VkDeviceSize(blk) * 8 + 16);
    ensure(tokens, VkDeviceSize(cap) * sizeof(BrotliToken));
    ensure(lits, VkDeviceSize(blk) + 16);
    ensure(ce_out, VkDeviceSize(cap) * sizeof(CmdEncResult));
    ensure(ce_scratch, CmdEncoder::scratch_bytes(cap));
    ensure(csym, VkDeviceSize(cap) * 2 + 16);
    ensure(ctok, VkDeviceSize(cap) * 4 + 16);
    ensure(dscan, (VkDeviceSize(cap) + 1) * 4 + 16);
    ensure(dsym, VkDeviceSize(cap) * 2 + 16);
    ensure(dctx, VkDeviceSize(cap) + 16);
    ensure(lsym, VkDeviceSize(blk) * 2 + 16);
    ensure(lpp, VkDeviceSize(blk) * 2 + 16);
  }

  // Uploads the M5Bufs address table if any address changed.
  void sync_bufs() {
    M5Bufs b{};
    b.tokens = tokens.address;
    b.lits = lits.address;
    b.in_bytes = input.address;
    b.qcounts = qcounts.address;
    b.metas = metas.address;
    b.results = ce_out.address;
    b.ce_scratch = ce_scratch.address;
    b.csym = csym.address;
    b.ctok = ctok.address;
    b.dscan = dscan.address;
    b.dsym = dsym.address;
    b.dctx = dctx.address;
    b.lsym = lsym.address;
    b.lpp = lpp.address;
    b.mode_hist = mode_hist.address;
    b.dcost = dcost.address;
    b.ainfo = ainfo.address;
    b.ctx_lut = ctx_lut.address;
    b.blen_tab = blen_tab.address;
    b.chist = chist.address;
    b.ctot = ctot.address;
    b.desc = desc.address;
    b.counts = counts.address;
    b.depths = depths.address;
    b.codes = codes.address;
    b.hres = hres.address;
    b.hjobs = hjobs.address;
    b.tsjobs = tsjobs.address;
    b.entries = entries.address;
    b.states = states.address;
    if (std::memcmp(&b, &bufs_h, sizeof(b)) != 0) {
      ctx.upload(bufs, &b, sizeof(b));
      bufs_h = b;
    }
  }

  static void dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* pc, uint64_t items) {
    const uint64_t groups = (items + 255) / 256;
    Context::cmd_dispatch(cmd, p, pc, uint32_t(std::clamp<uint64_t>(groups, 1, 65535)));
  }

  std::vector<uint8_t> compress(std::span<const uint8_t> in, const Options& o, Stats* stats);

  // q10 / q11: extends the block's candidates (cands, frame [bs, bs + len)) with long matches
  // from a 12-byte-hash index over [lo, bs + len), lo = bs - window (self-contained: bs).
  void record_long_matches(VkCommandBuffer cmd, uint32_t bs, uint32_t len, uint32_t n_cap,
                           bool sc, uint32_t window, uint32_t K, const Options& o) {
    const uint32_t lo = sc ? bs : (bs > window ? bs - window : 0u);
    const uint32_t m = bs + len - lo;
    if (len == 0 || m < 2) return;
    ensure(lk_a, VkDeviceSize(m) * 4);
    ensure(lv_a, VkDeviceSize(m) * 4);
    ensure(lk_b, VkDeviceSize(m) * 4);
    ensure(lv_b, VkDeviceSize(m) * 4);
    ensure(lscr, RadixSortGpu::scratch_bytes(m));
    uint32_t gx = 0, gy = 0;
    GpuScan::grid_for((uint64_t(m) + 255) / 256, gx, gy);
    const ZpLKeysPush kp{input.address, lk_a.address, lv_a.address, lo, m, n_cap, 0};
    Context::cmd_dispatch(cmd, p_lkeys, &kp, gx, gy);
    Context::cmd_barrier(cmd);
    RadixSortArgs ra;
    ra.keys_a = lk_a.address;
    ra.vals_a = lv_a.address;
    ra.keys_b = lk_b.address;
    ra.vals_b = lv_b.address;
    ra.scratch = lscr.address;
    ra.n = m;
    ra.key_bits = 32;
    const bool in_a = mf.sorter().record(cmd, ra);
    const ZpLMatchPush lp{input.address,
                          in_a ? lk_a.address : lk_b.address,
                          in_a ? lv_a.address : lv_b.address,
                          cands.address,
                          m,
                          n_cap,
                          bs,
                          bs + len,
                          window,
                          kMaxMatchLen,
                          o.long_match_r != 0 ? o.long_match_r : kLongR,
                          K};
    Context::cmd_dispatch(cmd, p_lmatch, &lp, gx, gy);
    Context::cmd_barrier(cmd);
  }
};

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

std::vector<uint8_t> Compressor::Impl::compress(std::span<const uint8_t> in, const Options& o,
                                                Stats* stats) {
  const auto t_start = std::chrono::steady_clock::now();
  if (o.quality < 9 || o.quality > 11) {
    throw std::invalid_argument("Compressor: quality must be 9, 10 or 11");
  }
  const bool zq = o.quality >= 10;  // ZopfliParser (optimal parse) instead of the q9 lazy parse
  if (o.lgwin < 10 || o.lgwin > 24) throw std::invalid_argument("Compressor: lgwin must be 10..24");
  if (o.block_size < 4096 || o.block_size > (1u << 24) || o.block_size % 4096 != 0) {
    throw std::invalid_argument("Compressor: block_size must be a multiple of 4096 in [4096, 2^24]");
  }
  if (in.size() > kMaxInput) throw std::invalid_argument("Compressor: input too large");
  const uint32_t n = uint32_t(in.size());
  const bool sc = o.self_contained;
  const uint32_t window = (1u << o.lgwin) - 16u;
  const uint32_t blk = std::min(o.block_size, std::max(n, 4096u));
  const uint32_t nb = (n + o.block_size - 1) / o.block_size;
  Stats st;
  st.blocks = nb;
  last_nb = nb;

  // ---- buffers -------------------------------------------------------------------------------
  size_for_block(blk, zq);
  ensure(input, VkDeviceSize(n) + 64);
  if (n > 0) mf.reserve(n);
  const VkDeviceSize nb1 = std::max<uint32_t>(nb, 1);
  ensure(qcounts, nb1 * sizeof(Q9Counts));
  ensure(metas, nb1 * sizeof(CmdEncMeta));
  ensure(states, nb1 * sizeof(CmdEncState));
  ensure(status, nb1 * sizeof(BitpackStatus));
  ensure(info, nb1 * 16);
  ensure(runs, nb1 * 24);
  std::vector<uint32_t> word_off(nb + 1, 0);
  std::vector<uint32_t> info_h(size_t(nb1) * 4, 0);
  for (uint32_t b = 0; b < nb; ++b) {
    const uint32_t bs = b * o.block_size, len = std::min(o.block_size, n - bs);
    word_off[b + 1] = word_off[b] + bit_words(len);
    info_h[4 * b + 0] = bs;
    info_h[4 * b + 1] = len;
    info_h[4 * b + 2] = word_off[b];
  }
  ensure(bits, VkDeviceSize(std::max<uint32_t>(word_off[nb], 1)) * 4);
  const VkDeviceSize out_bytes =
      VkDeviceSize(n) + VkDeviceSize(nb) * 32 + (sc ? 16 + 20 * VkDeviceSize(nb) : 0) + 64;
  ensure(out, out_bytes + 16);
  ensure(desc, VBR_M5_DESC_BYTES + 4096);
  ensure(chist, 64 * 256 * 4);
  ensure(entries, 1 << 20);
  ensure(bp_scratch, BitPackerGpu::scratch_bytes(1 << 17));

  // ---- uploads -------------------------------------------------------------------------------
  const auto t_up = std::chrono::steady_clock::now();
  {
    std::vector<uint8_t> padded(size_t(n) + 64, 0);
    if (n) std::memcpy(padded.data(), in.data(), n);
    ctx.upload(input, padded.data(), padded.size());
    std::vector<CmdEncMeta> m(nb1);
    for (uint32_t b = 0; b < nb1; ++b) {
      CmdEncMeta& x = m[b];
      x = CmdEncMeta{};
      x.lgwin = o.lgwin;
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
    }
    ctx.upload(metas, m.data(), sizeof(CmdEncMeta) * nb1);
    ctx.upload(info, info_h.data(), info_h.size() * 4);
  }
  st.upload_ms = ms_since(t_up);

  // ---- GPU pipeline --------------------------------------------------------------------------
  const auto t_gpu = std::chrono::steady_clock::now();
  MatchFindParams mp;
  mp.window = window;
  mp.max_len = kMaxMatchLen;
  mp.R = o.match_r != 0 ? o.match_r : (o.quality >= 11 ? kRQ11 : (zq ? kRZopfli : kR));
  const uint32_t kK = k_for(blk);
  mp.K = kK;
  mp.min_len = 4;
  const uint64_t in_a = input.address;
  std::unique_ptr<StageProfiler> prof;
  if (o.profile) prof = std::make_unique<StageProfiler>(ctx, 4096);
  auto stamp = [&](VkCommandBuffer cmd, uint32_t s) {
    if (prof) prof->stamp(cmd, s);
  };
  auto submit = [&](const std::function<void(VkCommandBuffer)>& rec) {
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      if (prof) prof->begin(cmd);
      rec(cmd);
    });
    ++st.submissions;
    if (prof) prof->collect(st.stage_ms);
  };

  // Stream initialisation: zeroed bit regions / output, the global match index.
  submit([&](VkCommandBuffer cmd) {
    vkCmdFillBuffer(cmd, bits.buffer, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0);
    if (!sc && n > 0) mf.record_index(cmd, in_a, n);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStIndex);
  });

  std::vector<uint32_t> ctot_h;
  std::vector<uint32_t> lit_map, dist_map;
  BlockPlan plan;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint32_t bs = info_h[4 * b], len = info_h[4 * b + 1];
    const uint32_t cap = token_cap(len, zq);
    const uint64_t qc = qcounts.address + uint64_t(b) * sizeof(Q9Counts);
    sync_bufs();
    const M5Push mpush{bufs.address, b, cap, len, 0, 0, 0};

    // ---- phase A: parse, command encoding, analysis ------------------------------------------
    // Tail shared by both parsers: block tokens (block frame) -> absolute offsets + padding,
    // command encoding, M5 analysis.
    auto record_tail = [&](VkCommandBuffer cmd) {
      M3TokFixPush tf{tokens.address, qc, cap, bs, len, 0};
      dispatch(cmd, p_tokfix, &tf, cap);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStTokFix);
      CmdEncBuffers eb;
      eb.tokens = tokens.address;
      eb.out = ce_out.address;
      eb.meta = metas.address + uint64_t(b) * sizeof(CmdEncMeta);
      eb.scratch = ce_scratch.address;
      eb.state = states.address + uint64_t(b) * sizeof(CmdEncState);
      eb.n = cap;
      enc->record(cmd, eb);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStCmdEnc);
      // Analysis: per-command arrays, literal contexts, distance parameters, context mode.
      dispatch(cmd, p_prep, &mpush, cap);
      dispatch(cmd, p_lit, &mpush, len);
      Context::cmd_barrier(cmd);
      scan->record(cmd, dscan.address, dscan.address, uint64_t(cap) + 1);
      Context::cmd_barrier(cmd);
      M5Push ap = mpush;
      ap.mode = o.distance_params ? 0u : 1u;  // 1: only candidate 0 (NPOSTFIX = NDIRECT = 0)
      Context::cmd_dispatch(cmd, p_dparam, &ap, o.distance_params ? VBR_M5_NUM_DPARAMS : 1);
      Context::cmd_barrier(cmd);
      Context::cmd_dispatch(cmd, p_achoose, &ap, 1);
      Context::cmd_barrier(cmd);
      dispatch(cmd, p_drewrite, &mpush, cap);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStAnalysis);
    };
    if (!zq) {
      submit([&](VkCommandBuffer cmd) {
        if (sc) {
          mf.record_index(cmd, in_a + bs, len);
          stamp(cmd, kStIndex);
          mf.record_candidates(cmd, in_a + bs, len, mp, 0, len, cands.address, ccounts.address);
        } else {
          mf.record_candidates(cmd, in_a, n, mp, bs, bs + len, cands.address, ccounts.address);
        }
        stamp(cmd, kStCands);
        if (o.dictionary) dm.record(cmd, in_a + bs, len, dcands.address);
        vkCmdFillBuffer(cmd, dscan.buffer, 0, (VkDeviceSize(cap) + 1) * 4, 0);
        vkCmdFillBuffer(cmd, mode_hist.buffer, 0, VK_WHOLE_SIZE, 0);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStDict);
        M3ScorePush sp{cands.address, ccounts.address, dcands.address,
                       parser->best_score().address, parser->best_len().address,
                       parser->best_key().address, len, kK, sc ? 0u : bs, bs, window,
                       o.dictionary ? 1u : 0u};
        dispatch(cmd, p_score, &sp, len);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStScore);
        Q9ParseArgs pa;
        pa.n = len;
        pa.data = in_a + bs;
        pa.tokens = tokens.address;
        pa.lits = lits.address;
        pa.counts = qc;
        parser->record_parse(cmd, pa);
        stamp(cmd, kStParse);
        record_tail(cmd);
      });
    } else {
      // q10 / q11: ZopfliParser over the block frame [bs, bs + len); references may reach
      // before bs (not in self-contained mode). Candidates once, the DP in submissions of
      // kDpTilesPerSubmit tiles, q11 = static-cost pass + cost tables + second pass.
      submit([&](VkCommandBuffer cmd) {
        if (sc) {
          mf.record_index(cmd, in_a + bs, len);
          stamp(cmd, kStIndex);
          mf.record_candidates(cmd, in_a + bs, len, mp, 0, len, cands.address, ccounts.address);
        } else {
          mf.record_candidates(cmd, in_a, n, mp, bs, bs + len, cands.address, ccounts.address);
        }
        stamp(cmd, kStCands);
        if (o.long_matches) record_long_matches(cmd, bs, len, sc ? bs + len : n, sc, window, kK, o);
        stamp(cmd, kStLongMatch);
        if (o.dictionary) dm.record(cmd, in_a + bs, len, dcands.address);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStDict);
      });
      ZopfliDpArgs da;
      da.n = len;
      da.K = kK;
      da.cand_base = 0;
      da.cand_end = len;
      da.window = window;
      da.max_zopfli_len = o.quality >= 11 ? VBR_ZP_MAXZ_Q11 : VBR_ZP_MAXZ_Q10;
      da.region_tiles = o.zopfli_region_tiles != 0 ? o.zopfli_region_tiles : VBR_ZP_DEFAULT_REGION_TILES;
      da.abs_base = bs;
      da.back_base = sc ? 0u : bs;
      da.short_mask = o.short_mask;
      da.data = in_a;
      da.cands = cands.address;
      da.dcands = o.dictionary ? dcands.address : 0;
      ZopfliFinishArgs fa;
      fa.n = len;
      fa.region_tiles = da.region_tiles;
      fa.window = window;
      fa.abs_base = bs;
      fa.data = in_a + bs;
      fa.tokens = tokens.address;
      fa.lits = lits.address;
      fa.counts = qc;
      const uint32_t nt = ZopfliParser::tiles(len);
      const int passes = o.quality >= 11 ? 2 : 1;
      if (o.calibrate_costs) {
        // Cost calibration: the q9 lazy parse of the block, its region histograms -> cost
        // tables for the first DP pass (instead of the static libbrotli estimates).
        submit([&](VkCommandBuffer cmd) {
          M3ScorePush sp{cands.address, ccounts.address, dcands.address,
                         parser->best_score().address, parser->best_len().address,
                         parser->best_key().address, len, kK, sc ? 0u : bs, bs, window,
                         o.dictionary ? 1u : 0u};
          dispatch(cmd, p_score, &sp, len);
          Context::cmd_barrier(cmd);
          Q9ParseArgs pa;
          pa.n = len;
          pa.data = in_a + bs;
          pa.tokens = tokens.address;
          pa.lits = lits.address;
          pa.counts = qc;
          parser->record_parse(cmd, pa);
          vkCmdFillBuffer(cmd, zparser->hist_buf().buffer, 0, VK_WHOLE_SIZE, 0);
          Context::cmd_barrier(cmd);
          const ZpTokHistPush hp{tokens.address, lits.address, qc,
                                 zparser->hist_buf().address, window, bs, da.region_tiles, 0};
          uint32_t gx = 0, gy = 0;
          GpuScan::grid_for((uint64_t(q9_token_cap(len)) + 255) / 256, gx, gy);
          Context::cmd_dispatch(cmd, p_tokhist, &hp, gx, gy);
          Context::cmd_barrier(cmd);
          const uint32_t nreg = ZopfliParser::regions(len, da.region_tiles);
          const ZpCalCostsPush cp{zparser->hist_buf().address, zparser->cost_buf().address, nreg,
                                  o.calibrate_mix};
          GpuScan::grid_for(nreg, gx, gy);
          Context::cmd_dispatch(cmd, p_calcosts, &cp, gx, gy);
          Context::cmd_barrier(cmd);
          stamp(cmd, kStParse);
        });
      }
      for (int pass = 1; pass <= passes; ++pass) {
        da.use_costs = pass == 2 || o.calibrate_costs;
        for (uint32_t t0 = 0; t0 < nt; t0 += kDpTilesPerSubmit) {
          da.tile_begin = t0;
          da.tile_end = std::min(nt, t0 + kDpTilesPerSubmit);
          submit([&](VkCommandBuffer cmd) {
            zparser->record_dp(cmd, da);
            stamp(cmd, kStZopfliDp);
          });
        }
        if (pass < passes) {
          fa.collect_hist = true;
          submit([&](VkCommandBuffer cmd) {
            zparser->record_finish(cmd, fa);
            stamp(cmd, kStZopfliFinish);
            if (o.pass2_mix > 0.0f) {
              const uint32_t nreg = ZopfliParser::regions(len, da.region_tiles);
              const ZpCalCostsPush cp{zparser->hist_buf().address, zparser->cost_buf().address,
                                      nreg, o.pass2_mix};
              uint32_t gx = 0, gy = 0;
              GpuScan::grid_for(nreg, gx, gy);
              Context::cmd_dispatch(cmd, p_calcosts, &cp, gx, gy);
              Context::cmd_barrier(cmd);
            } else {
              zparser->record_costs(cmd, len, da.region_tiles);
            }
            stamp(cmd, kStZopfliCosts);
          });
        }
      }
      fa.collect_hist = false;
      submit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, dscan.buffer, 0, (VkDeviceSize(cap) + 1) * 4, 0);
        vkCmdFillBuffer(cmd, mode_hist.buffer, 0, VK_WHOLE_SIZE, 0);
        zparser->record_finish(cmd, fa);
        const ZpMergePush zm{tokens.address, qc};
        uint32_t gx = 0, gy = 0;
        GpuScan::grid_for((uint64_t(cap) + 255) / 256, gx, gy);
        Context::cmd_dispatch(cmd, p_zmerge, &zm, gx, gy);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStZopfliFinish);
        record_tail(cmd);
      });
    }
    M5AInfo a{};
    ctx.download(ainfo, &a, sizeof(a));
    if (!o.distance_params && (a.npostfix != 0 || a.ndirect != 0)) {
      throw std::runtime_error("Compressor: distance parameters chosen while disabled");
    }
    if (a.num_lits > len || a.num_cmds > cap || a.num_dists > a.num_cmds || a.num_cmds == 0) {
      throw std::runtime_error("Compressor: inconsistent phase-A counts in block " + std::to_string(b));
    }
    st.npostfix_blocks += a.npostfix != 0 ? 1u : 0u;
    st.ndirect_blocks += a.ndirect != 0 ? 1u : 0u;
    ++st.ctx_mode_blocks[a.ctx_mode & 3];

    // ---- block splits (host-orchestrated BlockSplitter runs) ---------------------------------
    const auto t_split = std::chrono::steady_clock::now();
    HostSplit sp[3];
    // Self-contained blocks: the literals at block positions 0 and 1 have context bytes from
    // before the block, which an isolated decoder does not have. They form a block of their own
    // type 0 whose context map entries all point at tree 0 (context-free).
    const uint32_t k0 = sc ? std::min<uint32_t>(2u, std::min(a.first_lit_run, a.num_lits)) : 0u;
    {
      HostSplit& s = sp[0];
      const uint32_t rest = a.num_lits - k0;
      if (k0 > 0) {
        s.start = {0};
        s.len = {k0};
        s.type = {0};
        s.ntypes = 1;
      }
      bool done = false;
      if (rest > 0 && o.block_split) {
        Buffer sub = lsym;
        sub.address += VkDeviceSize(k0) * 2;
        sub.size -= VkDeviceSize(k0) * 2;
        BlockSplitOptions bo;
        bo.alphabet_size = 256;
        const BlockSplitResult r = splitter.run(sub, rest, bo);
        if (r.num_types + (k0 > 0 ? 1u : 0u) <= 256u) {
          to_host_split(s, r, k0, k0 > 0 ? 1u : 0u);
          done = true;
        }
      }
      if (!done) {
        if (k0 > 0 && rest > 0) {
          s.start.push_back(k0);
          s.len.push_back(rest);
          s.type.push_back(1);
          s.ntypes = 2;
        } else if (k0 == 0) {
          s.single(a.num_lits);
        }
      }
    }
    if (o.block_split) {
      BlockSplitOptions bo;
      bo.alphabet_size = 704;
      to_host_split(sp[1], splitter.run(csym, a.num_cmds, bo), 0, 0);
      if (a.num_dists > 0) {
        bo.alphabet_size = a.dist_alphabet;
        to_host_split(sp[2], splitter.run(dsym, a.num_dists, bo), 0, 0);
      }
    }
    if (sp[1].start.empty()) sp[1].single(a.num_cmds);
    if (sp[2].start.empty()) sp[2].single(a.num_dists);
    st.split_ms += ms_since(t_split);
    for (int k = 0; k < 3; ++k) {
      st.block_types[k] += sp[k].ntypes;
      st.block_switches[k] += uint32_t(sp[k].start.size()) - 1;
    }

    // ---- literal context map --------------------------------------------------------------------
    const auto t_cl = std::chrono::steady_clock::now();
    const uint32_t ntl = sp[0].ntypes;
    lit_map.assign(size_t(ntl) * 64, 0);
    uint32_t lit_trees = 1;
    if (!o.context_modeling) {
      for (uint32_t t = 0; t < ntl; ++t) {
        for (uint32_t c = 0; c < 64; ++c) lit_map[t * 64 + c] = t;
      }
      lit_trees = ntl;
    } else if (a.num_lits > k0) {
      // Plan with a provisional map so m5_ctxhist can read cat[0] / ctx_mode / num_lits.
      dist_map.assign(4, 0);
      plan_block(plan, a, len, sp, lit_map, 1, dist_map, 1);
      ensure(desc, VBR_M5_DESC_BYTES + plan.area.size() * 4);
      ensure(chist, VkDeviceSize(ntl) * 64 * 256 * 4);
      sync_bufs();
      ctx.upload(desc, &plan.d, sizeof(M5Desc));
      ctx.upload(desc, plan.area.data(), plan.area.size() * 4, VBR_M5_DESC_BYTES);
      M5Push cp = mpush;
      cp.p0 = k0;
      submit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, chist.buffer, 0, VkDeviceSize(ntl) * 64 * 256 * 4, 0);
        vkCmdFillBuffer(cmd, ctot.buffer, 0, VkDeviceSize(ntl) * 64 * 4, 0);
        Context::cmd_barrier(cmd);
        dispatch(cmd, p_ctxhist, &cp, a.num_lits - k0);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStCtxHist);
      });
      ctot_h.resize(size_t(ntl) * 64);
      ctx.download(ctot, ctot_h.data(), ctot_h.size() * 4);
      std::vector<uint32_t> idx;
      for (uint32_t h = (k0 > 0 ? 64u : 0u); h < ntl * 64; ++h) {
        if (ctot_h[h] != 0) idx.push_back(h);
      }
      const HistClusterResult cr = splitter.cluster(chist, idx, 256);
      lit_trees = std::max<uint32_t>(cr.num_clusters, 1);
      for (size_t i = 0; i < idx.size(); ++i) lit_map[idx[i]] = cr.cluster_of[i];
      // Empty contexts copy their predecessor in the type (cheap MTF/RLE runs).
      for (uint32_t t = (k0 > 0 ? 1u : 0u); t < ntl; ++t) {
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
      ++st.clustered_blocks;
    }
    st.lit_trees += lit_trees;
    // Distance context map: trivial (tree = block type).
    const uint32_t ntd = sp[2].ntypes;
    dist_map.assign(size_t(ntd) * 4, 0);
    for (uint32_t t = 0; t < ntd; ++t) {
      for (uint32_t c = 0; c < 4; ++c) dist_map[t * 4 + c] = t;
    }
    st.cluster_ms += ms_since(t_cl);

    // ---- phase C: prefix codes, header, command stream, bits ------------------------------------
    plan_block(plan, a, len, sp, lit_map, lit_trees, dist_map, ntd);
    const uint32_t ne = plan.num_entries;
    ensure(desc, VBR_M5_DESC_BYTES + plan.area.size() * 4);
    ensure(entries, VkDeviceSize(ne) * sizeof(BitpackEntry));
    ensure(bp_scratch, BitPackerGpu::scratch_bytes(ne));
    sync_bufs();
    ctx.upload(desc, &plan.d, sizeof(M5Desc));
    ctx.upload(desc, plan.area.data(), plan.area.size() * 4, VBR_M5_DESC_BYTES);
    ctx.upload(hjobs, plan.hj.data(), plan.hj.size() * sizeof(HuffmanJob));
    ctx.upload(tsjobs, plan.tj.data(), plan.tj.size() * sizeof(TreeSerJob));
    const uint32_t hsyms = plan.hj.back().counts_offset + VBR_TREESER_MAX_ALPHABET;
    submit([&](VkCommandBuffer cmd) {
      vkCmdFillBuffer(cmd, counts.buffer, 0, std::min<VkDeviceSize>(VkDeviceSize(hsyms) * 4, counts.size), 0);
      vkCmdFillBuffer(cmd, entries.buffer, 0, VkDeviceSize(ne) * sizeof(BitpackEntry), 0);
      Context::cmd_barrier(cmd);
      dispatch(cmd, p_hist, &mpush, std::max(a.num_lits, cap));
      Context::cmd_dispatch(cmd, p_cmap, &mpush, 2);
      Context::cmd_barrier(cmd);
      if (o.optimize_histograms) {
        const uint32_t ntrees = lit_trees + sp[1].ntypes + ntd;
        Context::cmd_dispatch(cmd, p_rleopt, &mpush, (ntrees + 63) / 64);
        Context::cmd_barrier(cmd);
      }
      stamp(cmd, kStHist);
      HuffmanBuilderGpu::Args ha;
      ha.counts = counts.address;
      ha.jobs = hjobs.address;
      ha.depths = depths.address;
      ha.codes = codes.address;
      ha.results = hres.address;
      ha.num_jobs = plan.d.num_jobs;
      huff.record(cmd, ha);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStHuffman);
      const uint32_t nhdr = std::max({plan.d.num_jobs, plan.d.map[0].size, plan.d.map[1].size});
      dispatch(cmd, p_header, &mpush, nhdr);
      Context::cmd_barrier(cmd);
      TreeSerializerGpu::Args ta;
      ta.lengths = depths.address;
      ta.jobs = tsjobs.address;
      ta.entries = entries.address;
      ta.results = tsres.address;
      ta.num_jobs = plan.d.num_jobs;
      treeser.record(cmd, ta);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStTrees);
      dispatch(cmd, p_emit, &mpush, a.num_cmds);
      stamp(cmd, kStEmit);
      dispatch(cmd, p_emitlit, &mpush, a.num_lits);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStEmitLit);
      BitPackerGpu::Args ba;
      ba.entries = entries.address;
      ba.num_entries = ne;
      ba.scratch = bp_scratch.address;
      ba.out = bits.address + uint64_t(word_off[b]) * 4;
      ba.out_capacity_words = bit_words(len);
      ba.initial_bit_offset = 0;
      ba.status = status.address + uint64_t(b) * sizeof(BitpackStatus);
      bitpack.record(cmd, ba);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStBitpack);
      M3BlockFinPush fp{status.address, states.address, metas.address, info.address, b, nb,
                        sc ? 1u : 0u, 0};
      Context::cmd_dispatch(cmd, p_blockfin, &fp, 1);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStBlockFin);
    });
    // Error reports of this block (small downloads).
    {
      std::vector<TreeSerResult> tr(plan.d.num_jobs);
      ctx.download(tsres, tr.data(), sizeof(TreeSerResult) * tr.size());
      for (const TreeSerResult& r : tr) {
        if (r.flags & (VBR_TREESER_FLAG_ERROR | VBR_TREESER_FLAG_OVERFLOW)) {
          throw std::runtime_error("Compressor: tree serializer error in block " + std::to_string(b));
        }
      }
    }
  }

  // ---- stream layout + concatenation ---------------------------------------------------------
  submit([&](VkCommandBuffer cmd) {
    M3LayoutPush lyp{info.address, status.address, runs.address, out.address,
                     result.address, bits.address, in_a, o.lgwin, sc ? 1u : 0u, nb, 0};
    Context::cmd_dispatch(cmd, p_layout, &lyp, 1);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStLayout);
    if (nb > 0) {
      uint32_t max_words = 0;
      for (uint32_t k = 0; k < nb; ++k) max_words = std::max(max_words, bit_words(info_h[4 * k + 1]));
      M3ConcatPush cp{runs.address, out.address, nb, 0};
      Context::cmd_dispatch(cmd, p_concat, &cp,
                            std::clamp<uint32_t>((max_words + 255) / 256, 1, 65535), nb);
      Context::cmd_barrier(cmd);
      stamp(cmd, kStConcat);
    }
  });
  st.gpu_ms = ms_since(t_gpu);

  // ---- read back -------------------------------------------------------------------------------
  const auto t_dn = std::chrono::steady_clock::now();
  uint32_t res[4] = {};
  ctx.download(result, res, sizeof(res));
  if (VkDeviceSize(res[0]) > out_bytes) {
    throw std::runtime_error("Compressor: output size " + std::to_string(res[0]) +
                             " exceeds the buffer bound");
  }
  std::vector<uint8_t> br(res[0]);
  if (res[0]) ctx.download(out, br.data(), res[0]);
  st.download_ms = ms_since(t_dn);

  // Error reports + statistics (small downloads).
  if (nb > 0) {
    std::vector<CmdEncState> cs(nb);
    ctx.download(states, cs.data(), sizeof(CmdEncState) * nb);
    std::vector<uint32_t> inf(size_t(nb) * 4);
    ctx.download(info, inf.data(), inf.size() * 4);
    std::vector<Q9Counts> qc(nb);
    ctx.download(qcounts, qc.data(), sizeof(Q9Counts) * nb);
    for (uint32_t k = 0; k < nb; ++k) {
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
    const uint32_t perr = zq ? zparser->scan_error() : parser->scan_error();
    if (perr != 0 || enc->scan_error() != 0 || scan->last_error() != 0) {
      throw std::runtime_error("Compressor: GPU scan look-back failure (parser " +
                               std::to_string(perr) + " enc " + std::to_string(enc->scan_error()) +
                               " m5 " + std::to_string(scan->last_error()) + ")");
    }
  }
  st.total_ms = ms_since(t_start);
  if (stats) *stats = st;
  return br;
}

Compressor::Compressor(Context& ctx) : impl_(std::make_unique<Impl>(ctx)) {}

std::vector<std::pair<std::string, uint64_t>> Compressor::memory_report() const {
  std::vector<std::pair<std::string, uint64_t>> r;
  const Impl& m = *impl_;
  const std::pair<const char*, const Buffer*> own[] = {
      {"lk_a", &m.lk_a},       {"lv_a", &m.lv_a},         {"lk_b", &m.lk_b},
      {"lv_b", &m.lv_b},       {"lscr", &m.lscr},         {"input", &m.input},
      {"cands", &m.cands},     {"ccounts", &m.ccounts},   {"dcands", &m.dcands},
      {"tokens", &m.tokens},   {"lits", &m.lits},         {"ce_out", &m.ce_out},
      {"ce_scratch", &m.ce_scratch}, {"entries", &m.entries}, {"bp_scratch", &m.bp_scratch},
      {"csym", &m.csym},       {"ctok", &m.ctok},         {"dscan", &m.dscan},
      {"dsym", &m.dsym},       {"dctx", &m.dctx},         {"lsym", &m.lsym},
      {"lpp", &m.lpp},         {"mode_hist", &m.mode_hist}, {"dcost", &m.dcost},
      {"ainfo", &m.ainfo},     {"ctx_lut", &m.ctx_lut},   {"blen_tab", &m.blen_tab},
      {"chist", &m.chist},     {"ctot", &m.ctot},         {"desc", &m.desc},
      {"counts", &m.counts},   {"depths", &m.depths},     {"codes", &m.codes},
      {"hres", &m.hres},       {"hjobs", &m.hjobs},       {"tsjobs", &m.tsjobs},
      {"bufs", &m.bufs},       {"qcounts", &m.qcounts},   {"metas", &m.metas},
      {"states", &m.states},   {"status", &m.status},     {"info", &m.info},
      {"runs", &m.runs},       {"tsres", &m.tsres},       {"bits", &m.bits},
      {"out", &m.out},         {"result", &m.result}};
  for (const auto& [name, b] : own) r.emplace_back(std::string("Compressor.") + name, b->size);
  m.mf.memory_report(r, "MatchFinder.");
  m.dm.memory_report(r, "DictMatcher.");
  m.splitter.memory_report(r, "BlockSplitter.");
  if (m.parser) m.parser->memory_report(r, "Q9Parser.");
  if (m.zparser) m.zparser->memory_report(r, "ZopfliParser.");
  if (m.enc) r.emplace_back("CmdEncoder.scan_status", m.enc->device_bytes());
  if (m.scan) r.emplace_back("GpuScan(m5).status", m.scan->device_bytes());
  return r;
}

void Compressor::last_parse_output(std::vector<uint8_t>& tokens, std::vector<uint8_t>& lits) const {
  Impl& m = *impl_;
  tokens.clear();
  lits.clear();
  if (m.last_nb == 0) return;
  Q9Counts qc{};
  m.ctx.download(m.qcounts, &qc, sizeof(qc), VkDeviceSize(m.last_nb - 1) * sizeof(Q9Counts));
  tokens.resize(size_t(qc.num_tokens) * sizeof(BrotliToken));
  lits.resize(qc.num_literals);
  if (!tokens.empty()) m.ctx.download(m.tokens, tokens.data(), tokens.size());
  if (!lits.empty()) m.ctx.download(m.lits, lits.data(), lits.size());
}
Compressor::~Compressor() = default;

std::vector<uint8_t> Compressor::compress(std::span<const uint8_t> input, const Options& opts,
                                          Stats* stats) {
  return impl_->compress(input, opts, stats);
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
