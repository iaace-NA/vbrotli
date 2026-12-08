// vbr::Compressor — see compressor.h. Kernel contracts: src/shaders/compress/m3_*.comp.
#include "compressor.h"

#include "cmd_encoder.h"
#include "dict_matcher.h"
#include "entropy_gpu.h"
#include "match_finder.h"
#include "q9_parser.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "treeser_gpu.h"
#include "vbr_cmdenc_abi.h"
#include "vbr_entropy_abi.h"
#include "vbr_parse_abi.h"
#include "vbr_shared.h"
#include "vbr_treeser_abi.h"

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

struct M3HistPush {
  uint64_t lits, qcounts, results, hist;
  uint32_t cap, items;
};
static_assert(sizeof(M3HistPush) == 40);

struct M3HeaderPush {
  uint64_t entries, hres, tsjobs;
  uint32_t len, pad;
};
static_assert(sizeof(M3HeaderPush) == 32);

struct M3EmitPush {  // m3_emit.comp
  uint64_t tokens, results, meta, scratch, ci, codes, depths, entries;
  uint32_t cap, hdr;
};
static_assert(sizeof(M3EmitPush) == 72);

struct M3EmitLitPush {  // m3_emit_lit.comp
  uint64_t tokens, qcounts, lits, scratch, ci, codes, depths, entries;
  uint32_t cap, hdr;
};
static_assert(sizeof(M3EmitLitPush) == 72);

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

struct M3ConcatPush {
  uint64_t runs, out_words;
  uint32_t nblocks, pad;
};
static_assert(sizeof(M3ConcatPush) == 24);

// Entry layout of one meta-block (m3_header / tree_serialize / m3_emit).
constexpr uint32_t kLitTreeOff = 3;
constexpr uint32_t kLitTreeCap = VBR_TREESER_MAX_ENTRIES(256);
constexpr uint32_t kCmdTreeOff = kLitTreeOff + kLitTreeCap;
constexpr uint32_t kCmdTreeCap = VBR_TREESER_MAX_ENTRIES(704);
constexpr uint32_t kDistAlphabet = 64;  // 16 + NDIRECT(0) + (24 << (NPOSTFIX(0) + 1))
constexpr uint32_t kDistTreeOff = kCmdTreeOff + kCmdTreeCap;
constexpr uint32_t kDistTreeCap = VBR_TREESER_MAX_ENTRIES(kDistAlphabet);
constexpr uint32_t kHdr = kDistTreeOff + kDistTreeCap;  // 1084
static_assert(kHdr == 1084);

constexpr uint32_t kSubmitBytes = 2u << 20;  // input bytes per submission (amdgpu job-timeout guard)
constexpr uint32_t kSubmitBlocks = 16;        // meta-blocks per submission (small block sizes)
constexpr uint32_t kK = 4, kR = 16;          // q9 match finder (PLAN.md §5)
// Match length cap. The match finder compares every position of a long repeat up to this many
// bytes (an all-zero input costs n * max_len byte compares), so it is capped well below 65535;
// longer repeats become several copy commands (a few bits each).
constexpr uint32_t kMaxMatchLen = 16384;
constexpr uint32_t kRingStart[4] = {4u, 11u, 15u, 16u};
// Self-contained blocks: ring values no distance can equal (and d + 3 - r never in [0, 7)), so
// the encoder only uses short codes for distances pushed inside the block.
constexpr uint32_t kRingNone[4] = {0x7FFFFF00u, 0x7FFFFF40u, 0x7FFFFF80u, 0x7FFFFFC0u};

uint32_t entry_count(uint32_t len) { return kHdr + 5u * q9_token_cap(len) + len; }
uint32_t bit_words(uint32_t len) { return (len + 3u) / 4u + 64u; }

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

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
    std::vector<uint64_t> t(stages_.size());
    if (t.empty()) return;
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
  static const char* names[kNumStages] = {"index", "candidates", "dictionary", "score", "q9 parse",
                                          "tokfix", "cmd encode", "histograms", "huffman",
                                          "header+trees", "emit cmds", "emit literals", "bitpack",
                                          "blockfin", "layout", "concat"};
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
  std::unique_ptr<Q9Parser> parser;
  std::unique_ptr<CmdEncoder> enc;
  uint32_t sized_block = 0;

  Pipeline p_score, p_tokfix, p_hist, p_header, p_emit, p_emitlit, p_blockfin, p_layout,
      p_concat;

  // Per-block working buffers (reused block after block).
  Buffer input, cands, ccounts, dcands, tokens, lits, ce_out, ce_scratch, ci, hist, hjobs,
      depths, codes, hres, tsjobs, entries, bp_scratch;
  // Per-stream buffers (one slot per block).
  Buffer qcounts, metas, states, status, info, runs, tsres, bits, out, result;

  explicit Impl(Context& c)
      : ctx(c),
        tables(build_static_tables()),
        lut(build_prefix_code_lut()),
        mf(c),
        dm(c, tables),
        huff(c),
        treeser(c),
        bitpack(c) {
    auto mk = [&](const char* name, uint32_t bytes) {
      return ctx.create_compute_pipeline(shader_path(name), bytes);
    };
    p_score = mk("m3_score.spv", sizeof(M3ScorePush));
    p_tokfix = mk("m3_tokfix.spv", sizeof(M3TokFixPush));
    p_hist = mk("m3_hist.spv", sizeof(M3HistPush));
    p_header = mk("m3_header.spv", sizeof(M3HeaderPush));
    p_emit = mk("m3_emit.spv", sizeof(M3EmitPush));
    p_emitlit = mk("m3_emit_lit.spv", sizeof(M3EmitLitPush));
    p_blockfin = mk("m3_blockfin.spv", sizeof(M3BlockFinPush));
    p_layout = mk("m3_layout.spv", sizeof(M3LayoutPush));
    p_concat = mk("m3_concat.spv", sizeof(M3ConcatPush));

    // Constant job tables: histogram layout literal 0..256, command 256..960, distance 960..1024.
    const HuffmanJob hj[3] = {{0, 256, 15, 0}, {256, 704, 15, 256}, {960, kDistAlphabet, 15, 960}};
    hjobs = ctx.create_device_buffer(sizeof(hj));
    ctx.upload(hjobs, hj, sizeof(hj));
    const TreeSerJob tj[3] = {
        {0, 256, treeser_alphabet_bits(256), 0, kLitTreeOff, kLitTreeCap},
        {256, 704, treeser_alphabet_bits(704), 0, kCmdTreeOff, kCmdTreeCap},
        {960, kDistAlphabet, treeser_alphabet_bits(kDistAlphabet), 0, kDistTreeOff, kDistTreeCap}};
    tsjobs = ctx.create_device_buffer(sizeof(tj));
    ctx.upload(tsjobs, tj, sizeof(tj));
    hist = ctx.create_device_buffer(1024 * 4);
    depths = ctx.create_device_buffer(1024);
    codes = ctx.create_device_buffer(2048);
    hres = ctx.create_device_buffer(3 * sizeof(HuffmanResult));
    result = ctx.create_device_buffer(16);
  }

  ~Impl() {
    for (Buffer* b : {&input, &cands, &ccounts, &dcands, &tokens, &lits, &ce_out, &ce_scratch, &ci,
                      &hist, &hjobs, &depths, &codes, &hres, &tsjobs, &entries, &bp_scratch,
                      &qcounts, &metas, &states, &status, &info, &runs, &tsres, &bits, &out,
                      &result}) {
      ctx.destroy_buffer(*b);
    }
    for (Pipeline* p : {&p_score, &p_tokfix, &p_hist, &p_header, &p_emit, &p_emitlit, &p_blockfin,
                        &p_layout, &p_concat}) {
      ctx.destroy_pipeline(*p);
    }
  }

  void ensure(Buffer& b, VkDeviceSize bytes) {
    bytes = std::max<VkDeviceSize>((bytes + 255) & ~VkDeviceSize(255), 256);
    if (b.buffer != VK_NULL_HANDLE && b.size >= bytes) return;
    ctx.destroy_buffer(b);
    b = ctx.create_device_buffer(bytes);
  }

  void size_for_block(uint32_t blk) {
    if (sized_block < blk) {
      parser.reset();
      enc.reset();
      parser = std::make_unique<Q9Parser>(ctx, blk);
      enc = std::make_unique<CmdEncoder>(ctx, q9_token_cap(blk));
      sized_block = blk;
    }
    const uint32_t cap = q9_token_cap(blk);
    ensure(cands, VkDeviceSize(blk) * kK * 8 + 16);
    ensure(ccounts, VkDeviceSize(blk) + 16);
    ensure(dcands, VkDeviceSize(blk) * 8 + 16);
    ensure(tokens, VkDeviceSize(cap) * sizeof(BrotliToken));
    ensure(lits, VkDeviceSize(blk) + 16);
    ensure(ce_out, VkDeviceSize(cap) * sizeof(CmdEncResult));
    ensure(ce_scratch, CmdEncoder::scratch_bytes(cap));
    ensure(ci, (VkDeviceSize(cap) + 1) * 4);
    ensure(entries, VkDeviceSize(entry_count(blk)) * sizeof(BitpackEntry));
    ensure(bp_scratch, BitPackerGpu::scratch_bytes(entry_count(blk)));
  }

  static void dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* pc, uint64_t items) {
    const uint64_t groups = (items + 255) / 256;
    Context::cmd_dispatch(cmd, p, pc, uint32_t(std::clamp<uint64_t>(groups, 1, 65535)));
  }

  std::vector<uint8_t> compress(std::span<const uint8_t> in, const Options& o, Stats* stats);
};

std::vector<uint8_t> Compressor::Impl::compress(std::span<const uint8_t> in, const Options& o,
                                                Stats* stats) {
  const auto t_start = std::chrono::steady_clock::now();
  if (o.quality != 9) throw std::invalid_argument("Compressor: only quality 9 is implemented");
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

  // ---- buffers -------------------------------------------------------------------------------
  size_for_block(blk);
  ensure(input, VkDeviceSize(n) + 64);
  if (n > 0) mf.reserve(n);
  const VkDeviceSize nb1 = std::max<uint32_t>(nb, 1);
  ensure(qcounts, nb1 * sizeof(Q9Counts));
  ensure(metas, nb1 * sizeof(CmdEncMeta));
  ensure(states, nb1 * sizeof(CmdEncState));
  ensure(status, nb1 * sizeof(BitpackStatus));
  ensure(info, nb1 * 16);
  ensure(runs, nb1 * 24);
  ensure(tsres, nb1 * 3 * sizeof(TreeSerResult));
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
  mp.R = kR;
  mp.K = kK;
  mp.min_len = 4;
  const uint64_t in_a = input.address;
  std::unique_ptr<StageProfiler> prof;
  if (o.profile) prof = std::make_unique<StageProfiler>(ctx, 65536);
  auto stamp = [&](VkCommandBuffer cmd, uint32_t s) {
    if (prof) prof->stamp(cmd, s);
  };

  auto record_block = [&](VkCommandBuffer cmd, uint32_t b) {
    const uint32_t bs = info_h[4 * b], len = info_h[4 * b + 1];
    const uint32_t cap = q9_token_cap(len);
    const uint32_t ne = entry_count(len);
    const uint64_t qc = qcounts.address + uint64_t(b) * sizeof(Q9Counts);
    vkCmdFillBuffer(cmd, hist.buffer, 0, VK_WHOLE_SIZE, 0);
    vkCmdFillBuffer(cmd, entries.buffer, 0, VkDeviceSize(ne) * 8, 0);
    // Candidates.
    if (sc) {
      mf.record_index(cmd, in_a + bs, len);
      stamp(cmd, kStIndex);
      mf.record_candidates(cmd, in_a + bs, len, mp, 0, len, cands.address, ccounts.address);
    } else {
      mf.record_candidates(cmd, in_a, n, mp, bs, bs + len, cands.address, ccounts.address);
    }
    stamp(cmd, kStCands);
    if (o.dictionary) dm.record(cmd, in_a + bs, len, dcands.address);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStDict);
    // Score + parse in the block frame.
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
    M3TokFixPush tf{tokens.address, qc, cap, bs, len, 0};
    dispatch(cmd, p_tokfix, &tf, cap);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStTokFix);
    // Command / distance symbols.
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
    // Histograms -> Huffman codes -> header + trees.
    M3HistPush hp{lits.address, qc, ce_out.address, hist.address, cap, std::max(len, cap)};
    dispatch(cmd, p_hist, &hp, std::max(len, cap));
    Context::cmd_barrier(cmd);
    stamp(cmd, kStHist);
    HuffmanBuilderGpu::Args ha;
    ha.counts = hist.address;
    ha.jobs = hjobs.address;
    ha.depths = depths.address;
    ha.codes = codes.address;
    ha.results = hres.address;
    ha.num_jobs = 3;
    huff.record(cmd, ha);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStHuffman);
    M3HeaderPush hdp{entries.address, hres.address, tsjobs.address, len, 0};
    Context::cmd_dispatch(cmd, p_header, &hdp, 1);
    Context::cmd_barrier(cmd);
    TreeSerializerGpu::Args ta;
    ta.lengths = depths.address;
    ta.jobs = tsjobs.address;
    ta.entries = entries.address;
    ta.results = tsres.address + uint64_t(b) * 3 * sizeof(TreeSerResult);
    ta.num_jobs = 3;
    treeser.record(cmd, ta);
    if (prof) {
      Context::cmd_barrier(cmd);
      stamp(cmd, kStTrees);
    }
    // Command stream entries.
    M3EmitPush ep{tokens.address, ce_out.address, eb.meta, ce_scratch.address, ci.address,
                  codes.address, depths.address, entries.address, cap, kHdr};
    dispatch(cmd, p_emit, &ep, cap);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStEmit);
    M3EmitLitPush lp{tokens.address, qc, lits.address, ce_scratch.address, ci.address,
                     codes.address, depths.address, entries.address, cap, kHdr};
    dispatch(cmd, p_emitlit, &lp, len);
    Context::cmd_barrier(cmd);
    stamp(cmd, kStEmitLit);
    // Bits of the block.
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
  };

  uint32_t b = 0;
  bool first = true;
  while (first || b < nb) {
    const uint32_t b0 = b;
    uint32_t bytes = 0;
    while (b < nb && (b == b0 || (bytes + info_h[4 * b + 1] <= kSubmitBytes &&
                                   b - b0 < kSubmitBlocks))) {
      bytes += info_h[4 * b + 1];
      ++b;
    }
    const bool last = (b == nb);
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      if (prof) prof->begin(cmd);
      if (first) {
        vkCmdFillBuffer(cmd, bits.buffer, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0);
        if (!sc && n > 0) mf.record_index(cmd, in_a, n);
        Context::cmd_barrier(cmd);
        stamp(cmd, kStIndex);
      }
      for (uint32_t k = b0; k < b; ++k) record_block(cmd, k);
      if (last) {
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
      }
    });
    ++st.submissions;
    if (prof) prof->collect(st.stage_ms);
    first = false;
  }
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
    std::vector<TreeSerResult> tr(size_t(nb) * 3);
    ctx.download(tsres, tr.data(), sizeof(TreeSerResult) * tr.size());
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
      for (int j = 0; j < 3; ++j) {
        if (tr[3 * k + j].flags & (VBR_TREESER_FLAG_ERROR | VBR_TREESER_FLAG_OVERFLOW)) {
          throw std::runtime_error("Compressor: tree serializer error in block " +
                                   std::to_string(k));
        }
      }
      st.uncompressed_blocks += inf[4 * k + 3] != 0 ? 1u : 0u;
      st.tokens += qc[k].num_tokens;
      st.literals += qc[k].num_literals;
      st.copies += qc[k].num_copies;
    }
    if (parser->scan_error() != 0 || enc->scan_error() != 0) {
      throw std::runtime_error("Compressor: GPU scan look-back failure");
    }
  }
  st.total_ms = ms_since(t_start);
  if (stats) *stats = st;
  return br;
}

Compressor::Compressor(Context& ctx) : impl_(std::make_unique<Impl>(ctx)) {}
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
  const uint64_t per_entry =
      sizeof(VbrIndexEntry) + (idx.header.version == VBR_INDEX_VERSION_1 ? 0 : sizeof(uint32_t));
  if (idx.header.magic != VBR_INDEX_MAGIC ||
      (idx.header.version != VBR_INDEX_VERSION && idx.header.version != VBR_INDEX_VERSION_1) ||
      idx.header.lgwin != lgwin ||
      uint64_t(len) != sizeof(VbrIndexHeader) + uint64_t(idx.header.count) * per_entry) {
    return std::nullopt;
  }
  idx.entries.resize(idx.header.count);
  for (uint32_t k = 0; k < idx.header.count; ++k) {
    const uint8_t* e = p + 16 + 16 * size_t(k);
    idx.entries[k] = {le32(e), le32(e + 4), le32(e + 8), le32(e + 12)};
  }
  return idx;
}

}  // namespace vbr
