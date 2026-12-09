// vbr::Compressor — GPU Brotli compressor (quality 9 lazy parse or quality 10 / 11 optimal parse,
// + Milestone 5 entropy coding): input bytes -> complete RFC 7932 .br stream. Built as the
// static lib vbr_compress (tests/compress).
//
// Everything after the input upload runs on the GPU; the CPU orchestrates (a few submissions
// per meta-block, see below), sizes buffers and reads back small per-block summaries.
// Submissions are queued (Context::submit_queued, timeline semaphore; each command buffer stays
// short so the GPU can switch between them): the host waits only where it reads back (the index's
// heavy counts when candidate ranges are cut by them, the analysis info after the tail, each
// block-split / cluster step, the context totals, the tree-serializer results and the finished
// streams' summaries after phase C, the output download).
//
//   once   MatchFinder index over the whole input (radix-sorted 4-byte buckets)
//          [self-contained: per meta-block index instead, so no reference leaves the block]
//   per meta-block b (block start bs, length len <= block_size):
//   phase A (one submission)
//     MatchFinder candidates [bs, bs+len) (R = 16, K = 4)    DictMatcher on the block
//     q9:  m3_score   best reference per position (block frame; refs may reach before bs)
//          Q9Parser   lazy parse -> BrotliToken[] + LiteralBuf (block frame)
//     q10 / q11 (instead, several submissions): ZopfliParser (tests/zopfli, design in
//          vbr_zopfli_abi.h) over the block frame: tiled shortest-path DP with the full
//          4-entry distance ring and all 16 short codes, references may reach before bs
//          (abs_base / back_base; not in self-contained mode); the DP runs in submissions of
//          kDpTilesPerSubmit 2 KiB tiles (VBR_ZP_TILE); q11 = calibrated pass, cost tables from its
//          histograms, second pass. One DP per meta-block (not one over the whole input):
//          bounded memory, the candidates are reused by both q11 passes, and the only loss is
//          one extra seam (an unrooted ring) per meta-block.
//          Candidates: MatchFinder (R = 512, q11: 2048) extended by a 12-byte-hash long-match
//          index over [bs - window, bs + len) (zp_lkeys / RadixSortGpu / zp_lmatch); copies
//          of 2-3 bytes (16 short codes + explicit distances 1..16) in the DP.
//          Cost calibration (Options::calibrate_costs): the q9 lazy parse of the block
//          (m3_score + Q9Parser), its region histograms (zp_tokhist) -> first-pass cost tables
//          (zp_calcosts: literal costs from the q9 literals, command / distance costs a mixture
//          of the q9 statistics and the static libbrotli model); q11 adds the second pass.
//          zp_merge joins back-to-back copies with the same distance (tile seams).
//     m3_tokfix       absolute out_offset + padding to the fixed token capacity
//     CmdEncoder      command / distance symbols (NPOSTFIX = NDIRECT = 0), ring_init chained
//                     across blocks on the GPU
//     m5_prep / m5_lit / GpuScan / m5_dparam / m5_achoose / m5_drewrite
//                     per-command and per-literal symbol streams, literal context bytes, the
//                     literal context mode (LSB6 / MSB6 / UTF8 / signed, cheapest estimate) and
//                     NPOSTFIX / NDIRECT (64 candidates, cheapest estimate; distances re-encoded)
//   block splitting (vbr::BlockSplitter, GPU, its own submissions): literals, insert-and-copy
//     commands and distances are split into block types independently
//   literal context modeling: m5_ctxhist histograms per (literal block type, context id),
//     clustered into <= 256 literal trees with BlockSplitter::cluster (same PopulationCost
//     greedy clustering) -> literal context map; distance context map trivial (tree = type)
//   phase C (one submission)
//     m5_hist + m5_cmap     histograms of every prefix code; context maps MTF + RLE coded
//     m5_rleopt             libbrotli BrotliOptimizeHistograms (RLE-friendly literal, command,
//                           distance counts before the Huffman build; Options::optimize_histograms)
//     HuffmanBuilderGpu     all codes (trees, block-type / block-count codes, context-map codes)
//     m5_header             header fields (block-split headers, NPOSTFIX/NDIRECT, CMODEs,
//                           context maps) as BitpackEntry
//     TreeSerializerGpu     every prefix code as BitpackEntry
//     m5_emit / m5_emit_lit command, extra-bit, distance, literal and block-switch entries in
//                           RFC order (fixed layout, vbr_m5_abi.h)
//     BitPackerGpu          the block's bits into its own region
//     m3_blockfin           compressed vs. uncompressed decision, next block's distance ring
//   once   m3_layout (stream header, [index metadata block], per-block offsets, uncompressed
//          headers, alignment, final ISLAST) -> m3_concat (bit-shifted copy of every block)
// Self-contained blocks: the literals at block positions 0 and 1 (whose context bytes lie
// before the block) get a literal block type of their own that maps every context to tree 0.
//
// Milestone 7 Phase A-lite: every call runs as size-sorted WAVES of W streams (compress() = a
// wave of 1; compress_batch below). Per wave: one submission with the upload copy (inputs packed
// into one DEVICE_LOCAL buffer) + zeroing, the match index, then per meta-block round (all
// streams in lock step): candidates / long matches + dictionary (stream groups of <= 2 MiB per
// submission), q9 score + parse or the q10 / q11 calibration (shared Q9Parser, stream after
// stream), the DP (<= 512 tiles per submission over the wave), finish + tokfix + command
// encoding + analysis -> one readback of every stream's M5AInfo; block splitting of literals /
// commands / distances of all streams as lock-step BlockSplitJobs (one submission + host round
// trip per step for the whole wave), the context-histogram submission + lock-step clustering;
// phase C (histograms, rle-opt, Huffman, header + trees, emit, bitpack, blockfin) and, for the
// streams that end, layout + concat + their final readbacks in ONE submission; finally one
// download of all outputs. Every stage is recorded stage-major across the wave's streams
// (Context::begin_capture / replay: no barriers between streams). Per-stream working sets live
// in wave slots with lifetime aliasing (see compressor.cpp), ~110 B per input byte for a
// single-meta-block stream. Output is bit-identical to the per-stream pipeline above.
#pragma once

#include "vbr_index_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

class Compressor {
 public:
  struct Options {
    int quality = 9;                 // 9 (lazy parse), 10 / 11 (optimal parse, see below)
    uint32_t lgwin = 22;             // window bits, 10..24
    uint32_t block_size = 2u << 20;  // meta-block size, multiple of 4096, 4096..2^24 (2 MiB: M7
                                     // Phase D stage C default; was 1 MiB)
    bool self_contained = false;     // independent, byte-aligned, indexed meta-blocks
    bool dictionary = true;          // static-dictionary references
    bool profile = false;            // GPU timestamps per stage -> Stats::stage_ms
    // Milestone 5 entropy coding (each can be disabled for comparisons):
    bool block_split = true;         // block types for literals / commands / distances
    bool context_modeling = true;    // clustered literal context map (else 1 tree per type)
    bool distance_params = true;     // NPOSTFIX / NDIRECT selection (else 0 / 0)
    bool optimize_histograms = true; // libbrotli BrotliOptimizeHistograms (RLE-friendly counts)
    // q10 / q11: extend the match candidates with a 12-byte-hash long-match index.
    bool long_matches = true;
    // q10 / q11: long matches only for streams of at least this many bytes (0 = every stream);
    // decided per stream, so a batch can mix both. Unset = quality default (q10: 2 MiB, q11: 0).
    std::optional<uint32_t> long_match_min_bytes;
    // Tuning (0 = quality default): match-finder neighbours examined per position (q9: 16,
    // q10: 64, q11: 512), and same-hash occurrences examined by the long-match index (q10: 256,
    // q11: 1024).
    uint32_t match_r = 0;
    uint32_t long_match_r = 0;
    uint32_t zopfli_region_tiles = 0;  // cost-model region in VBR_ZP_TILE tiles (0 = 256 KiB)
    // q10 / q11 copies of 2-3 bytes: allowed candidates (bit i < 16: short distance code i,
    // bit 16 + k: explicit distance 1 + k); 0 = none. Unset = quality default (q10: none,
    // q11: all 0xFFFFFFFF).
    std::optional<uint32_t> short_mask;
    // q10 / q11: first DP pass with cost tables from the q9 parse's statistics (else the static
    // libbrotli pass-1 estimates).
    bool calibrate_costs = true;
    float calibrate_mix = 0.5f;  // weight of the static model in the calibrated command /
                                 // distance costs
    float pass2_mix = 0.0f;      // q11 pass 2: same mixture (0 = libbrotli SetCost)
    // compress_batch: streams per wave; always reduced to what fits the device memory budget at
    // the wave's largest stream (down to 1). 0 = automatic: at q10 / q11 when the tiles-in-flight
    // DP kernel is selectable (zopfli_tt auto), as many size-sorted streams (<= kMaxAutoWave) as
    // reach kTtTilesInFlight DP tiles per meta-block round (~8 streams of 1 MiB, ~24 of 350 KiB);
    // else kDefaultWave (8).
    uint32_t wave_size = 0;
    // ---- Tuning / diagnostic knobs (Milestone 7 Phase B). 0 / false / unset = the quality
    // default (PLAN.md "Phase B defaults"). ----
    // Match-finder candidates per position (1..8; capped at the slot's K: 8, 4 for meta-blocks
    // above 4 MiB; 0 = 4 at q10, the slot's K at q9 / q11).
    uint32_t match_k = 0;
    // q10 / q11 DP: candidate lengths above it get one edge instead of one per length, ring probes
    // stop there (4..511; 0 = 64 at q10, 150 at q11).
    uint32_t max_zopfli_len = 0;
    // q10 / q11 DP passes (1..3; 0 = 1 at q10, 2 at q11). Pass k > 1 uses the cost tables from the
    // histograms of pass k - 1 (zopfli_costs, or zp_calcosts with pass2_mix).
    uint32_t zopfli_passes = 0;
    // ZopfliParser shader variant (vbr::ZopfliVariant; only the compiled combinations exist):
    // DP tile / warm-up (0 = VBR_ZP_TILE / VBR_ZP_WARM; the default cost region of 128 x 2 KiB
    // tiles is rescaled to the tile), NCACHE edges per lane (0 = 2; 128 lanes per DP node), edge
    // counters (BatchStats::zp_counters, vbr::ZopfliDpCounter).
    uint32_t zopfli_tile = 0;
    uint32_t zopfli_warm = 0;
    uint32_t zopfli_ncache = 0;
    bool zopfli_counters = false;
    // M7 Phase D track 2: the tile-per-subgroup DP kernel zopfli_dp_tt (vbr::ZopfliVariant::tt;
    // bit-exact with zopfli_dp, no barriers / atomics, fast only with thousands of tiles in
    // flight). zopfli_tt = kZopfliTtAuto (the default): per DP submission, zopfli_dp_tt with
    // kTtAutoLanes lanes per tile when the submission's tiles (all streams of the wave, one
    // meta-block round) reach zopfli_tt_min_tiles and the device / tt scratch budget allow it,
    // else zopfli_dp (zopfli_dp_fast); only for the default geometry / NCACHE without counters,
    // zopfli_prof, zopfli_litctx or an explicit zopfli_dp_fast. 0 = never (zopfli_dp only);
    // 1 / 4 / 8 = always zopfli_dp_tt with that many lanes per tile. zopfli_tt_wave = DP tiles per
    // zopfli_dp_tt submission over all streams of a wave (0 = kTtTilesPerSubmit); zopfli_tt_min_tiles
    // = the auto threshold (0 = kTtMinTilesQ10 / kTtMinTilesQ11).
    static constexpr uint32_t kZopfliTtAuto = 0xFFFFFFFFu;
    uint32_t zopfli_tt = kZopfliTtAuto;
    uint32_t zopfli_tt_wave = 0;
    uint32_t zopfli_tt_min_tiles = 0;
    // M7 Phase D stage C (opt-in, NOT bit-exact; default off): zopfli_tt_skip = long-match
    // interior skipping in zopfli_dp_tt (8 lanes) from this match length (0 = off): nodes inside a
    // match of length >= zopfli_tt_skip found at a fully evaluated node relax no out-edges (rounds
    // that run zopfli_dp are unaffected, so the bytes then depend on the kernel selection).
    // zopfli_tt_inflight = the auto-W target of DP tiles per meta-block round (0 = kTtTilesInFlight).
    uint32_t zopfli_tt_skip = 0;
    uint32_t zopfli_tt_skip_mode = 0;  // 0 full, 1 light: interior nodes keep their candidates' longest edges
    bool zopfli_tt_nokey = false;  // zopfli_dp_tt (8 lanes): cost-only relaxations, no tie-break key
    uint32_t zopfli_tt_inflight = 0;
    // M7 Phase D: zopfli_dp_fast = vbr::ZopfliFast mask of the bit-exact DP kernels (1 fused X
    // when short_mask == 0, 2 no s_dist / phase C, 4 per-subgroup ring probes, 8 wave-uniform
    // reads); kZopfliDpFastAuto (the default) = 9 (NOSHORT + UNI) when the DP runs the default
    // geometry / NCACHE without counters or zopfli_litctx on a device with subgroup sizes 8..128,
    // else 0 (the Phase B DP kernel). Every mask gives the same bytes. zopfli_prof = the DP's
    // per-phase clocks (BatchStats::zp_prof; needs VBR_SHADER_CLOCK=1).
    static constexpr uint32_t kZopfliDpFastAuto = 0xFFFFFFFFu;
    uint32_t zopfli_dp_fast = kZopfliDpFastAuto;
    uint32_t zopfli_prof = 0;  // 1 realtime clock, 2 subgroup cycle clock
    // Literal-cost ORACLE (diagnostic, q10 / q11 with >= 2 passes): DP passes >= 2 cost every
    // literal edge per position from context statistics of the previous pass's literals
    // (zp_ctxlit / zp_ctxcost -> zopfli_dp_lit): 0 = off (region order-0 tables), 1..4 = RFC 7932
    // literal context mode 0..3 (LSB6, MSB6, UTF8, signed) with 64 contexts, 5 = one context (the
    // order-0 control of the same code path). zopfli_litctx_alpha = prior weight (pseudo-counts).
    uint32_t zopfli_litctx = 0;
    float zopfli_litctx_alpha = 4.0f;
    // q10 / q11 block splitting (M7 Phase B): 0 = the micro-block splitter; 1 = the DP splitter
    // (unset = quality default: the DP splitter at q10 and q11)
    // (BlockSplitOptions::dp_passes_pre, libbrotli's FindBlocks recipe at symbol granularity) for
    // literals, commands and distances. q9 is unaffected. Passes before / after the merge of the
    // entropy codes: 0 = default (5 / 2 at q10 and q11); entropy codes: 0 = 32.
    std::optional<uint32_t> block_refine;
    uint32_t block_refine_pre = 0;
    uint32_t block_refine_post = 0;
    uint32_t block_refine_codes = 0;
  };

  // Stage ids of Stats::stage_ms (profile only).
  enum Stage : uint32_t {
    kStIndex, kStCands, kStDict, kStScore, kStParse, kStTokFix, kStCmdEnc, kStAnalysis,
    kStCtxHist, kStHist, kStHuffman, kStTrees, kStEmit, kStEmitLit, kStBitpack, kStBlockFin,
    kStLayout, kStConcat, kStZopfliDp, kStZopfliFinish, kStZopfliCosts, kStLongMatch,
    kStBlockSplit, kStCluster, kNumStages
  };
  static const char* stage_name(uint32_t s);

  struct Stats {
    double upload_ms = 0.0;
    double gpu_ms = 0.0;       // GPU execution time of the compute submissions (timestamps)
    double download_ms = 0.0;
    double total_ms = 0.0;     // whole compress() call
    uint32_t blocks = 0;
    uint32_t uncompressed_blocks = 0;
    uint32_t submissions = 0;
    uint64_t tokens = 0;
    uint64_t literals = 0;
    uint64_t copies = 0;
    double stage_ms[kNumStages] = {};  // GPU time per stage (Options::profile)
    // Milestone 5 (sums over meta-blocks).
    // Host wall time of the block-split / context-map steps (in batch mode: of the whole wave,
    // shared by its streams). GPU time: stage_ms[kStBlockSplit / kStCtxHist / kStCluster].
    double split_ms = 0.0;
    double cluster_ms = 0.0;           // ... context histograms + clustering
    uint32_t block_types[3] = {};      // NBLTYPES literal / command / distance
    uint32_t block_switches[3] = {};
    uint32_t lit_trees = 0;            // NTREESL
    uint32_t clustered_blocks = 0;
    uint32_t npostfix_blocks = 0;      // blocks with NPOSTFIX != 0
    uint32_t ndirect_blocks = 0;       // blocks with NDIRECT != 0
    uint32_t ctx_mode_blocks[4] = {};  // blocks per literal context mode
  };

  // compress_batch statistics (sums over the batch unless noted).
  struct BatchStats {
    uint32_t streams = 0;
    uint32_t waves = 0;
    uint32_t max_wave = 0;             // largest W used
    uint32_t multi_block_streams = 0;  // streams with more than one meta-block
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    double total_ms = 0.0;      // wall clock of the whole compress_batch call
    double upload_ms = 0.0;     // host packing into the staging buffer (the copy itself runs in
                                // each wave's first submission)
    double download_ms = 0.0;   // per wave: the one output-download submission + unpacking
    uint64_t upload_bytes = 0;  // packed wave inputs
    uint64_t download_bytes = 0;
    double gpu_ms = 0.0;        // GPU execution time of all compute submissions (timestamps)
    double max_submit_ms = 0.0; // longest single compute submission (GPU timestamps; command
                                // buffers are queued, several per host round trip)
    uint32_t submissions = 0;   // compute submissions (command buffers)
    uint32_t round_trips = 0;   // host waits on the GPU (readback sync points + output downloads
                                // + queue_waits)
    uint32_t queue_waits = 0;   // of those: waits for the submission queue depth (the GPU keeps
                                // running the queued command buffer meanwhile)
    uint32_t split_steps = 0;   // block-split lock-step submissions (all jobs of a wave together)
    uint32_t cluster_steps = 0; // context-map clustering lock-step submissions
    double stage_ms[kNumStages] = {};  // GPU timestamps per stage (Options::profile)
    uint64_t zp_counters[16] = {};     // Options::zopfli_counters (vbr::ZopfliDpCounter)
    // Options::zopfli_prof: [0] subgroup size, [1 + 16 s + k] ticks of DP subgroup s, slot k
    // (ZopfliParser::read_prof; slots in zopfli_dp.glsl prof_write)
    uint64_t zp_prof[1 + 16 * 64] = {};
    struct Wave {
      uint32_t streams = 0;
      uint32_t max_n = 0;
      uint32_t blocks = 0;     // meta-block rounds (max blocks per stream)
      uint64_t bytes = 0;
      uint32_t submissions = 0;
      uint32_t round_trips = 0;  // host waits of the wave (its output download included)
      double wall_ms = 0.0;
      double max_submit_ms = 0.0;
      uint32_t dp_tiles = 0;  // largest meta-block round's DP tiles (tiles in flight)
      uint32_t dp_tt = 0;     // zopfli_dp_tt lanes of that round (0 = zopfli_dp)
    };
    // DP kernel selection (q10 / q11): DP submissions and their tiles (one meta-block round of
    // a wave = all its submissions' tiles) on zopfli_dp_tt, and in total.
    uint32_t dp_submissions = 0;
    uint32_t dp_tt_submissions = 0;
    uint64_t dp_tiles = 0;
    uint64_t dp_tt_tiles = 0;
    std::vector<Wave> wave;
    std::vector<Stats> stream;  // per input, input order (wave-level timings: see Stats)
  };

  static constexpr uint32_t kMaxInput = (1u << 28) - (1u << 20);
  static constexpr uint32_t kDefaultWave = 8;
  // Auto W: multi-meta-block streams go beyond kDefaultWave per wave only up to this many input bytes.
  static constexpr uint64_t kMultiWaveBytes = 64ull << 20;
  // Automatic DP kernel / wave size (Options::zopfli_tt auto, Options::wave_size 0).
  static constexpr uint32_t kMaxAutoWave = 64;
  static constexpr uint32_t kTtAutoLanes = 8;
  static constexpr uint32_t kTtTilesInFlight = 4096;   // auto-W target
  static constexpr uint32_t kTtTilesPerSubmit = 4096;  // zopfli_dp_tt tiles per submission
  // auto: zopfli_dp_tt from this many tiles per submission. Measured crossover vs zopfli_dp f9:
  // RX 9060 XT (32 CUs, GDDR6) ~1,070 at q10 / ~1,310 at q11; Radeon 8060S (40 CUs, LPDDR5X)
  // ~1,610 / ~2,060 (its tt cost per tile is ~2x: bandwidth, not CU count); the larger + ~10 %.
  static constexpr uint32_t kTtMinTilesQ10 = 1792;
  static constexpr uint32_t kTtMinTilesQ11 = 2304;

  // Builds the static tables (dictionary hash ~0.5 s) and all pipelines. The Context must
  // outlive the compressor.
  explicit Compressor(Context& ctx);
  ~Compressor();
  Compressor(const Compressor&) = delete;
  Compressor& operator=(const Compressor&) = delete;

  // Throws std::invalid_argument on bad options / input > kMaxInput, std::runtime_error on an
  // internal GPU error report, VulkanError on Vulkan failures.
  std::vector<uint8_t> compress(std::span<const uint8_t> input, const Options& opts,
                                Stats* stats = nullptr);
  std::vector<uint8_t> compress(std::span<const uint8_t> input) {
    return compress(input, Options{});
  }

  // Batch API (Milestone 7 Phase A-lite): compresses every input with the same options and
  // returns the streams in INPUT order, each bit-identical to compress(input, opts). Internally
  // the inputs are sorted by size and run in waves of W streams (Options::wave_size; default
  // automatic: ~kTtTilesInFlight DP tiles per wave at q10 / q11, else 8; reduced per wave so that W x the per-stream working set at the wave's largest input fits the
  // device memory budget, VBR_MAX_VRAM_MB / device memory); single-meta-block streams and
  // multi-meta-block streams (n > block_size) form separate waves. Per wave: one upload (all
  // inputs packed into one DEVICE_LOCAL buffer), every stage recorded stage-major for all W
  // streams (no barriers between streams), block splitting / clustering as lock-step jobs (one
  // host round trip per step for the whole wave), one output download. compress() is
  // compress_batch of one input.
  std::vector<std::vector<uint8_t>> compress_batch(std::span<const std::span<const uint8_t>> inputs,
                                                   const Options& opts, BatchStats* stats = nullptr);
  // Sizes the working buffers for waves of up to `wave` streams of up to max_n bytes (0 = the
  // default / budget-limited W), so a later batch does no allocation. Returns the W it sized.
  uint32_t reserve(uint32_t max_n, const Options& opts, uint32_t wave = 0);

  // Diagnostics only (never change what compress() produces):
  // (name, bytes) of every device / host buffer the compressor and its components hold right
  // now (buffers are grow-only: after compress() they are sized for the largest input so far).
  // Per wave slot i the names start with "Slot<i>."; views (aliases inside another buffer) are
  // listed with 0 bytes and an "(alias)" suffix. The Context's staging ring is not included.
  std::vector<std::pair<std::string, uint64_t>> memory_report() const;
  // Parser output of the LAST meta-block of the last stream (largest of the last wave) of the
  // last compress() / compress_batch() call, as the command encoder
  // consumed it: BrotliToken[num_tokens] (16 bytes each; out_offset already shifted by the
  // block start, m3_tokfix) and the literal bytes. Synchronous downloads.
  void last_parse_output(std::vector<uint8_t>& tokens, std::vector<uint8_t>& lits) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Reads the block index of a self-contained stream (vbr_index_abi.h): the metadata meta-block
// right after the stream header. nullopt if the stream does not start with a valid index.
struct BlockIndex {
  VbrIndexHeader header{};
  std::vector<VbrIndexEntry> entries;
  std::vector<uint32_t> prev;  // version 2: context bytes before each block (0 for version 1)
};
std::optional<BlockIndex> read_block_index(std::span<const uint8_t> br);

}  // namespace vbr
