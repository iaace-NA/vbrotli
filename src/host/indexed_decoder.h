// vbr::IndexedDecoder — Tier-1 parallel decode of indexed self-contained streams (PLAN.md §4
// Tier 1, Milestone 3 gate). Built as the static lib vbr_tier1 (tests/tier1).
//
// A stream written by vbr::Compressor with Options::self_contained starts with a "VBRI" metadata
// block (src/common/vbr_index_abi.h) listing byte-aligned, self-contained blocks. decode():
//   1. reads each stream's index on the CPU (parse_index; only the first bytes are touched) and
//      validates it structurally: blocks contiguous in the compressed stream (block 0 right after
//      the index), contiguous in the output from 0, inside the stream, total <= out_capacity,
//      and the stream tail after the last block is exactly the final empty ISLAST meta-block;
//   2. turns every block of every indexed stream into ONE independent job of the M1 decoder
//      (parse_subgroup.comp, vbr_decode_abi.h "Indexed block jobs": one subgroup per block),
//      and every stream without a (valid) index into an ordinary whole-stream job, all in a single
//      BatchDecoder::decode_raw batch, largest compressed input first;
//   3. output layout: every stream owns one region of the output arena (4-aligned); each block
//      job gets out_addr = the region start, out_start = uncomp_offset, out_capacity =
//      uncomp_offset + uncomp_len, so the blocks write straight into their final place and the
//      stream's bytes are the region's [0, total) — no gather pass;
//   4. aggregation: an indexed stream is OK when every block is OK; out_size = total,
//      in_consumed = the stream size. If any block fails (corrupt data, a lying index, ...) the
//      stream is decoded again as a whole stream in a second batch (Options::retry_failed,
//      default on), so its result is exactly the M1 / libbrotli-equivalent verdict for that
//      stream; with retry off the result is the first failing block's status / detail with
//      out_size = the bytes before that block + that block's valid prefix and in_consumed =
//      that block's comp_offset + its in_consumed.
// Throws like BatchDecoder.
#pragma once

#include "batch_decoder.h"
#include "vbr_decode_abi.h"
#include "vbr_index_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vbr {

// A parsed, structurally validated block index.
struct ParsedIndex {
  VbrIndexHeader header{};
  std::vector<VbrIndexEntry> entries;
  std::vector<uint32_t> prev;  // literal context bytes per block (v1: all 0), vbr_index_abi.h
  uint32_t data_offset = 0;    // first byte after the index metadata block (== entries[0].comp_offset)
  uint64_t total = 0;          // sum of uncomp_len
};

// Reads + validates the index of `br` (see above). nullopt: no index, or one that is not usable
// for Tier-1 decoding (the stream is then decoded as a whole). `why` (optional) gets a reason.
std::optional<ParsedIndex> parse_index(std::span<const uint8_t> br, std::string* why = nullptr);

struct IndexedInput {
  std::span<const uint8_t> compressed;  // one complete .br stream (indexed or not)
  uint32_t out_capacity;                // decoded-size bound (as BatchInput)
};

struct IndexedOutput {
  DecodeResult result{};
  std::vector<uint8_t> bytes;  // bytes.size() == result.out_size
  bool indexed = false;        // decoded block-parallel (Tier 1)
  bool retried = false;        // a block failed; result is from the whole-stream retry
  uint32_t blocks = 0;         // block jobs of this stream (0 = whole-stream job)
  std::string no_index_reason; // why the stream was not decoded block-parallel (diagnostics)
};

struct IndexedStats {
  BatchStats batch;          // the main batch
  BatchStats retry;          // the whole-stream retry batch (if any)
  uint32_t jobs = 0;         // jobs of the main batch
  uint32_t indexed_streams = 0;
  uint32_t whole_streams = 0;
  uint32_t retried_streams = 0;
  double index_ms = 0.0;     // CPU index parsing + job layout
  double total_ms = 0.0;     // whole decode() call
};

class IndexedDecoder {
 public:
  struct Options {
    bool retry_failed = true;  // re-decode a stream whose block failed as a whole stream
    bool use_index = true;     // false: every stream as one whole-stream job (M1 baseline)
  };

  // Same arguments as BatchDecoder (spirv default: parse_subgroup.spv).
  IndexedDecoder(Context& ctx, const DecodeTables& tables, std::string spirv = {},
                 uint32_t subgroup_size = 0, uint32_t max_workers = 0, uint32_t budget = 0);

  std::vector<IndexedOutput> decode(std::span<const IndexedInput> inputs, const Options& opts,
                                    IndexedStats* stats = nullptr);
  std::vector<IndexedOutput> decode(std::span<const IndexedInput> inputs,
                                    IndexedStats* stats = nullptr) {
    return decode(inputs, Options{}, stats);
  }

  BatchDecoder& batch() { return batch_; }

 private:
  BatchDecoder batch_;
};

}  // namespace vbr
