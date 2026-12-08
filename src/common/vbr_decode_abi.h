// GPU / reference decoder ABI (Milestone 1). CONTRACT HEADER, compiled by C++20 and GLSL 460.
//
// The CPU reference decoder (src/refdec) and the GPU decoder (src/shaders/decompress/parse_subgroup.comp)
// implement the SAME algorithm over the SAME data layouts declared here, so the GLSL is a line-by-line port
// of the C++ and every intermediate buffer can be compared between the two.
//
// GLSL includers must enable GL_EXT_shader_explicit_arithmetic_types before including this file.
#ifndef VBR_DECODE_ABI_H
#define VBR_DECODE_ABI_H

#ifdef __cplusplus
#include <cstdint>
namespace vbr {
#endif

// ---- Status codes (DecodeResult.status) ------------------------------------------------------------
#define VBR_DEC_OK 0u
#define VBR_DEC_ERR_FORMAT 1u           // invalid bitstream (any RFC 7932 violation libbrotli rejects)
#define VBR_DEC_ERR_TRUNCATED 2u        // needed bits past in_size
#define VBR_DEC_ERR_OUTPUT_OVERFLOW 3u  // decoded size would exceed out_capacity
#define VBR_DEC_ERR_SCRATCH 4u          // per-worker scratch arena exhausted (bug: bound must prevent it)
#define VBR_DEC_ERR_TRAILING_DATA 5u    // bytes remain after the ISLAST meta-block (libbrotli oracle rejects)
// Not a final status: the job used up its worker's per-dispatch work budget (DecodePush.budget) and
// its state is saved in that worker's scratch slice; out_size / in_consumed report the progress so
// far. The host must dispatch again (same push constants, same worker_count, control words kept)
// until no result is IN_PROGRESS / NOT_RUN; see "Control words" below. Never produced by the CPU
// reference decoder.
#define VBR_DEC_IN_PROGRESS 6u
#define VBR_DEC_ERR_NOT_RUN 0xFFFFFFFFu // host initialises results with this

// ---- Per-worker scratch arena -------------------------------------------------------------------
// Worker w owns bytes [scratch_addr + w * VBR_DEC_SCRATCH_BYTES, + VBR_DEC_SCRATCH_BYTES).
// Its internal layout is defined by the decoder (refdec_layout in src/refdec) and must be bounded by
// the RFC 7932 worst case (256 trees per group, 2-level tables with 8-bit roots: per-tree table size
// <= alphabet_size_limit + 376 entries, as in libbrotli's BrotliDecoderHuffmanTreeGroupInit), context
// maps (256*64 + 256*4 bytes), block-type/length trees and any other state. 3 MiB covers it; the
// decoder must static_assert its layout fits.
#define VBR_DEC_SCRATCH_BYTES (3u * 1024u * 1024u)

// ---- Jobs ----------------------------------------------------------------------------------------
// One independent .br stream (flags == 0, out_start == 0: every pre-Tier-1 host zeroes both words),
// or one indexed self-contained block of a stream (flags & VBR_DEC_JOB_BLOCK, see below).
// in_addr: 4-byte aligned; the buffer is readable (zero padding) up to round_up(in_size, 4) + 8 bytes,
//          but bytes at index >= in_size are NOT part of the stream (needing them = TRUNCATED).
// out_addr: byte buffer; the decoder never writes at or beyond out_capacity.
//
// Indexed block jobs (Tier 1 over a self-contained stream, src/common/vbr_index_abi.h; parse_subgroup
// only, the Tier-2 token decoder does not implement them):
//   in_addr / in_size: exactly the block's bytes [comp_offset, comp_offset + comp_size) of the stream
//            (the host copies them to a 4-byte-aligned address); no stream header (WBITS) inside.
//   out_addr: the start of the WHOLE stream's output (shared by all blocks of the stream); the job
//            decodes with its output position starting at out_start = the block's uncomp_offset and
//            writes out[out_start, out_capacity) only, where out_capacity = uncomp_offset +
//            uncomp_len. Back-references must stay inside the block (distance <= position - out_start,
//            else ERR_FORMAT / VBR_DEC_DETAIL_BLOCK_REF), dictionary references use the absolute
//            position (max_distance = min(position, window - 16)), exactly as in the whole stream.
//   flags:   VBR_DEC_JOB_BLOCK | WBITS (bits 0..4, 10..24) | literal-context bytes: bits 8..15 =
//            stream byte out_start - 1, bits 16..23 = byte out_start - 2 (0 where before the stream
//            start), used as p1 / p2 for the block's first literals instead of reading out[].
//   The job decodes meta-blocks (ISLAST = 0, or ISLAST = 1 for a block that ends the stream) until
//   the reader stands exactly at in_size on a byte boundary at a meta-block start (or after an
//   ISLAST meta-block, then trailing bytes = ERR_TRAILING_DATA), and must have produced exactly
//   out_capacity - out_start bytes (else ERR_FORMAT / VBR_DEC_DETAIL_BLOCK_SIZE).
//   Result: out_size = bytes produced by this job (position - out_start), in_consumed relative to
//   in_addr.
#define VBR_DEC_JOB_BLOCK 0x80000000u
#define VBR_DEC_JOB_WBITS_MASK 0x1Fu
#define VBR_DEC_JOB_PREV_SHIFT 8u
#define VBR_DEC_DETAIL_BLOCK_SIZE 0x7431u  // block job produced != out_capacity - out_start bytes
#define VBR_DEC_DETAIL_BLOCK_REF 0x7433u   // back-reference before out_start
#define VBR_DEC_DETAIL_BLOCK_JOB 0x7434u   // invalid block job (WBITS, out_start > out_capacity)
struct DecodeJob {
  uint64_t in_addr;
  uint64_t out_addr;
  uint32_t in_size;
  uint32_t out_capacity;
  uint32_t out_start;  // 0 for whole streams; block jobs: first output position (uncomp_offset)
  uint32_t flags;      // 0 for whole streams; block jobs: VBR_DEC_JOB_BLOCK | WBITS | prev bytes
};  // 32 bytes

struct DecodeResult {
  uint32_t status;       // VBR_DEC_*
  uint32_t out_size;     // bytes produced (valid prefix of out on error); block jobs: from out_start
  uint32_t in_consumed;  // bytes consumed when the stream ended (or position of the error)
  uint32_t detail;       // decoder-defined error detail (e.g. which check failed); 0 on success
};  // 16 bytes

// Addresses of the read-only device tables uploaded once at init.
struct DecodeTables {
  uint64_t dict_addr;        // uint8 dictionary bytes (VBR_DICT_SIZE)
  uint64_t dict_lut_addr;    // DictLUT
  uint64_t transforms_addr;  // TransformEntry[VBR_NUM_TRANSFORMS]
  uint64_t affixes_addr;     // uint8 affix bytes
  uint64_t prefix_lut_addr;  // PrefixCodeLUT (src/common/rfc7932_consts.h)
  uint64_t pad0;
};  // 48 bytes

// Push constants of parse_subgroup.comp (<= 128 bytes).
// Persistent workers: the host dispatches `worker_count` workgroups (one subgroup each); each worker
// repeatedly takes the next index i = atomicAdd(control[0], 1) and decodes job order[i] until
// i >= job_count.
//
// Control words (uint32, at counter_addr; VBR_DEC_CONTROL_WORDS(worker_count) of them):
//   [0]      work counter (next queue position). Zeroed by the host before the FIRST dispatch of a
//            decode only; it keeps counting across the dispatches of that decode.
//   [1]      number of workers that suspended a job in this dispatch. Zeroed by the host before
//            EVERY dispatch.
//   [2 + w]  resume slot of worker w: queue position i of the job worker w suspended, or
//            VBR_DEC_NO_RESUME. Set to VBR_DEC_NO_RESUME by the host before the first dispatch.
// A worker first resumes the job in its resume slot (if any), then takes new jobs. Every worker
// has `budget` work units per dispatch (see dec_driver.glsl; roughly one unit per literal); a job
// that runs out is suspended (VBR_DEC_IN_PROGRESS) and that worker takes no further job in this
// dispatch. The decode is complete when, after a dispatch, control[1] == 0 and
// control[0] >= job_count. Each dispatch must be a separate queue submission (the point is to
// keep every GPU job short).
#define VBR_DEC_NO_RESUME 0xFFFFFFFFu
#define VBR_DEC_CONTROL_WORDS(workers) (2u + (workers))
struct DecodePush {
  uint64_t jobs_addr;     // DecodeJob[job_count]
  uint64_t results_addr;  // DecodeResult[job_count]
  uint64_t order_addr;    // uint32[job_count] job indices, largest in_size first
  uint64_t scratch_addr;  // worker_count * VBR_DEC_SCRATCH_BYTES
  uint64_t tables_addr;   // DecodeTables
  uint64_t counter_addr;  // control words (see above)
  uint32_t job_count;
  uint32_t worker_count;
  uint32_t budget;        // work units per worker per dispatch (>= 1; UINT32_MAX ~ unlimited)
  uint32_t pad0;
};  // 64 bytes

#ifdef __cplusplus
static_assert(sizeof(DecodeJob) == 32);
static_assert(sizeof(DecodeResult) == 16);
static_assert(sizeof(DecodeTables) == 48);
static_assert(sizeof(DecodePush) == 64);
}  // namespace vbr
#endif

#endif  // VBR_DECODE_ABI_H
