// vbrotli self-contained block index (PLAN.md §4 / §11.2-11.3 idea), written by the GPU
// compressor (vbr::Compressor, Options::self_contained; src/shaders/compress/m3_layout.comp)
// and read by vbr::read_block_index (src/host/compressor.cpp). Compiled by C++20 and GLSL 460.
//
// ---------------------------------------------------------------------------------------------
// Stream shape of a self-contained .br stream (a fully valid RFC 7932 stream; decoders that
// do not know the index skip it as ordinary metadata):
//
//   WBITS stream header
//   metadata meta-block   ISLAST = 0, MNIBBLES code 3 (metadata), reserved 0, MSKIPBYTES,
//                         MSKIPLEN - 1, zero bits to the byte boundary, then MSKIPLEN bytes:
//                         VbrIndexHeader + VbrIndexEntry[count] + uint32 prev[count] (this
//                         index; prev[] only in version 2, see below)
//   for every data meta-block b (all start on a byte boundary):
//     data meta-block     compressed (ISUNCOMPRESSED = 0) or uncompressed, ISLAST = 0
//     [empty metadata meta-block (ISLAST 0, MNIBBLES code 3, reserved 0, MSKIPBYTES 0 = 6 bits)
//      + zero bits to the byte boundary]   only when the block did not end byte-aligned
//   final meta-block      ISLAST = 1, ISLASTEMPTY = 1, zero padding
//
// entry[b].comp_offset is the byte offset (from the start of the .br stream) of meta-block b's
// first bit (bit 0 of that byte); comp_size is the distance to the next block's comp_offset
// (for the last block: to the final ISLAST meta-block), so the bytes
// [comp_offset, comp_offset + comp_size) hold exactly meta-block b plus its alignment padding.
// uncomp_offset / uncomp_len give the decoded bytes of the block: blocks are contiguous,
// entry[0].uncomp_offset == 0 and sum(uncomp_len) is the decoded size.
//
// Self-containment guarantees (what a parallel Tier-1 decoder may rely on):
//   1. No backward reference of block b reaches before uncomp_offset (distance <= position
//      inside the block).
//   2. Every distance code of block b is explicit or refers to a distance pushed earlier in
//      block b: the block decodes identically from ANY incoming distance ring.
//   3. Static-dictionary references ARE used. Their distance is relative to the absolute
//      stream position, as in any Brotli stream: max_distance = min(uncomp_offset + position
//      in block, (1 << lgwin) - 16). A decoder that starts at block b must therefore initialise
//      its output position (not its output data) to uncomp_offset.
//   4. Each block uses its own prefix codes (no state carried between meta-blocks).
//   5. Literal context (RFC 7932 §7.1: p1 / p2 = the two bytes before each literal) is the only
//      remaining dependency on earlier data: a block's first literals may use the two bytes
//      before uncomp_offset. Version 2 carries them: prev[b] = byte (uncomp_offset - 1) |
//      byte (uncomp_offset - 2) << 8 of the decoded stream (0 for positions before the stream
//      start), so a decoder that starts at block b uses p1 = prev[b] & 0xFF, p2 = prev[b] >> 8
//      instead of reading the (not yet decoded) previous block. Version 1 indices (no prev[]) are
//      only written by encoders whose literal coding is context-free (one literal prefix code,
//      NTREESL = 1), so p1 = p2 = 0 is safe for them.
// Decoding block b in isolation = feed the decoder the stream header (WBITS = header.lgwin),
// set its position to uncomp_offset and its literal context bytes to prev[b], then decode
// meta-blocks from the bytes at comp_offset until comp_offset + comp_size.
// ---------------------------------------------------------------------------------------------

#ifndef VBR_INDEX_ABI_H
#define VBR_INDEX_ABI_H

#ifdef __cplusplus
#include <cstdint>
#endif

#define VBR_INDEX_MAGIC 0x49524256u  // "VBRI" little-endian
#define VBR_INDEX_VERSION 2u     // written by vbr::Compressor (m3_layout.comp)
#define VBR_INDEX_VERSION_1 1u   // still accepted by readers: no prev[] array

#ifdef __cplusplus
namespace vbr {
#endif

// All fields little-endian uint32, no padding (16 bytes).
struct VbrIndexHeader {
  uint32_t magic;    // VBR_INDEX_MAGIC
  uint32_t version;  // VBR_INDEX_VERSION
  uint32_t count;    // number of VbrIndexEntry records that follow (then, version 2: count
                     // uint32 prev[] words); metadata length = 16 + 16 * count (v1) or
                     // 16 + 20 * count (v2)
  uint32_t lgwin;    // window bits of the stream (== WBITS)
};

struct VbrIndexEntry {  // 16 bytes
  uint32_t comp_offset;    // byte offset of the meta-block in the .br stream
  uint32_t comp_size;      // bytes up to the next block's comp_offset
  uint32_t uncomp_offset;  // first decoded byte of the block
  uint32_t uncomp_len;     // decoded bytes of the block (1 .. 2^24)
};

#ifdef __cplusplus
static_assert(sizeof(VbrIndexHeader) == 16, "VbrIndexHeader must be 16 bytes");
static_assert(sizeof(VbrIndexEntry) == 16, "VbrIndexEntry must be 16 bytes");
}  // namespace vbr
#endif

#endif  // VBR_INDEX_ABI_H
