// Milestone 5 compressor glue ABI (src/shaders/compress/m5_*.comp <-> src/host/compressor.cpp):
// literal context modeling, block splitting (block-switch commands) and NPOSTFIX / NDIRECT
// selection inside vbr::Compressor. Compiled by BOTH C++20 and GLSL 460; GLSL includers enable
// GL_EXT_shader_explicit_arithmetic_types first. Every struct is std430/scalar identical
// (explicit padding, sizes pinned below).
//
// Per meta-block, three GPU phases with host orchestration in between (compressor.h):
//   phase A  ... q9 parse, command encoder (NPOSTFIX = NDIRECT = 0), then
//            m5_prep      per command rank c: csym[c], ctok[c], dscan[c] = has explicit distance
//                         (command count = CmdEncState::num_commands, NOT the rank total)
//            m5_lit       per literal x: lsym[x] (uint16), lpp[x] = p1 | p2 << 8 (the two bytes
//                         before the literal in the stream), context-mode histograms
//            GpuScan      dscan -> distance rank D(c) (exclusive), dscan[cap] = #distances
//            m5_dparam    one workgroup per (NPOSTFIX, NDIRECT) candidate: estimated cost
//            m5_achoose   picks the distance parameters + literal context mode -> M5AInfo, meta
//            m5_drewrite  re-encodes distance symbols with the chosen parameters; dsym, dctx
//   host     BlockSplitter on lsym / csym / dsym; category arrays uploaded
//            m5_ctxhist   (block type, context) literal histograms -> BlockSplitter clustering
//            -> literal context map; header layout + Huffman / tree-serializer jobs uploaded
//   phase C  m5_hist (tree histograms + block-switch code histograms) + m5_cmap (context map
//            MTF + RLE) -> HuffmanBuilderGpu -> m5_header -> TreeSerializerGpu -> m5_emit +
//            m5_emit_lit -> BitPackerGpu -> m3_blockfin
//
// Entry layout of a compressed meta-block (BitpackEntry indices; unused slots are {0, 0}):
//   [0, H)  header: fixed fields, block-split codes, NPOSTFIX/NDIRECT, context modes, context
//           maps, then every prefix code (literal trees, command trees, distance trees). The
//           offsets of every piece are in M5Desc (host computed).
//   command c (rank among the non-SKIP command results), with
//     L(c)   literals inserted before c, ins(c) its insert length, D(c) its distance rank,
//     CSW(c) = #{i >= 1 : cmd block start_i <= c},  ds(c) = #{i >= 1 : dist start_i < D(c)},
//     LSW(x) = #{i >= 1 : lit block start_i <= x},   ls(c) = LSW(L(c) - 1) (0 if L(c) == 0),
//     K(c)   = H + 5c + 3 CSW(c) + 3 ds(c):
//       command switch (if a cmd block starts at c, c > 0)   K + L + 3 ls - 3 .. - 1
//       command symbol, insert extra, copy extra              K + L + 3 ls + 0, 1, 2
//       literal x in [L, L + ins)                             K + 3 + x + 3 LSW(x)
//         its literal switch (if a lit block starts at x > 0)  that - 3 .. - 1
//       distance (explicit only), Lend = L + ins, Q = K + 3 + Lend + 3 LSW(Lend - 1):
//         distance switch (if a dist block starts at D(c) > 0)  Q .. Q + 2, then Q += 3
//         distance symbol, distance extra                       Q, Q + 1
//   A block switch is 3 entries: block type code, block count code, block count extra bits.
//   Total entries <= H + 5 * cap + num_literals + 3 * (switches of the three categories).

#ifndef VBR_M5_ABI_H
#define VBR_M5_ABI_H

#ifdef __cplusplus
#include <cstdint>
namespace vbr {
#endif

#define VBR_M5_NUM_DPARAMS 64u  // (NPOSTFIX 0..3) x (NDIRECT >> NPOSTFIX 0..15)
#define VBR_M5_LIT_CTX 64u
#define VBR_M5_DIST_CTX 4u
#define VBR_M5_MAX_RLEMAX 6u    // libbrotli EncodeContextMap's max_run_length_prefix cap
#define VBR_M5_MAP_ALPHA_EXTRA 16u  // context-map alphabet reserve beyond NTREES (RLEMAX <= 16)
#define VBR_M5_CAT_LIT 0u
#define VBR_M5_CAT_CMD 1u
#define VBR_M5_CAT_DIST 2u
#define VBR_M5_DESC_BYTES 304u  // sizeof(M5Desc): the uint32 area follows it
// Capacity (symbols) of the counts / depths / codes arrays: 256 literal + 256 command + 256
// distance trees, 3 x (block-type + block-count) codes, 2 context-map codes.
#define VBR_M5_MAX_SYMS (256u * (256u + 704u + 520u) + 3u * (258u + 26u) + 2u * (256u + 16u))

// Every buffer the m5 kernels touch, as device addresses (one small device buffer, rewritten
// when a buffer is reallocated). Per-block slots (qcounts, metas) are indexed by M5Push::b.
struct M5Bufs {
  uint64_t tokens;     // uvec4 BrotliToken[cap] (absolute out_offset after m3_tokfix)
  uint64_t lits;       // uint8 LiteralBuf
  uint64_t in_bytes;   // uint8 whole input (padded)
  uint64_t qcounts;    // Q9Counts[nblocks]
  uint64_t metas;      // CmdEncMeta[nblocks]
  uint64_t results;    // CmdEncResult[cap]
  uint64_t ce_scratch; // command-encoder scratch (CR array first, stride cap + 1)
  uint64_t csym;       // uint16[cap]   command symbol by command rank
  uint64_t ctok;       // uint32[cap]   token index by command rank
  uint64_t dscan;      // uint32[cap + 1] explicit-distance flag -> exclusive scan D(c)
  uint64_t dsym;       // uint16[cap]   distance symbol by distance rank
  uint64_t dctx;       // uint8[cap]    distance context (copy length) by distance rank
  uint64_t lsym;       // uint16[len]   literal symbols
  uint64_t lpp;        // uint16[len]   p1 | p2 << 8 per literal
  uint64_t mode_hist;  // uint32[4 * 64 * 256] context-mode histograms
  uint64_t dcost;      // uint64[64]    distance-parameter cost estimates (bits, 32.32 fixed point)
  uint64_t ainfo;      // M5AInfo
  uint64_t ctx_lut;    // uint8[2048]   RFC 7932 context lookup (PrefixCodeLUT::context_lut)
  uint64_t blen_tab;   // uint32[52]    block-count code offsets [26] + extra bits [26]
  uint64_t chist;      // uint32[types * 64 * 256] (block type, context) literal histograms
  uint64_t ctot;       // uint32[types * 64]       their totals
  uint64_t desc;       // M5Desc followed by the uint32 arrays it indexes
  uint64_t counts;     // uint32 histograms of every prefix code (HuffmanJob::counts_offset)
  uint64_t depths;     // uint8 code lengths   (same offsets)
  uint64_t codes;      // uint16 codes         (same offsets)
  uint64_t hres;       // HuffmanResult[num_jobs]
  uint64_t hjobs;      // HuffmanJob[num_jobs]
  uint64_t tsjobs;     // TreeSerJob[num_jobs]
  uint64_t entries;    // BitpackEntry[]
  uint64_t states;     // CmdEncState[nblocks]: num_commands = the real command count (CR[cap]
                       // can count one more: a trailing literal-only token that became SKIP)
};

struct M5Push {
  uint64_t bufs;  // M5Bufs
  uint32_t b;     // meta-block index (qcounts / metas slot)
  uint32_t cap;   // token capacity of the block (CmdEncResult count)
  uint32_t len;   // meta-block length
  uint32_t mode;  // kernel-specific
  uint32_t p0;
  uint32_t p1;
};

// Phase A summary (written by m5_achoose, read back by the host).
struct M5AInfo {
  uint32_t num_cmds;
  uint32_t num_dists;
  uint32_t num_lits;
  uint32_t first_lit_run;  // lit_len of token 0 (literals at block positions 0, 1, ...)
  uint32_t npostfix;
  uint32_t ndirect;
  uint32_t dist_alphabet;  // 16 + NDIRECT + (48 << NPOSTFIX)
  uint32_t ctx_mode;       // 0 LSB6, 1 MSB6, 2 UTF8, 3 signed
  float mode_cost[4];      // estimated literal bits per context mode
  float dist_cost0;        // estimated distance bits with NPOSTFIX = NDIRECT = 0
  float dist_cost;         // ... with the chosen parameters
  uint32_t pad0, pad1;
};

// One block-split category (literals, commands, distances). Arrays live in the uint32 area
// after M5Desc: starts[nblocks] (symbol index of each block), types[nblocks], lens[nblocks].
struct M5Cat {
  uint32_t nblocks;    // >= 1
  uint32_t ntypes;     // NBLTYPES, 1..256
  uint32_t starts;     // uint32 index (in the area) of starts[0]
  uint32_t types;
  uint32_t lens;
  uint32_t h_type;     // counts/depths/codes offset of the block-type code (ntypes + 2 symbols)
  uint32_t h_len;      // ... of the block-count code (26 symbols)
  uint32_t e_nbl;      // entry: NBLTYPES - 1 (VarLenUint8)
  uint32_t e_first;    // entries: first block count code + extra (ntypes >= 2)
  uint32_t pad0, pad1, pad2;
};

// One context map (literal: ntypes * 64 entries, distance: ntypes * 4).
struct M5Map {
  uint32_t size;      // entries
  uint32_t ntrees;    // NTREES (1..256)
  uint32_t map;       // uint32 index (in the area) of map[size]
  uint32_t rle;       // uint32 index of the RLE symbol scratch [size] (sym | extra << 9)
  uint32_t h_map;     // counts/depths/codes offset of the map's code (ntrees + RLEMAX symbols)
  uint32_t job;       // Huffman / tree-serializer job index of that code
  uint32_t e_ntrees;  // entry: NTREES - 1 (VarLenUint8)
  uint32_t e_rlemax;  // entry: RLEMAX flag (+ 4 bits)
  uint32_t e_syms;    // first of 2 * size entries: RLE symbol code + extra
  uint32_t e_imtf;    // entry: IMTF bit
  uint32_t rlemax;    // written by m5_cmap
  uint32_t nrle;      // written by m5_cmap
};

struct M5Desc {
  M5Cat cat[3];
  M5Map map[2];
  uint32_t len;          // MLEN
  uint32_t num_cmds;
  uint32_t num_lits;
  uint32_t num_dists;
  uint32_t h_lit;        // counts offset of literal tree 0 (tree k at + 256 k)
  uint32_t h_cmd;        // command tree 0 (type k at + 704 k)
  uint32_t h_dist;       // distance tree 0 (tree k at + dist_alphabet k)
  uint32_t dist_alphabet;
  uint32_t npostfix;
  uint32_t ndirect;
  uint32_t ctx_mode;
  uint32_t e_dparams;    // entry: NPOSTFIX (2) + NDIRECT >> NPOSTFIX (4)
  uint32_t e_cmode;      // first of cat[0].ntypes entries: CMODE (2 bits each)
  uint32_t hdr;          // H
  uint32_t num_jobs;
  uint32_t num_entries;  // entry array size (every entry write is bounds-checked against it)
};

#ifdef __cplusplus
static_assert(sizeof(M5Bufs) == 30 * 8, "M5Bufs layout");
static_assert(sizeof(M5Push) == 32, "M5Push layout");
static_assert(sizeof(M5AInfo) == 64, "M5AInfo layout");
static_assert(sizeof(M5Cat) == 48, "M5Cat layout");
static_assert(sizeof(M5Map) == 48, "M5Map layout");
static_assert(sizeof(M5Desc) == VBR_M5_DESC_BYTES, "M5Desc layout");
}  // namespace vbr
#endif

#endif  // VBR_M5_ABI_H
