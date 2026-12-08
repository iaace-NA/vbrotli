// Block splitting + histogram clustering (PLAN.md §5 stage 4) — shared C++ / GLSL ABI.
//
// Compiled by BOTH C++20 and GLSL 460. The GLSL includer must enable
//   GL_EXT_shader_explicit_arithmetic_types (uint64_t / int64_t / uint32_t names)
// before including this header. All structs are std430/scalar-identical with explicit
// padding (static_asserts below pin the C++ side).
//
// Cost unit everywhere: signed 64-bit fixed point with VBR_BS_FRAC_BITS fractional bits
// ("Q16 bits"). All cost math is integer so the GPU and the CPU reference agree bit-exactly.

#ifndef VBR_BLOCKSPLIT_ABI_H
#define VBR_BLOCKSPLIT_ABI_H

#ifdef __cplusplus
#include <cstdint>
#endif

#define VBR_BS_MICRO 512u            // symbols per micro-block (initial block)
#define VBR_BS_MAX_ALPHABET 768u     // >= 704 insert-and-copy codes
#define VBR_BS_WG 256u               // workgroup size of every block-split kernel
#define VBR_BS_FRAC_BITS 16u         // fixed-point fractional bits of every cost
#define VBR_BS_LOG_TABLE_BITS 12u
#define VBR_BS_LOG_TABLE_SIZE 4096u  // 1 << VBR_BS_LOG_TABLE_BITS
#define VBR_BS_MAX_TYPES 256u        // RFC 7932 NBLTYPES <= 256
#define VBR_BS_GROUP 64u             // cluster batch size of the hierarchical levels
#define VBR_BS_GROUP_FORCED_TARGET 32u
#define VBR_BS_FINAL_MAX 1024u       // max clusters entering the final (single group) stage
#define VBR_BS_MAX_GROUPS_X 65535u   // dispatch cap; every kernel is grid-stride
#define VBR_BS_NONE 0xFFFFFFFFu

// Push-constant `mode` values.
#define VBR_BS_LABELS_INIT 0u
#define VBR_BS_LABELS_RESOLVE 1u
#define VBR_BS_CPAIRS_ALL 0u
#define VBR_BS_CPAIRS_ROW 1u
#define VBR_BS_CSELECT_FIRST 0u
#define VBR_BS_CSELECT_NEXT 1u
#define VBR_BS_FINAL_RUNS 0u
#define VBR_BS_FINAL_TYPES 1u
#define VBR_BS_FINAL_EMIT 2u

// DP splitter (BlockSplitOptions::dp_passes_pre > 0; kernels block_split_dp*.comp): libbrotli's
// SplitByteVector recipe on the GPU. Up to VBR_BS_DP_TMAX entropy codes from strided random
// samples, passes of a per-symbol DP (FindBlocks: bit costs of the codes + switch cost, traceback)
// that rebuild the codes from the new labels, a greedy merge of the codes, more passes.
// The DP runs in chunks of VBR_BS_DP_CHUNK symbols with VBR_BS_DP_WARM symbols of warm-up on each
// side (forward DP from zero costs, traceback from the end of the right warm-up).
#define VBR_BS_DP_TMAX 32u
#define VBR_BS_DP_CHUNK 1024u
#define VBR_BS_DP_WARM 512u
#define VBR_BS_DP_SPAN 2048u         // VBR_BS_DP_CHUNK + 2 * VBR_BS_DP_WARM
#define VBR_BS_DP_WG 64u             // workgroup size of block_split_dp (one subgroup runs the DP)
#define VBR_BS_DP_INF (1 << 28)      // bit cost of a symbol under an empty (dead) code
#define VBR_BS_DPI_INIT 0u
#define VBR_BS_DPI_COST 1u
// block_split_dpfinal modes (labels -> blocks, in tiles of VBR_BS_DP_FTILE labels).
#define VBR_BS_DP_FTILE 4096u
#define VBR_BS_DPF_COUNT 0u          // grid: run starts per tile -> aux[t]
#define VBR_BS_DPF_SCAN 1u           // single WG: exclusive scan of aux[0..ntiles), num_runs
#define VBR_BS_DPF_EMIT 2u           // grid: run starts + raw codes, first run per code
#define VBR_BS_DPF_TYPES 3u          // single WG: type ranks, estimate, fallback, histograms
#define VBR_BS_DPF_LEN 4u            // grid over runs: lengths + type ids

#ifdef __cplusplus
namespace vbr {
#endif

// Every buffer of one block-split run, as device addresses. Lives in a device buffer;
// kernels receive its address in BsPush::desc. "slot" = index of a micro-block; a block /
// cluster is identified by the slot of its first micro-block and owns hist[slot * A ...].
struct BsDesc {
  uint64_t symbols;     // uint16_t[n]            input symbol stream
  uint64_t log2_table;  // uint32_t[4096]         round(log2(i) * 2^16), [0] = 0
  uint64_t hist;        // uint32_t[m * A]        histogram per slot
  uint64_t cost;        // int64_t[m]             PopulationCost of hist[slot]
  uint64_t dirty;       // uint32_t[m]            block changed in the last round
  uint64_t pdelta;      // int64_t[m]             adjacent-merge delta of (slot, right neighbour)
  uint64_t pcombo;      // int64_t[m]             cost of the merged histogram of that pair
  uint64_t blist0;      // uint32_t[m]            block list (slots, in stream order), ping
  uint64_t blist1;      // uint32_t[m]            ... pong
  uint64_t merges;      // uint32_t[m]            (left slot, right slot) merges of this round
  uint64_t parent;      // uint32_t[m]            cluster merge forest (by slot)
  uint64_t label;       // uint32_t[m]            cluster root slot per block (by block index)
  uint64_t clist0;      // uint32_t[m + 64]       cluster list (slots), ping
  uint64_t clist1;      // uint32_t[m + 64]       ... pong
  uint64_t cmat;        // int64_t[G * S * S]     pair delta matrix per cluster group
  uint64_t alive;       // uint32_t[m + 64]       cluster alive flag (by list position)
  uint64_t rbest;       // uint32_t[m + 64]       best partner (local index) per row
  uint64_t rbestd;      // int64_t[m + 64]        its delta
  uint64_t gstate;      // BsGroupState[G]
  uint64_t firstkey;    // uint32_t[m]            (k - first run index) per root slot, 0 = unseen
  uint64_t type_of;     // uint32_t[m]            final type id per root slot
  uint64_t run_label;   // uint32_t[m]            root slot per output run
  uint64_t out_blocks;  // uint32_t[2 * m]        (start, length) per output block
  uint64_t out_types;   // uint32_t[m]            type id per output block
  uint64_t out_hist;    // uint32_t[256 * A]      histogram per type
  uint64_t state;       // BsState
  uint32_t n;           // number of symbols (>= 1)
  uint32_t alphabet;    // A, 1..VBR_BS_MAX_ALPHABET
  uint32_t num_micro;   // m = ceil(n / 512)
  uint32_t pad0;
  int64_t switch_cost;  // C_switch, Q16 bits
};

// Mutable run state (device buffer, also used for indirect dispatch arguments).
struct BsState {
  uint32_t pair_args[3];   // vkCmdDispatchIndirect args of block_split_pairs
  uint32_t merge_args[3];  // vkCmdDispatchIndirect args of block_split_merge
  uint32_t num_blocks;     // current number of blocks (adjacent stage)
  uint32_t list_sel;       // 0: blist0 holds the current list, 1: blist1
  uint32_t num_merges;     // merges selected in the last round
  uint32_t converged;      // 1 once a round selected no merge
  uint32_t rounds;         // rounds that merged something
  uint32_t num_clusters;   // output of block_split_ccompact
  uint32_t num_runs;       // output blocks
  uint32_t num_types;      // output types
  uint32_t fallback;       // 1: split was worse than one block, emitted a single block
  uint32_t pad0;
  int64_t total_bits;      // Q16 estimate of the emitted split
  int64_t single_bits;     // Q16 PopulationCost of the whole stream (one block)
  int64_t types_bits;      // Q16 sum of the type histograms' costs (before fallback)
  uint32_t cpairs_args[3]; // indirect args of block_split_cpairs ROW in the single-group stage
  uint32_t pad1;
};

struct BsGroupState {
  uint32_t alive_count;
  uint32_t a;     // last merge: survivor (local index), VBR_BS_NONE if none
  uint32_t b;     // last merge: removed (local index)
  uint32_t done;  // 1: group finished merging
};

// Every buffer of one DP-splitter run (BsPush::desc points at it).
struct BsDpDesc {
  uint64_t symbols;     // uint16_t[n]
  uint64_t log2_table;  // uint32_t[4096]
  uint64_t hist0;       // uint32_t[TMAX * A]  entropy codes (histograms), ping
  uint64_t hist1;       // uint32_t[TMAX * A]  ... pong (accumulated by the next DP pass)
  uint64_t ins;         // int32_t[A * TMAX]   bit cost of symbol s under code k (s * TMAX + k)
  uint64_t labels;      // uint8_t[n]          code per symbol (written by every DP pass)
  uint64_t out_blocks;  // uint32_t[2 * n]     (start, length) per output block
  uint64_t out_types;   // uint32_t[n]         type id per output block
  uint64_t out_hist;    // uint32_t[TMAX * A]  histogram per type
  uint64_t state;       // BsState
  uint64_t aux;         // uint32_t[ntiles + 2 * TMAX]: per-tile run counts / offsets, then
                        // first run per code, then type rank per code
  uint32_t n;           // symbols
  uint32_t alphabet;
  uint32_t nh;          // initial codes (2..TMAX)
  uint32_t stride;      // sample length (< n)
  uint32_t samples;     // nh initial samples + refining samples
  uint32_t nchunks;     // ceil(n / VBR_BS_DP_CHUNK)
  uint32_t ntiles;      // ceil(n / VBR_BS_DP_FTILE)
  uint32_t pad0;
  int64_t switch_cost;  // C_switch, Q16 bits
};

struct BsPush {
  uint64_t desc;  // address of BsDesc
  uint32_t mode;
  uint32_t p0;
  uint32_t p1;
  uint32_t p2;
};

#ifdef __cplusplus
static_assert(sizeof(BsDesc) == 26 * 8 + 16 + 8, "BsDesc layout");
static_assert(sizeof(BsState) == 64 + 24 + 16, "BsState layout");
static_assert(sizeof(BsGroupState) == 16, "BsGroupState layout");
static_assert(sizeof(BsPush) == 24, "BsPush layout");
static_assert(sizeof(BsDpDesc) == 11 * 8 + 32 + 8, "BsDpDesc layout");
}  // namespace vbr
#endif

#endif  // VBR_BLOCKSPLIT_ABI_H
