// CPU side of the q10/q11 tiled optimal parser (tests/zopfli):
//   * the reference: the same tiled DP / seam rule / token emission as zopfli_*.comp,
//     written sequentially (src/common/vbr_zopfli_abi.h is the spec), bit-exact;
//   * a trivial q9-like greedy+lazy baseline parse (libbrotli BackwardReferenceScore);
//   * token expansion and an entropy estimate of an encoded token stream.
#pragma once

#include "vbr_cmdenc_abi.h"
#include "vbr_shared.h"
#include "vbr_zopfli_abi.h"

#include <cstdint>
#include <vector>

namespace vbr::zref {

struct U2 {
  uint32_t x = 0, y = 0;
  bool operator==(const U2& o) const { return x == o.x && y == o.y; }
};
struct U4 {
  uint32_t x = 0, y = 0, z = 0, w = 0;
  bool operator==(const U4& o) const { return x == o.x && y == o.y && z == o.z && w == o.w; }
};

struct Params {
  uint32_t K = 8;
  uint32_t window = (1u << 22) - 16;
  uint32_t max_zopfli_len = VBR_ZP_MAXZ_Q10;
  uint32_t region_tiles = VBR_ZP_DEFAULT_REGION_TILES;
  uint32_t short_mask = 0xFFFFFFFFu;
};

// Candidates for positions [base, end) (K slots each) + optional dictionary candidates
// (absolute, n entries, nullptr = none).
struct CandView {
  const MatchCandidate* cands = nullptr;
  uint32_t base = 0, end = 0;
  const MatchCandidate* dcands = nullptr;
};

// Tile DP for tiles [t0, t1) (multi-threaded over tiles). costs: per-region tables
// (VBR_ZP_TAB_SIZE each) or nullptr for the static pass-1 costs. main: n entries, warm:
// tiles * VBR_ZP_WARM entries.
void dp_tiles(const uint8_t* data, uint32_t n, const CandView& cv, const Params& p,
              const uint32_t* costs, uint32_t t0, uint32_t t1, std::vector<U2>& main,
              std::vector<U2>& warm);

struct Parse {
  std::vector<U4> join;               // per tile (x, y, gap info, gap dist)
  std::vector<BrotliToken> tokens;
  std::vector<uint8_t> lits;
  std::vector<uint32_t> hist;         // regions * VBR_ZP_TAB_SIZE (if collected)
};

// Seams, final path, tokens, literals (+ region histograms when collect_hist).
void finish(const uint8_t* data, uint32_t n, const Params& p, const std::vector<U2>& main,
            const std::vector<U2>& warm, bool collect_hist, Parse& out);

// Pass-2 cost tables from region histograms.
std::vector<uint32_t> costs_from_hist(const std::vector<uint32_t>& hist);

// Greedy + one-step lazy baseline (q9-like, libbrotli BackwardReferenceScore, lazy delta 175).
// greedy_picks fills picks[i] (best reference at i) for i in [begin, end) from a candidate view
// covering that range (so it can run per candidate segment); greedy_parse then walks them.
struct Pick {
  int32_t score = INT32_MIN;
  uint32_t len = 0;  // 0 = no reference
  uint32_t key = 0;  // backward distance or dictionary token
};
void greedy_picks(const CandView& cv, uint32_t K, uint32_t window, uint32_t n, uint32_t begin,
                  uint32_t end, std::vector<Pick>& picks);
void greedy_parse(const uint8_t* data, uint32_t n, const std::vector<Pick>& picks,
                  std::vector<BrotliToken>& tokens, std::vector<uint8_t>& lits);

// Expands tokens; dict words via libbrotli. Returns false with *err_pos on a malformed token.
bool expand(const std::vector<BrotliToken>& tokens, const std::vector<uint8_t>& lits,
            std::vector<uint8_t>& out, size_t* err_pos);

// Estimated bits per block of block_bytes (commands by copy position, literals by position):
// Shannon bits of the command and distance symbols + all extra bits (from CmdEncoder results)
// + literal bits, either order-0 (`order0`) or with RFC 7932 literal context modeling (`ctx`:
// 64 contexts from the two previous bytes, the best of the 4 context modes per block, no
// clustering / table costs). context_lut = PrefixCodeLUT::context_lut (4 x 512 bytes).
struct Estimate {
  double order0 = 0;
  double ctx = 0;
};
Estimate estimate_bits(const uint8_t* data, const std::vector<BrotliToken>& tokens,
                       const std::vector<uint8_t>& lits, const std::vector<CmdEncResult>& enc,
                       uint32_t block_bytes, const uint8_t* context_lut);

}  // namespace vbr::zref
