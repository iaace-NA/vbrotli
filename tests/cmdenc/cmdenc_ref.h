// CPU side of the Milestone 3 command encoder (see src/common/vbr_cmdenc_abi.h):
//   * encode_reference: straightforward SEQUENTIAL encoder (ring buffer kept in memory and
//     updated per token, literal-only tokens accumulated into a pending insert length), the
//     reference the GPU's parallel formulation must match bit for bit;
//   * encode_libbrotli: the same mapping driven through libbrotli's own encoder functions
//     (InitCommand / InitInsertCommand / ComputeDistanceCode, brotli_cmd_oracle.c);
//   * decode_check: RFC 7932 decoder-side semantic check (symbols -> insert/copy/distance,
//     libbrotli decoder ring-buffer emulation) against the tokens;
//   * token stream generators (random + adversarial profiles).
#pragma once

#include "rfc7932_consts.h"
#include "vbr_cmdenc_abi.h"
#include "vbr_shared.h"

#include <cstdint>
#include <string>
#include <vector>

struct BrotliTransforms;

namespace vbr {
namespace cmdenc {

constexpr uint32_t kRingStart[4] = {4u, 11u, 15u, 16u};  // RFC 7932 §4 initial ring

// Builds CmdEncMeta from the RFC tables.
CmdEncMeta make_meta(const PrefixCodeLUT& lut, const DictLUT& dict_lut, uint32_t lgwin,
                     uint32_t npostfix, uint32_t ndirect, const uint32_t ring_init[4]);

// Sequential reference encoder.
void encode_reference(const std::vector<BrotliToken>& tokens, const CmdEncMeta& meta,
                      std::vector<CmdEncResult>& out, CmdEncState& state);

// Same results computed with libbrotli's encoder functions (enc/command.h InitCommand,
// InitInsertCommand, PrefixEncodeCopyDistance; ComputeDistanceCode and the dist_cache update
// rule of enc/backward_references*.{c,h}). Error tokens are only flagged (VBR_CE_F_ERROR, the
// detail bits are taken from the reference). Valid streams only for meaningful results.
void encode_libbrotli(const std::vector<BrotliToken>& tokens, const CmdEncMeta& meta,
                      std::vector<CmdEncResult>& out);

// RFC 7932 decoder-side semantic check of `enc` against `tokens` (requires no error
// results). Also checks the final ring against state.ring_out and the command count.
bool decode_check(const std::vector<BrotliToken>& tokens, const PrefixCodeLUT& lut,
                  const CmdEncMeta& meta, const std::vector<CmdEncResult>& enc,
                  const CmdEncState& state, std::string& err);

// Closed-form length codes / CombineLengthCodes vs. the PrefixCodeLUT tables (all lengths,
// all code pairs). Returns false with a message on the first disagreement.
bool check_length_tables(const PrefixCodeLUT& lut, std::string& err);

// --- token stream generation ---------------------------------------------------------------

enum class Profile {
  kMixed,        // random mix: ring repeats / +-1..3, short/direct/far distances, dict refs,
                 // literal-only and empty tokens, long lengths
  kRle,          // long runs of one distance (d = 1..4), interleaved dict refs
  kAlternate,    // A,B,A,B,... and rotating among 4..6 distances (short codes 1..3)
  kRingInit,     // distances near the initial ring values 4/11/15/16 at small positions
  kLiterals,     // many literal-only / empty tokens, long merged inserts (insert code 23)
  kDictHeavy,    // mostly dictionary refs, dict between equal-distance copies
  kWindowEdge,   // small lgwin, distances == max_distance and near it
  kBench,        // short random tokens for throughput
};

struct GenOptions {
  uint64_t seed = 1;
  size_t num_tokens = 4096;
  uint32_t lgwin = 22;
  uint32_t start_pos = 0;  // out_offset of token 0
  Profile profile = Profile::kMixed;
};

const char* profile_name(Profile p);

std::vector<BrotliToken> generate_tokens(const GenOptions& opt, const DictLUT& dict_lut,
                                         const uint8_t* dict_data,
                                         const BrotliTransforms* transforms);

}  // namespace cmdenc
}  // namespace vbr
