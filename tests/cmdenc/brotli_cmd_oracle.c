/* libbrotli oracle for the command encoder test: runs libbrotli's own encoder-side command
   construction (enc/command.h InitCommand / InitInsertCommand, which use enc/prefix.h
   PrefixEncodeCopyDistance and GetLengthCode / CombineLengthCodes) and ComputeDistanceCode.
   Compiled as C against the libbrotli internal headers (vbr_brotli include dirs). */

#include "brotli_cmd_oracle.h"

#include "enc/command.h"

/* Verbatim copy of libbrotli v1.2.1 enc/backward_references.c ComputeDistanceCode (a static
   function there, so it cannot be linked). */
static BROTLI_INLINE size_t ComputeDistanceCode(size_t distance, size_t max_distance,
                                                const int* dist_cache) {
  if (distance <= max_distance) {
    size_t distance_plus_3 = distance + 3;
    size_t offset0 = distance_plus_3 - (size_t)dist_cache[0];
    size_t offset1 = distance_plus_3 - (size_t)dist_cache[1];
    if (distance == (size_t)dist_cache[0]) {
      return 0;
    } else if (distance == (size_t)dist_cache[1]) {
      return 1;
    } else if (offset0 < 7) {
      return (0x9750468 >> (4 * offset0)) & 0xF;
    } else if (offset1 < 7) {
      return (0xFDB1ACE >> (4 * offset1)) & 0xF;
    } else if (distance == (size_t)dist_cache[2]) {
      return 2;
    } else if (distance == (size_t)dist_cache[3]) {
      return 3;
    }
  }
  return distance + BROTLI_NUM_DISTANCE_SHORT_CODES - 1;
}

static void fill(const Command* cmd, VbrOracleCmd* out) {
  uint32_t copylen_code = CommandCopyLenCode(cmd);
  uint16_t inscode = GetInsertLengthCode(cmd->insert_len_);
  uint16_t copycode = GetCopyLengthCode(copylen_code);
  out->cmd_prefix = cmd->cmd_prefix_;
  out->ins_extra = cmd->insert_len_ - GetInsertBase(inscode);
  out->ins_nbits = GetInsertExtra(inscode);
  out->copy_extra = copylen_code - GetCopyBase(copycode);
  out->copy_nbits = GetCopyExtra(copycode);
  /* brotli_bit_stream.c StoreDataWithHuffmanCodes: the distance is written iff
     CommandCopyLen(&cmd) && cmd.cmd_prefix_ >= 128. */
  out->has_dist = (CommandCopyLen(cmd) != 0 && cmd->cmd_prefix_ >= 128) ? 1u : 0u;
  out->dist_sym = cmd->dist_prefix_ & 0x3FFu;
  out->dist_nbits = cmd->dist_prefix_ >> 10;
  out->dist_extra = cmd->dist_extra_;
}

uint32_t vbr_oracle_command(uint32_t insertlen, uint32_t copylen, int32_t copylen_code_delta,
                            uint32_t distance, uint32_t max_distance, int32_t dist_cache[4],
                            uint32_t npostfix, uint32_t ndirect, VbrOracleCmd* out) {
  BrotliDistanceParams dp;
  Command cmd;
  size_t distance_code;
  dp.distance_postfix_bits = npostfix;
  dp.num_direct_distance_codes = ndirect;
  dp.alphabet_size_max = 0;
  dp.alphabet_size_limit = 0;
  dp.max_distance = 0;
  distance_code = ComputeDistanceCode(distance, max_distance, dist_cache);
  /* enc/backward_references_inc.h: the cache is updated for backward references whose
     distance code is not 0 (dictionary distances exceed max_distance). */
  if (distance <= max_distance && distance_code > 0) {
    dist_cache[3] = dist_cache[2];
    dist_cache[2] = dist_cache[1];
    dist_cache[1] = dist_cache[0];
    dist_cache[0] = (int)distance;
  }
  InitCommand(&cmd, &dp, insertlen, copylen, copylen_code_delta, distance_code);
  fill(&cmd, out);
  return (uint32_t)distance_code;
}

void vbr_oracle_insert_command(uint32_t insertlen, VbrOracleCmd* out) {
  Command cmd;
  InitInsertCommand(&cmd, insertlen);
  fill(&cmd, out);
}
