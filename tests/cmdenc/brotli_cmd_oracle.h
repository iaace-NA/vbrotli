/* libbrotli-backed oracle for the command encoder test (C interface, brotli_cmd_oracle.c). */
#ifndef VBR_BROTLI_CMD_ORACLE_H
#define VBR_BROTLI_CMD_ORACLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VbrOracleCmd {
  uint32_t cmd_prefix;  /* command symbol */
  uint32_t ins_extra, ins_nbits;
  uint32_t copy_extra, copy_nbits;
  uint32_t has_dist;    /* distance symbol written by libbrotli's bit writer */
  uint32_t dist_sym, dist_nbits, dist_extra;
} VbrOracleCmd;

/* One libbrotli command: ComputeDistanceCode(distance, max_distance, dist_cache), the
   dist_cache update of enc/backward_references_inc.h, then InitCommand(insertlen, copylen,
   copylen_code_delta, distance_code). Returns the intermediate distance code. */
uint32_t vbr_oracle_command(uint32_t insertlen, uint32_t copylen, int32_t copylen_code_delta,
                            uint32_t distance, uint32_t max_distance, int32_t dist_cache[4],
                            uint32_t npostfix, uint32_t ndirect, VbrOracleCmd* out);

/* libbrotli InitInsertCommand (final insert-only command of a meta-block). */
void vbr_oracle_insert_command(uint32_t insertlen, VbrOracleCmd* out);

#ifdef __cplusplus
}
#endif

#endif
