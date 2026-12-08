// lz77_materialize_common.glsl — shared definitions for the Pass-2
// materializer kernels (token_scan.comp, lz77_materialize_*.comp) and
// src/host/materializer.cpp (which mirrors the constants below; keep in sync).
//
// The including shader must enable GL_EXT_buffer_reference and
// GL_EXT_shader_explicit_arithmetic_types first.

#ifndef VBR_MATERIALIZE_COMMON_GLSL
#define VBR_MATERIALIZE_COMMON_GLSL

// Output tile handled by one lz77_materialize_tile workgroup.
#define VBR_MAT_TILE_SHIFT 12u
#define VBR_MAT_TILE (1u << VBR_MAT_TILE_SHIFT)  // 4096 bytes
#define VBR_MAT_LOCAL_SIZE 256u                  // 16 bytes (4 words) per invocation

// Materializer status words (uint32, zeroed at the start of every run).
#define VBR_MAT_ST_TOTAL 0u       // sum of lit_len + copy_len (wrapping)
#define VBR_MAT_ST_ERROR 1u       // VBR_MAT_ERR_* bits
#define VBR_MAT_ST_TICKET 2u      // tile kernel: in-order tile ticket counter
#define VBR_MAT_ST_PRIMARIES 3u   // bytes that waited for an earlier tile
#define VBR_MAT_ST_UNRESOLVED 5u  // bytes given up after the spin limit (must be 0)
#define VBR_MAT_ST_DICT_COUNT 6u  // dictionary tokens listed by token_scan
#define VBR_MAT_ST_WORDS 8u

#define VBR_MAT_ERR_SIZE 1u        // total != out_size
#define VBR_MAT_ERR_DICT 2u        // invalid dictionary token / length mismatch
#define VBR_MAT_ERR_DIST 4u        // distance 0 or reaching before the output start
#define VBR_MAT_ERR_LITERALS 8u    // literal run outside LiteralBuf
#define VBR_MAT_ERR_LOCAL 16u      // tile-local pointer jumping did not converge (bug)

// Persistent epoch word (never reset): token_scan increments it once per run;
// its low 22 bits tag the FINAL map entries of that run.
#define VBR_MAT_EPOCH_TAG(e) (((e) & 0x3FFFFFu) << 8)

// Global per-byte map (uint32 per output byte, whole tiles). Every entry of a
// tile is written before the tile publishes tile_state = 1 (this run):
//   0x80000000 | tag << 8 | value   FINAL: the byte's value for this run
//   0x40000000 | q                  PENDING: out[p] == out[q], q < p
// A reader polls an entry only after it has seen tile_state[tile] != 0, so it
// never sees an entry of another run (FINAL entries also carry this run's tag
// as a second guard).
#define VBR_MAP_FINAL 0x80000000u
#define VBR_MAP_PENDING 0x40000000u
#define VBR_MAP_KEY_MASK 0xFFFFFF00u  // FINAL bit + PENDING bit (0) + tag
#define VBR_MAP_VALUE_MASK 0x3FFFFFFFu

layout(buffer_reference, std430, buffer_reference_align = 4) buffer VbrMatU32 {
  uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer VbrMatU32x4 {
  uvec4 v[];
};
// BrotliToken viewed as 4 words: x out_offset, y lit_offset,
// z lit_len | copy_len << 16, w dist_or_dict.
layout(buffer_reference, std430, buffer_reference_align = 16) buffer VbrMatTokens {
  uvec4 t[];
};

#endif  // VBR_MATERIALIZE_COMMON_GLSL
