// GPU RFC 7932 decoder (Milestone 1): global state, buffer views, status helpers.
// Part of the line-by-line GLSL port of src/refdec/brotli_refdec.cpp (see parse_subgroup.comp).
//
// The refdec's `Ctx` (four top-level arrays) becomes the global buffer references below and its
// `DecState& s` becomes the global `s`. Buffer references are globals, never function parameters
// (shaderc's optimizer miscompiles several distinct buffer_reference parameters, see
// src/shaders/common/static_dict.glsl).
//
// The includer enables GL_EXT_buffer_reference, GL_EXT_control_flow_attributes,
// GL_EXT_scalar_block_layout,
// GL_EXT_shader_8bit_storage, GL_EXT_shader_16bit_storage and
// GL_EXT_shader_explicit_arithmetic_types, then includes vbr_decode_abi.h, vbr_shared.h,
// rfc7932_consts.h, refdec_layout.h and refdec_state.h.

#ifndef VBR_DEC_GLOBALS_GLSL
#define VBR_DEC_GLOBALS_GLSL

// ---- buffer views --------------------------------------------------------------------------------
// Input stream as little-endian words (readable, zero padded, up to round_up(in_size, 4) + 8).
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer DecInWords {
  uint w[];
};
// Output bytes = the sliding window. `coherent`: other lanes of the subgroup write long copies
// (parse_subgroup.comp) that the leader lane reads back after a subgroup barrier.
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer DecOutBytes {
  uint8_t b[];
};
// This worker's scratch arena (refdec_layout.h), VBR_SCR_TOTAL_WORDS words used.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer DecScrWords {
  uint w[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer DecPrefixLut {
  PrefixCodeLUT lut;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer DecDictLut {
  DictLUT lut;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer DecTransforms {
  TransformEntry e[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer DecBytes {
  uint8_t b[];
};

// ---- globals (refdec Ctx + DecState) -------------------------------------------------------------
DecInWords g_in;
DecOutBytes g_out;
DecScrWords g_scr;
DecPrefixLut g_pre;
DecDictLut g_dlut;
DecTransforms g_tr;
DecBytes g_dict;
DecBytes g_aff;

DecState s;

// Deferred copy handed from the leader lane to the whole subgroup (parse_subgroup.comp). The
// refdec performs these copies inline; here the leader records them, updates the state exactly as
// the refdec does, and yields; all lanes then copy, then the leader resumes.
#define DEC_PEND_BACKREF 1u  // out[dst + k] = out[src + k % dist]   (k < len)
#define DEC_PEND_INPUT 2u    // out[dst + k] = input byte src + k     (k < len)
uint g_pend_kind;
uint g_pend_dst;
uint g_pend_src;
uint g_pend_len;   // 0 = nothing pending
uint g_pend_dist;

// Resumable top-level phase of decode() (the refdec's meta-block loop, see dec_run()).
#define DEC_PH_START 0u
#define DEC_PH_HEADER 1u
#define DEC_PH_COMMANDS 2u
#define DEC_PH_TAIL 3u
uint g_phase;

#define VBR_REFDEC_BLOCK_SIZE_CAP (1u << 24)
#define VBR_REFDEC_MAX_ALLOWED_DISTANCE 0x7FFFFFFCu
#define VBR_REFDEC_INVALID_DISTANCE 0x7FFFFFFFu

// ---- memory accessors ----------------------------------------------------------------------------
// Every access stays inside this worker's scratch slice and every write inside
// [out_addr, out_addr + out_capacity), even if the decoder logic were wrong (the refdec's own
// bounds make the guards no-ops).
uint scr(uint i) { return g_scr.w[min(i, VBR_SCR_TOTAL_WORDS - 1u)]; }
void scr_set(uint i, uint v) {
  if (i < VBR_SCR_TOTAL_WORDS) g_scr.w[i] = v;
}
uint out_at(uint i) { return uint(g_out.b[i]); }
void out_set(uint i, uint v) {
  if (i < s.out_capacity) g_out.b[i] = uint8_t(v);
}

// ================================================================================================
// Status
// ================================================================================================

void fail(uint status, uint detail) {
  if (s.status == VBR_DEC_OK) {
    s.status = status;
    s.detail = detail;
  }
}

void fail_format(uint detail) { fail(VBR_DEC_ERR_FORMAT, detail); }

void fail_truncated() { fail(VBR_DEC_ERR_TRUNCATED, VBR_REFDEC_DETAIL_TRUNCATED); }

// ================================================================================================
// Bit reader (libbrotli bit_reader.h): LSB-first, 64-bit accumulator, bytes < in_size only.
// ================================================================================================

uint in_byte(uint i) { return (g_in.w[i >> 2] >> ((i & 3u) << 3)) & 0xFFu; }

// Tops the accumulator up with the next 1..4 input bytes if it holds <= 32 bits.
void br_fill() {
  if (s.br_bits > 32u || s.br_next >= s.in_size) return;
  uint q = s.br_next >> 2;
  uint sh = (s.br_next & 3u) << 3;
  uint64_t pair = uint64_t(g_in.w[q]) | (uint64_t(g_in.w[q + 1u]) << 32);
  uint word = uint(pair >> sh);
  uint take = s.in_size - s.br_next;
  if (take >= 4u) {
    take = 4u;
  } else {
    word &= (1u << (take << 3)) - 1u;  // bytes >= in_size are not part of the stream
  }
  s.br_val |= uint64_t(word) << s.br_bits;
  s.br_bits += take << 3;
  s.br_next += take;
}

// Low n bits of the accumulator (n <= 24).
uint br_peek(uint n) { return uint(s.br_val) & ((1u << n) - 1u); }

void br_drop(uint n) {
  s.br_val >>= n;
  s.br_bits -= n;
}

// Reads n bits (0 <= n <= 24) (libbrotli BrotliSafeReadBits).
uint br_read(uint n) {
  if (s.br_bits < n) {
    br_fill();
    if (s.br_bits < n) {
      fail_truncated();
      return 0u;
    }
  }
  uint v = br_peek(n);
  br_drop(n);
  return v;
}

// libbrotli BrotliJumpToByteBoundary: the skipped bits must be zero.
void br_jump_to_byte_boundary(uint detail) {
  uint pad = s.br_bits & 7u;
  uint v = br_peek(pad);
  br_drop(pad);
  if (v != 0u) fail_format(detail);
}

// Input bytes consumed so far.
uint br_consumed() { return s.br_next - (s.br_bits >> 3); }

#endif  // VBR_DEC_GLOBALS_GLSL
