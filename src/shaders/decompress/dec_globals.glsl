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

// Job frame (vbr_decode_abi.h DecodeJob.out_start / flags). Whole streams: 0 / 0, and the decoder
// is exactly the refdec. Indexed block jobs (Tier 1): the output position starts at g_out_start,
// back-references may not reach below it, and the literal context bytes before it come from
// g_prev (bits 0..7 = byte g_out_start - 1, bits 8..15 = byte g_out_start - 2). Set by the
// includer for every job (also on resume; they are not part of the saved state).
uint g_out_start = 0u;
uint g_prev = 0u;
uint g_job_flags = 0u;

// Deferred copy handed from the leader lane to the whole subgroup (parse_subgroup.comp). The
// refdec performs these copies inline; here the leader records them, updates the state exactly as
// the refdec does, and yields; all lanes then copy, then the leader resumes.
#define DEC_PEND_BACKREF 1u  // out[dst + k] = out[src + k % dist]   (k < len)
#define DEC_PEND_INPUT 2u    // out[dst + k] = input byte src + k     (k < len)
#define DEC_PEND_IMTF 3u     // inverse move-to-front of scratch[dst, dst + len) (context map),
                             // done by the whole subgroup (dec_metablock.glsl dec_imtf_coop)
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
#define DEC_PH_CHEADER 4u  // inside the compressed meta-block header (resumable steps, g_hdr)
uint g_phase;

// Resumable compressed meta-block header (dec_metablock.glsl decode_compressed_header): step in
// bits 0..3, tree group in bits 4..5 and tree index in bits 8..16 (step DEC_HS_TREES), and the
// scratch offset where the next tree of the group goes. Saved across dispatches.
uint g_hdr;
uint g_hdr_next;

#ifdef VBR_DEC_TOKENS
// ---- Tier-2 token mode (parse_tokens.comp, Milestone 2 Pass 1) ------------------------------------
// Compile-time switch: with VBR_DEC_TOKENS defined the decoder emits BrotliToken[] + LiteralBuf
// instead of writing back-references / uncompressed bytes into out[] (see dec_commands.glsl and
// parse_tokens.comp for the full design). Parsing, every check and every status / detail code are
// unchanged; only the output sinks differ. parse_subgroup.comp does not define it and compiles to
// exactly the M1 decoder.
//
// Per-stream buffers (all written by the leader lane, read by every lane of the subgroup during a
// p1/p2 chase after a subgroup memory barrier, hence `coherent`):
//   g_tok  BrotliToken[tok_cap] as uvec4 {out_offset (stream-local), lit_offset (global LiteralBuf
//          offset), lit_len | copy_len << 16, dist_or_dict}
//   g_lit  the GLOBAL LiteralBuf (all streams); this stream's region starts at g_lit_base
//   g_blk  one uvec2 per 32-byte output block b: .x = index of the token containing byte 32 * b,
//          .y = bit k set: out[32 * b + k] is already final in out[] (chase memo, zeroed by host)
layout(buffer_reference, std430, buffer_reference_align = 16) coherent buffer DecTokens {
  uvec4 t[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer DecLitBytes {
  uint8_t b[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) coherent buffer DecBlocks {
  uvec2 e[];
};
DecTokens g_tok;
DecLitBytes g_lit;
DecBlocks g_blk;
uint g_tok_cap;   // capacity of g_tok (host: out_capacity + region / 65535 + 2 >= every need)
uint g_ntok;      // tokens emitted so far
uint g_tok_o;     // stream-local output offset where the next token starts (= end of the last one)
uint g_lit_base;  // global LiteralBuf offset of this stream's literal region (out_capacity bytes)
uint g_nlit;      // literals written so far (this stream)
uint g_run_lit;   // literals of the pending token (not emitted yet): LiteralBuf [g_nlit - run, g_nlit)
// Last two output bytes (the literal context, refdec decode_literals' p1 / p2) and whether each
// is known. A back-reference makes both unknown; literal / dictionary / uncompressed bytes are
// known; a chase (parse_tokens.comp) resolves unknown ones on demand.
uint g_p1;
uint g_p2;
uint g_pok;       // bit 0: g_p1 valid, bit 1: g_p2 valid
uint g_chase;     // != 0: yield, resolve out[total - 1] (bit 0) / out[total - 2] (bit 1)
uvec4 g_last_tok; // copy of the last emitted token (first chase step without a load); a cache:
                  // out_offset 0xFFFFFFFF = none
// A chase in progress (parse_tokens.comp): a chase runs at most VBR_T2_CHASE_STEPS steps per
// yield; an unfinished one keeps its state here (saved across dispatches) and continues at the
// next chase yield, which the literal loop requests again until g_pok has the bytes.
uint g_ch_on;     // 1: g_ch_* hold an unfinished chase
uint g_ch_qa;     // current position of chain a (p1) / b (p2)
uint g_ch_qb;
uint g_ch_pend;   // bit 0: chain a pending, bit 1: chain b pending
uint g_ch_va;     // resolved values
uint g_ch_vb;
uint g_ch_na;     // memo-list lengths (copy positions visited)
uint g_ch_nb;
uint g_ch_steps;  // steps taken so far by this chase
#define VBR_T2_DETAIL_TOKENS 0x7432u  // token capacity exhausted (VBR_DEC_ERR_SCRATCH; bug)
#endif  // VBR_DEC_TOKENS

// Resumable command loop (dec_commands.glsl process_commands): it returns inside the literal loop
// (token-mode chase, budget suspension) and continues from here.
#define DEC_CMD_READ 0u     // next: read an insert&copy command
#define DEC_CMD_LITS 1u     // next: decode the remaining g_lit_rem literals
#define DEC_CMD_COPY 2u     // next: distance + copy / dictionary word
                            // (bit 2 of g_cmd_stage: the command has an explicit distance code)
uint g_cmd_stage;
uint g_lit_rem;
// Per-dispatch work budget (DecodePush.budget, see dec_driver.glsl): decremented by the work done
// (1 per literal, 2 per command, 8 + len / 64 per back-reference, ...); when it reaches 0 at a resumable point the
// decoder sets g_suspend and yields, and the job's state is saved for the next dispatch.
uint g_budget;
uint g_suspend;
// Work units charged for the inverse move-to-front transform of a context map of `size` entries
// (dec_imtf_coop): 64 + size, i.e. 1 unit per entry, the worst case (every MTF index 255).
// Measured on the RX 9060 XT (RADV, wave32 and wave64): ~0.25-0.3 us per entry, about one literal.
#define VBR_DEC_IMTF_UNITS(size) (64u + (size))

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
// Output byte i (i >= g_out_start - 2) as literal context: bytes before the job's first output
// position come from the job (g_prev), never from out[] (another job may be writing them).
uint ctx_byte(uint i) {
  if (i >= g_out_start) return out_at(i);
  return i + 1u == g_out_start ? (g_prev & 0xFFu) : ((g_prev >> 8) & 0xFFu);
}
void out_set(uint i, uint v) {
  if (i < s.out_capacity) g_out.b[i] = uint8_t(v);
}

// ---- shared-memory caches of the literal hot path (leader lane only after init) -----------------
// Per literal with a non-trivial context map the refdec does context_lut[p1] | context_lut[p2],
// then context map -> tree index -> tree root: four dependent global loads before the Huffman
// lookup. The GPU keeps the 2 KiB context LUT in shared memory and caches tree roots per context
// id: s_lit_root[c] = (generation << 20) | root (roots < VBR_SCR_TOTAL_WORDS < 2^20), valid while
// its generation equals g_root_gen, which prepare_literal_decoding bumps whenever the literal block
// type (or meta-block) changes. Same values as the refdec's lookups, only cached.
shared uint s_ctx_lut[VBR_CONTEXT_LUT_BYTES / 4u];
shared uint s_lit_root[64];
uint g_root_gen;

// Called by every lane of the working subgroup once per dispatch, after g_pre is set.
void dec_init_shared(uint rank, uint lanes) {
  for (uint k = rank; k < VBR_CONTEXT_LUT_BYTES / 4u; k += lanes) {
    uint b = k * 4u;
    s_ctx_lut[k] = uint(g_pre.lut.context_lut[b]) | (uint(g_pre.lut.context_lut[b + 1u]) << 8) |
                   (uint(g_pre.lut.context_lut[b + 2u]) << 16) |
                   (uint(g_pre.lut.context_lut[b + 3u]) << 24);
  }
  for (uint k = rank; k < 64u; k += lanes) s_lit_root[k] = 0u;  // generation 0 = invalid
  g_root_gen = 1u;
  subgroupMemoryBarrierShared();
  subgroupBarrier();
}

uint lds_ctx_byte(uint i) { return (s_ctx_lut[i >> 2] >> ((i & 3u) << 3)) & 0xFFu; }

uint lds_context(uint lut_off, uint p1, uint p2) {
  return lds_ctx_byte(lut_off + p1) | lds_ctx_byte(lut_off + 256u + p2);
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

#ifdef VBR_DEC_TOKENS
// ================================================================================================
// Token sink (token mode only)
// ================================================================================================

// Appends one token {g_tok_o, lit_off, ll | cl << 16, d} (ll + cl >= 1, both <= 65535) and points
// the 32-byte block index at it for every block start inside its output range. Never fails for a
// correctly sized g_tok (every real token covers >= 1 output byte, so <= out_capacity of them).
void tok_put(uint lit_off, uint ll, uint cl, uint d) {
  if (g_ntok >= g_tok_cap) {
    fail(VBR_DEC_ERR_SCRATCH, VBR_T2_DETAIL_TOKENS);
    return;
  }
  uint o = g_tok_o;
  uint e = o + ll + cl;
  g_tok.t[g_ntok] = uvec4(o, lit_off, ll | (cl << 16), d);
  g_last_tok = uvec4(o, lit_off, ll | (cl << 16), d);
  for (uint b = (o + 31u) >> 5; b <= ((e - 1u) >> 5); ++b) g_blk.e[b].x = g_ntok;
  g_ntok += 1u;
  g_tok_o = e;
}

// Emits the pending literal run together with a copy part (cl may be 0: literal-only token).
void tok_emit(uint cl, uint d) {
  tok_put(g_lit_base + g_nlit - g_run_lit, g_run_lit, cl, d);
  g_run_lit = 0u;
}

// One literal byte appended to the stream (LiteralBuf + pending run; a full run of 65535 literals
// becomes a literal-only token). Updates p1 / p2 like the refdec's literal loop.
void lit_push(uint v) {
  if (g_nlit < s.out_capacity) g_lit.b[g_lit_base + g_nlit] = uint8_t(v);
  g_nlit += 1u;
  g_run_lit += 1u;
  if (g_run_lit == 65535u) tok_emit(0u, 0u);
  g_p2 = g_p1;
  g_p1 = v;
  g_pok = ((g_pok & 1u) << 1) | 1u;
}

// n literal bytes appended whose LiteralBuf bytes are written by someone else (the cooperative
// uncompressed-block copy): counters and literal-only tokens only.
void lit_advance(uint n) {
  while (n != 0u) {
    uint take = min(n, 65535u - g_run_lit);
    g_run_lit += take;
    g_nlit += take;
    n -= take;
    if (g_run_lit == 65535u) tok_emit(0u, 0u);
  }
}
#endif  // VBR_DEC_TOKENS

#endif  // VBR_DEC_GLOBALS_GLSL
