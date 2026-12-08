// GPU RFC 7932 decoder: stream driver shared by parse_subgroup.comp (M1, inline output) and
// parse_tokens.comp (M2 Pass 1, token output): DecState init, the resumable meta-block loop
// (dec_run) and the save / restore of a job across dispatches. Requires dec_globals.glsl,
// dec_huffman.glsl, dec_metablock.glsl and dec_commands.glsl.
//
// Resumable dispatches (amdgpu resets a compute ring whose job runs too long, so a long stream must
// not be decoded in one dispatch):
//   - Every dispatch gives each worker a work budget (DecodePush.budget, in units of roughly one
//     literal: 1 per literal, 2 per command, 256 per meta-block header + 64 + alphabet size per
//     prefix code + size / 2 per context map + 64 + size per inverse move-to-front transform
//     + 16 per literal block type (trivial-map detection), 8 + length / 64 per back-reference,
//     uncompressed length / 64, and in token mode 4 + 8 per step per chase). The decoder checks
//     it only at points where its whole state is in `s` + the g_* below (a meta-block header
//     start, the start of each context map and of each tree of the compressed header, a command
//     start, a literal-loop iteration start, a chase yield) and sets g_suspend instead of
//     continuing.
//   - Work that cannot be interrupted between two such points is bounded independently of the
//     budget (security audit): the inverse move-to-front transform of a context map runs on the
//     whole subgroup in shared memory (dec_imtf_coop, O(256 / lanes) per entry), a Tier-2 chase
//     runs at most VBR_T2_CHASE_STEPS steps per yield (parse_tokens.comp), one prefix code is
//     read and built per budget check.
//   - The worker then saves DecState + the driver / command-loop / token-sink globals into its
//     scratch slice (DecSaved at VBR_DEC_SAVE_OFF, past the refdec layout), records the job's
//     queue position in its control resume slot (vbr_decode_abi.h), writes the result
//     VBR_DEC_IN_PROGRESS and stops for this dispatch. Its scratch slice (Huffman tables, context
//     maps) is left untouched, because the next dispatch's worker with the same index resumes
//     that job first, before taking new ones.
//   - Restoring reloads exactly the saved values, so the decode continues bit-identically.

#ifndef VBR_DEC_DRIVER_GLSL
#define VBR_DEC_DRIVER_GLSL

// Words of the worker's scratch slice used past the refdec layout (VBR_SCR_TOTAL_WORDS = 690876,
// even => the save area is 8-byte aligned): 256 words of saved state, then (token mode) the chase
// memo list. Total 690876 + 256 + 65536 = 756668 words <= VBR_DEC_SCRATCH_BYTES / 4 = 786432
// (checked by static_asserts in batch_decoder.cpp / tier2_decoder.cpp).
#define VBR_DEC_SAVE_OFF VBR_SCR_TOTAL_WORDS
#define VBR_DEC_SAVE_WORDS 256u
#define VBR_DEC_MEMO_OFF (VBR_DEC_SAVE_OFF + VBR_DEC_SAVE_WORDS)
#define VBR_DEC_MEMO_WORDS 65536u

struct DecSaved {
  DecState st;
  uint phase;
  uint cmd_stage;
  uint lit_rem;
  uint x[32];  // token-mode sink state, statistics, header step, chase in progress
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer DecSaveBuf {
  DecSaved v;
};

// Token-mode statistics (reported in the Tier-2 result, saved across dispatches).
uint g_st_chases;
uint g_st_hops;
uint g_st_max_hops;

// refdec decode(): DecState zero-initialised, then the stream constants.
void dec_init(uint in_size, uint out_capacity) {
  s.br_val = uint64_t(0);
  s.br_bits = 0u;
  s.br_next = 0u;
  s.in_size = in_size;
  s.out_capacity = out_capacity;
  s.total = g_out_start;  // 0 for whole streams
  s.status = VBR_DEC_OK;
  s.detail = VBR_REFDEC_DETAIL_NONE;
  s.window_bits = 0u;
  s.max_backward_distance = 0u;
  s.is_last = 0u;
  s.is_uncompressed = 0u;
  s.is_metadata = 0u;
  s.mb_remaining = 0u;
  for (uint t = 0u; t < 3u; ++t) {
    s.num_block_types[t] = 0u;
    s.block_length[t] = 0u;
  }
  for (uint t = 0u; t < 6u; ++t) s.block_type_rb[t] = 0u;
  s.npostfix = 0u;
  s.ndirect = 0u;
  s.num_lit_trees = 0u;
  s.num_dist_trees = 0u;
  s.dist_alphabet_size = 0u;
  s.lit_cmap_off = 0u;
  s.lit_lut_off = 0u;
  s.lit_trivial = 0u;
  s.lit_tree = 0u;
  s.cmd_tree = 0u;
  s.dist_cmap_off = 0u;
  s.dist_context = 0u;
  s.distance = 0u;
  s.copy_length = 0u;
  s.dist_rb[0] = 16u;
  s.dist_rb[1] = 15u;
  s.dist_rb[2] = 11u;
  s.dist_rb[3] = 4u;
  s.dist_rb_idx = 0u;
  s.h_symbol = 0u;
  s.h_repeat = 0u;
  s.h_space = 0u;
  s.h_prev_code_len = 0u;
  s.h_repeat_code_len = 0u;
  // The st_* coverage counters are not ported (refdec_state.h allows dropping them); zeroed so
  // the saved state is deterministic.
  s.st_metablocks = 0u;
  s.st_metadata_blocks = 0u;
  s.st_uncompressed_blocks = 0u;
  s.st_commands = 0u;
  s.st_dict_refs = 0u;
  s.st_lit_switches = 0u;
  s.st_cmd_switches = 0u;
  s.st_dist_switches = 0u;
  s.st_nontrivial_cmaps = 0u;
  s.st_cmap_rle = 0u;
  s.st_cmap_imtf = 0u;
  s.st_complex_codes = 0u;
  s.st_simple_codes = 0u;
  s.st_max_block_types = 0u;
  s.st_max_npostfix = 0u;
  s.st_max_ndirect = 0u;
  g_phase = DEC_PH_START;
  g_hdr = 0u;
  g_hdr_next = 0u;
  g_pend_kind = 0u;
  g_pend_len = 0u;
  g_cmd_stage = DEC_CMD_READ;
  g_lit_rem = 0u;
  g_suspend = 0u;
#ifdef VBR_DEC_TOKENS
  g_ntok = 0u;
  g_tok_o = 0u;
  g_nlit = 0u;
  g_run_lit = 0u;
  g_p1 = 0u;  // refdec: p1 = p2 = 0 before the first byte
  g_p2 = 0u;
  g_pok = 3u;
  g_chase = 0u;
  g_last_tok = uvec4(0xFFFFFFFFu);
  g_ch_on = 0u;
  g_ch_qa = 0u;
  g_ch_qb = 0u;
  g_ch_pend = 0u;
  g_ch_va = 0u;
  g_ch_vb = 0u;
  g_ch_na = 0u;
  g_ch_nb = 0u;
  g_ch_steps = 0u;
#endif
  g_st_chases = 0u;
  g_st_hops = 0u;
  g_st_max_hops = 0u;
  if ((g_job_flags & VBR_DEC_JOB_BLOCK) != 0u) {
    // Indexed block job: no stream header; WBITS comes from the job, decoding starts at the
    // block's first meta-block header (dec_run skips DEC_PH_START).
    uint wbits = g_job_flags & VBR_DEC_JOB_WBITS_MASK;
    s.window_bits = wbits;
    s.max_backward_distance = wbits >= 10u ? (1u << wbits) - 16u : 0u;
    g_phase = DEC_PH_HEADER;
    if (wbits < 10u || wbits > 24u || g_out_start > out_capacity) {
      fail_format(VBR_DEC_DETAIL_BLOCK_JOB);
    }
  }
}

void dec_save(uint64_t slice_addr) {
  DecSaveBuf sv = DecSaveBuf(slice_addr + uint64_t(VBR_DEC_SAVE_OFF) * 4ul);
  sv.v.st = s;
  sv.v.phase = g_phase;
  sv.v.cmd_stage = g_cmd_stage;
  sv.v.lit_rem = g_lit_rem;
#ifdef VBR_DEC_TOKENS
  sv.v.x[0] = g_ntok;
  sv.v.x[1] = g_tok_o;
  sv.v.x[2] = g_nlit;
  sv.v.x[3] = g_run_lit;
  sv.v.x[4] = g_p1;
  sv.v.x[5] = g_p2;
  sv.v.x[6] = g_pok;
  sv.v.x[12] = g_ch_on;
  sv.v.x[13] = g_ch_qa;
  sv.v.x[14] = g_ch_qb;
  sv.v.x[15] = g_ch_pend;
  sv.v.x[16] = g_ch_va;
  sv.v.x[17] = g_ch_vb;
  sv.v.x[18] = g_ch_na;
  sv.v.x[19] = g_ch_nb;
  sv.v.x[20] = g_ch_steps;
#endif
  sv.v.x[7] = g_st_chases;
  sv.v.x[8] = g_st_hops;
  sv.v.x[9] = g_st_max_hops;
  sv.v.x[10] = g_hdr;
  sv.v.x[11] = g_hdr_next;
}

void dec_restore(uint64_t slice_addr) {
  DecSaveBuf sv = DecSaveBuf(slice_addr + uint64_t(VBR_DEC_SAVE_OFF) * 4ul);
  s = sv.v.st;
  g_phase = sv.v.phase;
  g_cmd_stage = sv.v.cmd_stage;
  g_lit_rem = sv.v.lit_rem;
  g_pend_kind = 0u;
  g_pend_len = 0u;
  g_suspend = 0u;
#ifdef VBR_DEC_TOKENS
  g_ntok = sv.v.x[0];
  g_tok_o = sv.v.x[1];
  g_nlit = sv.v.x[2];
  g_run_lit = sv.v.x[3];
  g_p1 = sv.v.x[4];
  g_p2 = sv.v.x[5];
  g_pok = sv.v.x[6];
  g_chase = 0u;
  g_last_tok = uvec4(0xFFFFFFFFu);
  g_ch_on = sv.v.x[12];
  g_ch_qa = sv.v.x[13];
  g_ch_qb = sv.v.x[14];
  g_ch_pend = sv.v.x[15];
  g_ch_va = sv.v.x[16];
  g_ch_vb = sv.v.x[17];
  g_ch_na = sv.v.x[18];
  g_ch_nb = sv.v.x[19];
  g_ch_steps = sv.v.x[20];
#endif
  g_st_chases = sv.v.x[7];
  g_st_hops = sv.v.x[8];
  g_st_max_hops = sv.v.x[9];
  g_hdr = sv.v.x[10];
  g_hdr_next = sv.v.x[11];
}

// The leader must hand control to the whole subgroup (pending copy, chase) or stop (suspend).
bool dec_yielding() {
#ifdef VBR_DEC_TOKENS
  return g_pend_len != 0u || g_suspend != 0u || g_chase != 0u;
#else
  return g_pend_len != 0u || g_suspend != 0u;
#endif
}

// The refdec's decode() body (window bits + meta-block loop), made resumable. Runs on the leader
// lane until the stream ends / fails (returns true) or it yields (returns false; dec_yielding():
// the subgroup performs a pending copy / chase and calls again, or the job is suspended). Phases:
//   HEADER   = top of the refdec's meta-block loop,
//   COMMANDS = inside process_commands() (resumed after each yield),
//   CHEADER  = inside the compressed meta-block header (decode_compressed_header, resumed after
//              each IMTF yield / suspension),
//   TAIL     = the refdec's loop tail ("if (is_last) { jump to byte boundary; break; }").
// A failed status always ends the loop at the next iteration, exactly where the refdec breaks.
bool dec_run() {
  if (g_phase == DEC_PH_START) {
    decode_window_bits();
    s.max_backward_distance = (1u << s.window_bits) - 16u;  // BROTLI_WINDOW_GAP
    g_phase = DEC_PH_HEADER;
  }
  // Each iteration either finishes a phase or yields; HEADER consumes >= 2 bits per meta-block.
  for (;;) {
    if (s.status != VBR_DEC_OK) break;
    if (g_phase == DEC_PH_CHEADER) {
      if (!decode_compressed_header()) {
        if (s.status != VBR_DEC_OK) break;
        return false;  // IMTF yield or suspension (dec_yielding())
      }
      g_phase = DEC_PH_COMMANDS;
      g_cmd_stage = DEC_CMD_READ;
      continue;
    }
    if (g_phase == DEC_PH_COMMANDS) {
      process_commands();
      if (dec_yielding()) return false;
      g_phase = DEC_PH_TAIL;
      continue;
    }
    if (g_phase == DEC_PH_TAIL) {
      if (s.is_last != 0u) {
        br_jump_to_byte_boundary(VBR_REFDEC_DETAIL_FORMAT_PADDING);
        break;
      }
      g_phase = DEC_PH_HEADER;
      continue;
    }
    // DEC_PH_HEADER (resumable point: nothing of this meta-block is read yet)
    // Block job: the block ends where its byte range ends, at a meta-block boundary.
    if ((g_job_flags & VBR_DEC_JOB_BLOCK) != 0u && (s.br_bits & 7u) == 0u &&
        br_consumed() == s.in_size) {
      break;
    }
    if (g_budget == 0u) {
      g_suspend = 1u;
      return false;
    }
    g_budget -= min(g_budget, 256u);
    metablock_begin();
    decode_metablock_header();
    if (s.status != VBR_DEC_OK) break;
    if (s.is_metadata != 0u || s.is_uncompressed != 0u) {
      br_jump_to_byte_boundary(VBR_REFDEC_DETAIL_FORMAT_PADDING);
      if (s.status != VBR_DEC_OK) break;
    }
    g_phase = DEC_PH_TAIL;
    if (s.is_metadata != 0u) {
      skip_metadata_block();
    } else if (s.mb_remaining != 0u) {
      if (s.mb_remaining > s.out_capacity - s.total) {
        fail(VBR_DEC_ERR_OUTPUT_OVERFLOW, VBR_REFDEC_DETAIL_OUTPUT_OVERFLOW);
        break;
      }
      if (s.is_uncompressed != 0u) {
        copy_uncompressed_block();
        if (g_pend_len != 0u) return false;
      } else {
        g_phase = DEC_PH_CHEADER;
        g_hdr = DEC_HS_BLOCKS;
      }
    }
  }
  return true;
}

#endif  // VBR_DEC_DRIVER_GLSL
