// CPU side of the command encoder test: sequential reference, libbrotli-driven oracle,
// RFC 7932 decoder-side semantic check, length-table cross-check. See cmdenc_ref.h.

#include "cmdenc_ref.h"

#include "brotli_cmd_oracle.h"

#include <algorithm>
#include <cstring>

namespace vbr {
namespace cmdenc {

CmdEncMeta make_meta(const PrefixCodeLUT& lut, const DictLUT& dict_lut, uint32_t lgwin,
                     uint32_t npostfix, uint32_t ndirect, const uint32_t ring_init[4]) {
  CmdEncMeta m{};
  m.lgwin = lgwin;
  m.npostfix = npostfix;
  m.ndirect = ndirect;
  for (int k = 0; k < 4; ++k) m.ring_init[k] = ring_init[k];
  for (int k = 0; k < VBR_NUM_INS_COPY_CODES; ++k) {
    m.ins_base[k] = lut.insert_len_base[k];
    m.ins_extra[k] = lut.insert_len_extra[k];
    m.copy_base[k] = lut.copy_len_base[k];
    m.copy_extra[k] = lut.copy_len_extra[k];
  }
  for (int k = 0; k < 32; ++k) m.dict_size_bits[k] = dict_lut.size_bits_by_length[k];
  return m;
}

namespace {

bool is_dict_tok(const BrotliToken& t) { return (t.dist_or_dict & 0x80000000u) != 0u; }

}  // namespace

void encode_reference(const std::vector<BrotliToken>& tokens, const CmdEncMeta& meta,
                      std::vector<CmdEncResult>& out, CmdEncState& state) {
  const size_t n = tokens.size();
  out.assign(n, CmdEncResult{});
  state = CmdEncState{};
  uint32_t ring[4] = {meta.ring_init[0], meta.ring_init[1], meta.ring_init[2],
                      meta.ring_init[3]};
  uint32_t prev_end = n ? tokens[0].out_offset : 0u;
  const uint32_t max_back = (1u << meta.lgwin) - 16u;

  for (size_t i = 0; i < n; ++i) {
    const BrotliToken& t = tokens[i];
    CmdEncResult& r = out[i];
    const bool is_dict = is_dict_tok(t);
    const uint32_t lit = t.lit_len;
    const uint32_t cl = t.copy_len;
    const bool lit_only = !is_dict && cl == 0u;
    if (lit_only && i + 1 != n) {  // literals carried into the next command
      r.cmd = VBR_CE_F_SKIP;
      continue;
    }
    const uint32_t pos = t.out_offset + lit;
    const uint32_t insert = pos - prev_end;
    prev_end = pos + cl;
    uint32_t err = insert > VBR_CE_MAX_INSERT ? VBR_CE_ERR_INSERT : 0u;
    if (lit_only && insert == 0u && err == 0u) {
      r.cmd = VBR_CE_F_SKIP;
      continue;
    }
    ++state.num_commands;

    uint32_t copy_len = 4u, code = 16u, flags = 0u;
    if (lit_only) {
      flags = VBR_CE_F_INSERT_ONLY;
    } else {
      const uint32_t max_distance = std::min(pos, max_back);
      if (is_dict) {
        const uint32_t word_len = (t.dist_or_dict >> 16) & 0xFFu;
        const uint32_t ndbits = word_len < 32u ? meta.dict_size_bits[word_len] : 0u;
        const uint32_t dist = vbr_ce_dict_distance(t.dist_or_dict, ndbits, max_distance);
        if (dist == 0u) err |= VBR_CE_ERR_DICT;
        copy_len = word_len;
        code = dist + 15u;
        flags = VBR_CE_F_DICT;
      } else {
        const uint32_t d = t.dist_or_dict;
        copy_len = cl;
        if (cl < 2u) err |= VBR_CE_ERR_COPY_LEN;
        if (d == 0u || d > max_distance) err |= VBR_CE_ERR_DISTANCE;
        code = vbr_ce_distance_code(d, max_distance, ring[0], ring[1], ring[2], ring[3]);
        if (d != ring[0]) {  // sequential ring update (code != 0)
          ring[3] = ring[2];
          ring[2] = ring[1];
          ring[1] = ring[0];
          ring[0] = d;
          ++state.num_pushes;
        }
      }
    }
    if (err != 0u) {
      r.cmd = VBR_CE_F_ERROR | err;
      state.error_bits |= err;
      continue;
    }
    const uint32_t ic = vbr_ce_insert_code(insert);
    const uint32_t jc = vbr_ce_copy_code(copy_len);
    const uint32_t sym = vbr_ce_combine(ic, jc, !lit_only && code == 0u);
    r.ins_extra = insert - meta.ins_base[ic];
    r.copy_extra = copy_len - meta.copy_base[jc];
    r.nbits = meta.ins_extra[ic] | (meta.copy_extra[jc] << 8);
    if (!lit_only && sym >= 128u) {
      const CeDistEnc de = vbr_ce_prefix_encode(code, meta.ndirect, meta.npostfix);
      flags |= VBR_CE_F_HAS_DIST;
      r.dist_sym = de.sym;
      r.dist_extra = de.extra;
      r.nbits |= de.nbits << 16;
    }
    r.cmd = sym | flags;
  }
  for (int k = 0; k < 4; ++k) state.ring_out[k] = ring[k];
}

void encode_libbrotli(const std::vector<BrotliToken>& tokens, const CmdEncMeta& meta,
                      std::vector<CmdEncResult>& out) {
  const size_t n = tokens.size();
  out.assign(n, CmdEncResult{});
  int32_t cache[4] = {int32_t(meta.ring_init[0]), int32_t(meta.ring_init[1]),
                      int32_t(meta.ring_init[2]), int32_t(meta.ring_init[3])};
  uint32_t prev_end = n ? tokens[0].out_offset : 0u;
  const uint32_t max_back = (1u << meta.lgwin) - 16u;  // BROTLI_MAX_BACKWARD_LIMIT

  for (size_t i = 0; i < n; ++i) {
    const BrotliToken& t = tokens[i];
    CmdEncResult& r = out[i];
    const bool is_dict = is_dict_tok(t);
    const bool lit_only = !is_dict && t.copy_len == 0u;
    if (lit_only && i + 1 != n) {
      r.cmd = VBR_CE_F_SKIP;
      continue;
    }
    const uint32_t pos = t.out_offset + t.lit_len;
    const uint32_t insert = pos - prev_end;
    prev_end = pos + t.copy_len;
    VbrOracleCmd oc{};
    uint32_t flags = 0u;
    if (lit_only) {
      if (insert == 0u) {
        r.cmd = VBR_CE_F_SKIP;
        continue;
      }
      vbr_oracle_insert_command(insert, &oc);
      flags = VBR_CE_F_INSERT_ONLY;
    } else {
      const uint32_t max_distance = std::min(pos, max_back);  // dictionary_start
      if (is_dict) {
        // RFC 7932 §8 word address computed independently of vbr_ce_dict_distance.
        const uint32_t word_len = (t.dist_or_dict >> 16) & 0x1Fu;
        const uint32_t idx = t.dist_or_dict & 0xFFFFu;
        const uint32_t tr = (t.dist_or_dict >> 24) & 0x7Fu;
        const uint32_t distance =
            max_distance + 1u + tr * (1u << meta.dict_size_bits[word_len]) + idx;
        vbr_oracle_command(insert, t.copy_len, int32_t(word_len) - int32_t(t.copy_len),
                           distance, max_distance, cache, meta.npostfix, meta.ndirect, &oc);
        flags = VBR_CE_F_DICT;
      } else {
        vbr_oracle_command(insert, t.copy_len, 0, t.dist_or_dict, max_distance, cache,
                           meta.npostfix, meta.ndirect, &oc);
      }
    }
    r.cmd = oc.cmd_prefix | flags | (oc.has_dist ? VBR_CE_F_HAS_DIST : 0u);
    r.ins_extra = oc.ins_extra;
    r.copy_extra = oc.copy_extra;
    r.nbits = oc.ins_nbits | (oc.copy_nbits << 8);
    if (oc.has_dist) {
      r.dist_sym = oc.dist_sym;
      r.dist_extra = oc.dist_extra;
      r.nbits |= oc.dist_nbits << 16;
    }
  }
}

bool decode_check(const std::vector<BrotliToken>& tokens, const PrefixCodeLUT& lut,
                  const CmdEncMeta& meta, const std::vector<CmdEncResult>& enc,
                  const CmdEncState& state, std::string& err) {
  const size_t n = tokens.size();
  if (enc.size() != n) {
    err = "result count mismatch";
    return false;
  }
  // libbrotli decoder ring: dist_rb[(idx - 1 - m) & 3] = m-th most recent distance.
  int32_t rb[4];
  uint32_t idx = 0;
  for (uint32_t m = 0; m < 4; ++m) rb[(idx - 1u - m) & 3u] = int32_t(meta.ring_init[m]);
  const uint32_t max_back = (1u << meta.lgwin) - 16u;
  const uint32_t np = meta.npostfix, nd = meta.ndirect;
  const uint32_t alphabet = 16u + nd + (48u << np);
  uint64_t pos = n ? tokens[0].out_offset : 0u;  // decoder output position
  uint64_t pending = 0;                         // literals the next command must insert
  uint32_t ncmd = 0;
  bool done = false;  // insert-only command seen: meta-block ended

  for (size_t i = 0; i < n; ++i) {
    const BrotliToken& t = tokens[i];
    const CmdEncResult& r = enc[i];
    auto fail = [&](const std::string& what) {
      err = what + " at token " + std::to_string(i);
      return false;
    };
    if (r.cmd & VBR_CE_F_ERROR) return fail("unexpected error result");
    const bool is_dict = is_dict_tok(t);
    const bool lit_only = !is_dict && t.copy_len == 0u;
    if (t.out_offset != pos + pending) return fail("token out_offset inconsistent");
    pending += t.lit_len;
    if (r.cmd & VBR_CE_F_SKIP) {
      if (!lit_only) return fail("non-literal token skipped");
      if (i + 1 == n && pending != 0u) return fail("trailing literals dropped");
      if (r.cmd != VBR_CE_F_SKIP || r.ins_extra || r.copy_extra || r.nbits || r.dist_sym ||
          r.dist_extra) {
        return fail("SKIP result with payload");
      }
      continue;
    }
    if (done) return fail("command after the final insert-only command");
    ++ncmd;
    const uint32_t sym = r.cmd & VBR_CE_CMD_MASK;
    if (sym >= VBR_NUM_COMMAND_SYMBOLS) return fail("command symbol out of range");
    const CmdLutEntry& e = lut.cmd[sym];
    const uint32_t ins_nbits = r.nbits & 0xFFu, copy_nbits = (r.nbits >> 8) & 0xFFu;
    const uint32_t dist_nbits = (r.nbits >> 16) & 0xFFu;
    if (ins_nbits != e.insert_extra || copy_nbits != e.copy_extra) {
      return fail("extra bit counts differ from the command table");
    }
    if (uint64_t(r.ins_extra) >> ins_nbits || uint64_t(r.copy_extra) >> copy_nbits) {
      return fail("extra value does not fit its bit count");
    }
    const uint32_t insert_len = e.insert_off + r.ins_extra;
    const uint32_t copy_len = e.copy_off + r.copy_extra;
    if (insert_len != pending) return fail("insert length mismatch");
    pos += pending;
    pending = 0;

    if (r.cmd & VBR_CE_F_INSERT_ONLY) {
      // Decoder: the meta-block ends after the literals; no copy, no distance is read.
      if (!lit_only || i + 1 != n) return fail("insert-only command not at the end");
      if (e.dist_code != 0xFFu || (r.cmd & VBR_CE_F_HAS_DIST) || dist_nbits) {
        return fail("insert-only command with distance");
      }
      if (copy_len != 4u) return fail("insert-only copy length code != 4 (libbrotli)");
      done = true;
      continue;
    }
    if (lit_only) return fail("literal-only token emitted as a copy command");

    // ---- distance (libbrotli decoder ProcessCommandsInternal / ReadDistance) ----------
    int64_t distance;
    uint32_t distance_context = 0;
    const bool has_dist = (r.cmd & VBR_CE_F_HAS_DIST) != 0u;
    if (e.dist_code == 0x00u) {  // implicit: last distance, ring-neutral
      if (has_dist || sym >= 128u) return fail("implicit command carries a distance");
      distance_context = 1;
      --idx;
      distance = rb[idx & 3u];
    } else {
      if (!has_dist) return fail("explicit command without distance");
      const uint32_t ds = r.dist_sym;
      if (ds >= alphabet) return fail("distance symbol beyond the alphabet");
      if (ds < 16u) {
        if (dist_nbits || r.dist_extra) return fail("short code with extra bits");
        if (ds <= 3u) {
          distance_context = 1u >> ds;
          distance = rb[(idx + 3u - ds) & 3u];
          idx -= distance_context;
        } else {
          const uint32_t base = ds < 10u ? ds - 4u : ds - 10u;
          const uint32_t index_delta = ds < 10u ? 3u : 2u;
          const int32_t delta = int32_t((0x605142u >> (4u * base)) & 0xFu) - 3;
          distance = int64_t(rb[(idx + index_delta) & 3u]) + delta;
          if (distance <= 0) return fail("short code resolves to distance <= 0");
        }
      } else if (ds < 16u + nd) {
        if (dist_nbits || r.dist_extra) return fail("direct code with extra bits");
        distance = ds - 15u;
      } else {
        // RFC 7932 §4 formula.
        const uint32_t c = ds - nd - 16u;
        const uint32_t ndistbits = 1u + (c >> (np + 1u));
        const uint32_t hcode = c >> np;
        const uint32_t lcode = c & ((1u << np) - 1u);
        const uint64_t offset = ((2u + (hcode & 1u)) << ndistbits) - 4u;
        if (dist_nbits != ndistbits) return fail("distance nbits differ from the RFC");
        if (uint64_t(r.dist_extra) >> ndistbits) return fail("distance extra too wide");
        distance = int64_t(((offset + r.dist_extra) << np) + lcode + nd + 1u);
      }
    }
    const uint64_t max_distance = std::min<uint64_t>(pos, max_back);
    if (uint64_t(distance) > max_distance) {
      // Static dictionary reference (RFC 7932 §8).
      if (!is_dict) return fail("backward copy decodes as a dictionary reference");
      if (!(r.cmd & VBR_CE_F_DICT)) return fail("DICT flag missing");
      const uint32_t word_len = (t.dist_or_dict >> 16) & 0xFFu;
      if (copy_len != word_len) return fail("dictionary copy length != word length");
      if (copy_len < 4u || copy_len > 24u) return fail("dictionary length out of range");
      const uint32_t shift = meta.dict_size_bits[copy_len];
      const uint64_t address = uint64_t(distance) - max_distance - 1u;
      const uint64_t word_idx = address & ((1u << shift) - 1u);
      const uint64_t transform = address >> shift;
      if (transform >= VBR_NUM_TRANSFORMS) return fail("transform index out of range");
      if (transform != ((t.dist_or_dict >> 24) & 0x7Fu) ||
          word_idx != (t.dist_or_dict & 0xFFFFu)) {
        return fail("dictionary word identity mismatch");
      }
      idx += distance_context;  // "compensate double distance-ring-buffer roll"
    } else {
      if (is_dict) return fail("dictionary reference decodes as a backward copy");
      if (r.cmd & VBR_CE_F_DICT) return fail("spurious DICT flag");
      if (distance != int64_t(t.dist_or_dict)) return fail("distance mismatch");
      if (copy_len != t.copy_len) return fail("copy length mismatch");
      rb[idx & 3u] = int32_t(distance);
      ++idx;
    }
    pos += t.copy_len;  // dictionary refs: the transformed length
  }
  if (pending != 0u) {
    err = "literals left over at the end";
    return false;
  }
  if (ncmd != state.num_commands) {
    err = "num_commands mismatch";
    return false;
  }
  for (uint32_t m = 0; m < 4; ++m) {
    if (uint32_t(rb[(idx - 1u - m) & 3u]) != state.ring_out[m]) {
      err = "final ring mismatch";
      return false;
    }
  }
  return true;
}

bool check_length_tables(const PrefixCodeLUT& lut, std::string& err) {
  auto in_code = [](uint32_t len, uint32_t base, uint32_t extra) {
    return len >= base && uint64_t(len) < uint64_t(base) + (1ull << extra);
  };
  for (uint32_t len = 0; len <= VBR_CE_MAX_INSERT; ++len) {
    const uint32_t c = vbr_ce_insert_code(len);
    if (c >= 24u || !in_code(len, lut.insert_len_base[c], lut.insert_len_extra[c])) {
      err = "insert code wrong for length " + std::to_string(len);
      return false;
    }
  }
  const uint32_t max_copy = 2118u + (1u << 24) - 1u;
  for (uint32_t len = 2; len <= max_copy; ++len) {
    const uint32_t c = vbr_ce_copy_code(len);
    if (c >= 24u || !in_code(len, lut.copy_len_base[c], lut.copy_len_extra[c])) {
      err = "copy code wrong for length " + std::to_string(len);
      return false;
    }
  }
  std::vector<int> hits(VBR_NUM_COMMAND_SYMBOLS, 0);
  for (uint32_t ic = 0; ic < 24u; ++ic) {
    for (uint32_t jc = 0; jc < 24u; ++jc) {
      for (int ul = 0; ul < 2; ++ul) {
        const uint32_t sym = vbr_ce_combine(ic, jc, ul != 0);
        const bool implicit = ul && ic < 8u && jc < 16u;
        if (sym >= VBR_NUM_COMMAND_SYMBOLS || (sym < 128u) != implicit) {
          err = "command symbol range wrong";
          return false;
        }
        const CmdLutEntry& e = lut.cmd[sym];
        if (e.insert_off != lut.insert_len_base[ic] ||
            e.insert_extra != lut.insert_len_extra[ic] ||
            e.copy_off != lut.copy_len_base[jc] || e.copy_extra != lut.copy_len_extra[jc] ||
            e.dist_code != (implicit ? 0x00u : 0xFFu)) {
          err = "command symbol " + std::to_string(sym) + " disagrees with kCmdLut";
          return false;
        }
        if (ul == 0 || implicit) ++hits[sym];
      }
    }
  }
  for (uint32_t s = 0; s < VBR_NUM_COMMAND_SYMBOLS; ++s) {
    if (hits[s] != 1) {
      err = "command symbol " + std::to_string(s) + " not hit exactly once";
      return false;
    }
  }
  return true;
}

}  // namespace cmdenc
}  // namespace vbr
