// Helpers for the GPU match finder (match_keys.comp, match_find.comp; PLAN.md §5 stage 1).
//
// Input data contract: the data buffer address is 8-byte aligned and holds n bytes followed by
// at least 8 zero padding bytes. 64-bit words are read with aligned loads and funnel-shifted;
// words that are not entirely inside the n + 8 readable bytes are never loaded (read as 0).
// Bytes past n never influence a result: every match length is capped at n - i.
//
// The includer must enable GL_EXT_buffer_reference and GL_EXT_shader_explicit_arithmetic_types.
#ifndef VBR_MATCH_UTIL_GLSL
#define VBR_MATCH_UTIL_GLSL

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer VbrMatchU64 {
  uint64_t v[];
};

layout(buffer_reference, std430, buffer_reference_align = 4) buffer VbrMatchU32 {
  uint v[];
};

layout(buffer_reference, std430, buffer_reference_align = 8) buffer VbrMatchExt {
  uvec2 v[];  // match_find_gather.comp: bytes i+4 .. i+11 of every sorted entry
};

layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer VbrMatchCand {
  uvec2 v[];  // MatchCandidate { length_and_flags, distance_or_word }
};

layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer VbrMatchCand4 {
  uvec4 v[];  // two consecutive MatchCandidates (16-byte aligned pairs)
};

// Number of 64-bit words fully inside the n + 8 readable bytes: q readable iff 8q + 8 <= n + 8.
uint vbr_match_nwords(uint n) { return (n >> 3) + 1u; }

uint64_t vbr_match_ld64(VbrMatchU64 d, uint q, uint nq) {
  return q < nq ? d.v[q] : uint64_t(0);
}

// Index of the least significant set bit of a nonzero 64-bit value.
uint vbr_match_ffs64(uint64_t x) {
  const uvec2 p = unpackUint2x32(x);
  return p.x != 0u ? uint(findLSB(p.x)) : 32u + uint(findLSB(p.y));
}

// Funnel shift: the 8 bytes starting `sh` bits into the 128-bit little-endian pair (lo, hi).
uint64_t vbr_match_fs(uint64_t lo, uint64_t hi, uint sh) {
  return sh == 0u ? lo : ((lo >> sh) | (hi << (64u - sh)));
}

// Length of the common prefix of data[a..] and data[b..], capped at `cap` (64-bit XOR + findLSB).
// The first step compares 8 bytes, later steps 32 bytes (4 independent word pairs per iteration
// to hide load latency on long matches). Loop bounded by cap / 32 + 2 iterations.
uint vbr_match_len(VbrMatchU64 d, uint nq, uint a, uint b, uint cap) {
  uint qa = a >> 3u;
  uint qb = b >> 3u;
  const uint sa = (a & 7u) * 8u;
  const uint sb = (b & 7u) * 8u;
  uint64_t a0 = vbr_match_ld64(d, qa, nq);
  uint64_t b0 = vbr_match_ld64(d, qb, nq);
  uint64_t a1 = vbr_match_ld64(d, qa + 1u, nq);
  uint64_t b1 = vbr_match_ld64(d, qb + 1u, nq);
  uint64_t x = vbr_match_fs(a0, a1, sa) ^ vbr_match_fs(b0, b1, sb);
  if (x != uint64_t(0)) return min(vbr_match_ffs64(x) >> 3u, cap);
  uint len = 8u;
  ++qa;
  ++qb;
  a0 = a1;
  b0 = b1;
  while (len < cap) {
    const uint64_t a2 = vbr_match_ld64(d, qa + 1u, nq), b2 = vbr_match_ld64(d, qb + 1u, nq);
    const uint64_t a3 = vbr_match_ld64(d, qa + 2u, nq), b3 = vbr_match_ld64(d, qb + 2u, nq);
    const uint64_t a4 = vbr_match_ld64(d, qa + 3u, nq), b4 = vbr_match_ld64(d, qb + 3u, nq);
    const uint64_t a5 = vbr_match_ld64(d, qa + 4u, nq), b5 = vbr_match_ld64(d, qb + 4u, nq);
    const uint64_t x0 = vbr_match_fs(a0, a2, sa) ^ vbr_match_fs(b0, b2, sb);
    const uint64_t x1 = vbr_match_fs(a2, a3, sa) ^ vbr_match_fs(b2, b3, sb);
    const uint64_t x2 = vbr_match_fs(a3, a4, sa) ^ vbr_match_fs(b3, b4, sb);
    const uint64_t x3 = vbr_match_fs(a4, a5, sa) ^ vbr_match_fs(b4, b5, sb);
    if (x0 != uint64_t(0)) return min(len + (vbr_match_ffs64(x0) >> 3u), cap);
    if (x1 != uint64_t(0)) return min(len + 8u + (vbr_match_ffs64(x1) >> 3u), cap);
    if (x2 != uint64_t(0)) return min(len + 16u + (vbr_match_ffs64(x2) >> 3u), cap);
    if (x3 != uint64_t(0)) return min(len + 24u + (vbr_match_ffs64(x3) >> 3u), cap);
    len += 32u;
    qa += 4u;
    qb += 4u;
    a0 = a5;
    b0 = b5;
  }
  return min(len, cap);
}

// 8 bytes of data starting at byte offset `a` (unaligned, funnel-shifted aligned loads).
uint64_t vbr_match_ld64u(VbrMatchU64 d, uint nq, uint a) {
  const uint q = a >> 3u;
  const uint s = (a & 7u) * 8u;
  return vbr_match_fs(vbr_match_ld64(d, q, nq), vbr_match_ld64(d, q + 1u, nq), s);
}

// True iff data[a + k] == data[b + k] for every k in [max(best, 7) - 7, best]. If false, the common
// prefix of a and b is <= best. Requires best < n - a (only bytes below n are compared).
bool vbr_match_tail_equal(VbrMatchU64 d, uint nq, uint a, uint b, uint best) {
  const uint off = best >= 7u ? best - 7u : 0u;
  const uint nbytes = best - off + 1u;  // 1..8
  const uint64_t mask = nbytes >= 8u ? ~uint64_t(0) : ((uint64_t(1) << (8u * nbytes)) - 1u);
  return ((vbr_match_ld64u(d, nq, a + off) ^ vbr_match_ld64u(d, nq, b + off)) & mask) == 0u;
}

#endif  // VBR_MATCH_UTIL_GLSL
