// Shared declarations of the Milestone 5 compressor kernels (m5_*.comp); ABI and entry layout
// in src/common/vbr_m5_abi.h. The includer declares `#version 460` first and its own
// local_size layout.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_scalar_block_layout : require

#include "vbr_cmdenc_abi.h"
#include "vbr_entropy_abi.h"
#include "vbr_treeser_abi.h"
#include "vbr_m5_abi.h"

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer M5BufsRef {
  M5Bufs v;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer M5DescRef {
  M5Desc d;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer M5AInfoRef {
  M5AInfo v;
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer M5Tok {
  uvec4 t[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer M5Res {
  CmdEncResult r[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer M5Meta {
  CmdEncMeta m[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer M5U32 {
  uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) buffer M5U64 {
  uint64_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 2) buffer M5U16 {
  uint16_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 1) buffer M5U8 {
  uint8_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer M5Entries {
  BitpackEntry e[];
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer M5HRes {
  HuffmanResult r[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer M5HJobs {
  HuffmanJob j[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer M5TsJobs {
  TreeSerJob j[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer M5Q9Counts {
  uvec4 v[];  // x num_tokens, y num_literals, z num_copies, w walk_nodes
};

layout(push_constant, scalar) uniform M5PushBlock {
  M5Push pc;
};

#define BUFS (M5BufsRef(pc.bufs).v)

// Commands of block pc.b (CmdEncState::num_commands, uint32 5 of the 32-byte state).
uint m5_num_cmds() { return M5U32(BUFS.states).v[pc.b * 8u + 5u]; }

// Device-independent cost estimates (m5_dparam / m5_achoose). Exact integer arithmetic only: a
// float log2 differs in the last bits between drivers (llvmpipe vs ACO), which flipped near-tie
// NPOSTFIX / NDIRECT choices and made the output device dependent.
// log2(x) in 32.32 fixed point (x >= 1), fractional bits by repeated squaring of the Q31
// mantissa (truncating); monotone in x.
uint64_t m5_log2_q32(uint x) {
  const int e = findMSB(x);
  uint64_t y = uint64_t(x) << uint(31 - e);  // [2^31, 2^32)
  uint64_t r = uint64_t(e) << 32u;
  for (int b = 31; b >= 0; --b) {
    y = (y * y) >> 31u;  // y < 2^32: no overflow
    if (y >= (uint64_t(1) << 32u)) {
      y >>= 1u;
      r |= uint64_t(1) << uint(b);
    }
  }
  return r;
}
// c * log2(c) in 32.32 fixed point; c <= 2^24 (meta-block symbols) keeps it below 2^61.
uint64_t m5_clogc_q32(uint c) { return c <= 1u ? uint64_t(0) : uint64_t(c) * m5_log2_q32(c); }
float m5_q32_to_float(uint64_t v) { return float(v >> 16u) * (1.0 / 65536.0); }

// Bounds-checked stores (robustness against inconsistent inputs: never write past the arrays).
void m5_put(M5Entries e, uint n, uint at, BitpackEntry v) {
  if (at < n) e.e[at] = v;
}
void m5_count(M5U32 cnt, uint at) {
  if (at < VBR_M5_MAX_SYMS) atomicAdd(cnt.v[at], 1u);
}

// RFC 7932 §5: insert / copy code of a command symbol (cells of 64 symbols).
uint m5_insert_code(uint sym) {
  const uint cell = sym >> 6u;
  const uint off = (cell == 4u || cell == 5u || cell == 8u) ? 8u
                 : ((cell == 7u || cell == 9u || cell == 10u) ? 16u : 0u);
  return off + ((sym >> 3u) & 7u);
}
uint m5_copy_code(uint sym) {
  const uint cell = sym >> 6u;
  const uint off = (cell == 1u || cell == 3u || cell == 5u || cell == 9u) ? 8u
                 : ((cell == 6u || cell == 8u || cell == 10u) ? 16u : 0u);
  return off + (sym & 7u);
}

// Number of i in [1, n) with a[i] <= key (a[0] == 0 <= key, a increasing): the index of the
// block containing symbol `key`.
uint m5_block_of(M5U32 area, uint base, uint n, uint key) {
  uint lo = 0u, hi = n;  // a[lo] <= key, answer in [lo, hi)
  while (hi - lo > 1u) {
    const uint mid = (lo + hi) >> 1u;
    if (area.v[base + mid] <= key) lo = mid; else hi = mid;
  }
  return lo;
}

// RFC 7932 §7.1 literal context id of mode m for (p1, p2).
uint m5_lit_ctx(M5U8 lut, uint m, uint p1, uint p2) {
  return uint(lut.v[m * 512u + p1]) | uint(lut.v[m * 512u + 256u + p2]);
}

// libbrotli NextBlockTypeCode for block i of a category (types[]; block 0 has no code).
uint m5_type_code(M5U32 area, uint types, uint i) {
  const uint t = area.v[types + i];
  const uint last = area.v[types + i - 1u];
  const uint second = i >= 2u ? area.v[types + i - 2u] : 1u;
  return t == last + 1u ? 1u : (t == second ? 0u : t + 2u);
}

// libbrotli BlockLengthPrefixCode: largest code with offset <= len.
uint m5_len_code(M5U32 tab, uint len) {
  uint code = len >= 177u ? (len >= 753u ? 20u : 14u) : (len >= 41u ? 7u : 0u);
  while (code < 25u && len >= tab.v[code + 1u]) ++code;
  return code;
}

// VarLenUint8 (RFC 7932 §9.2 NBLTYPES / NTREES): n in 0..255 as one entry.
BitpackEntry m5_varlen8(uint n) {
  if (n == 0u) return BitpackEntry(0u, 1u);
  const uint nb = uint(findMSB(n));
  return BitpackEntry(1u | (nb << 1u) | ((n - (1u << nb)) << 4u), 4u + nb);
}

// Intermediate distance code (libbrotli ComputeDistanceCode result) of a distance symbol +
// extra bits encoded with NPOSTFIX = NDIRECT = 0 (the command encoder's output).
uint m5_dist_code00(uint sym, uint extra) {
  if (sym < 16u) return sym;
  const uint hc = sym - 16u;
  const uint nbits = (hc >> 1u) + 1u;
  return ((2u + (hc & 1u)) << nbits) + extra + 12u;
}

// The 3 entries of the block switch to block i (>= 1) of category c at entry index at.
void m5_put_switch(M5Entries e, uint ne, M5Cat c, uint i, uint at, M5U32 area, M5U32 btab,
                   M5U16 codes, M5U8 depths) {
  const uint tc = m5_type_code(area, c.types, i);
  const uint len = area.v[c.lens + i];
  const uint lc = m5_len_code(btab, len);
  const uint ht = min(c.h_type + tc, VBR_M5_MAX_SYMS - 1u);
  const uint hl = min(c.h_len + lc, VBR_M5_MAX_SYMS - 1u);
  m5_put(e, ne, at, BitpackEntry(uint(codes.v[ht]), uint(depths.v[ht])));
  m5_put(e, ne, at + 1u, BitpackEntry(uint(codes.v[hl]), uint(depths.v[hl])));
  m5_put(e, ne, at + 2u, BitpackEntry(len - btab.v[lc], btab.v[26u + lc]));
}

// K(c) = H + 5c + 3 CSW(c) + 3 ds(c) of the entry layout (vbr_m5_abi.h); d = D(c).
uint m5_cmd_base(M5Desc dd, M5U32 area, uint c, uint d) {
  const uint csw = m5_block_of(area, dd.cat[1].starts, dd.cat[1].nblocks, c);
  const uint ds = d == 0u ? 0u : m5_block_of(area, dd.cat[2].starts, dd.cat[2].nblocks, d - 1u);
  return dd.hdr + 5u * c + 3u * csw + 3u * ds;
}
