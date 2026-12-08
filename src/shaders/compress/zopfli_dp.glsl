// q10/q11 optimal parse, tiled DP (design: src/common/vbr_zopfli_abi.h); included by
// zopfli_dp.comp (portable) and zopfli_dp_i64.comp (ZP_I64: 64-bit shared atomics). One
// ZP_WG = 512-thread workgroup per tile t in [tile_begin, tile_end): shortest path over the
// domain nodes 0..D (positions a_t .. b_t) in shared memory, forward in chunks of 4 nodes, LPN =
// 128 lanes per chunk node q (a node's lanes = 2 wave64 on RDNA; 4 LDS-limited workgroups per
// WGP = 8 waves per SIMD, twice the 256-thread occupancy):
//   phase X: every thread resolves the 4 nodes of chunk c (identical computation, so the
//            literal chain needs no barrier) incl. their distance-ring state (L, P), follows
//            its node's P chain for the 4-entry ring, the lanes of each node probe its 16
//            short-code distances in parallel (first mismatch by atomicMin); after the
//            barrier threads 0..3 store the chunk's final edge info | P and L (ck_set);
//   phase A: the node's lanes relax its copy edges (one edge_scan pass yields the edge count and
//            the lane's first NCACHE edges) with atomicMin on the target cost (ZP_I64: on
//            cost << 32 | key, which also settles phase B);
//   phase B: (portable only) the same edges, if they hit the minimum, atomicMin the key;
//   phase C: the edge that won stores its distance for the target (s_dist).
// Candidates of chunk c + 1 go to the other half of the double buffer (pf_store / pf_load) in
// phase X1 of chunk c, by node 2's threads (idle until X2), off the barrier-bound phase C.
// Every thread also keeps ins / L / P of the chunk nodes. Then thread 0 backtracks from D and
// all threads write the path. Diagnostics: -DVBR_ZP_PROF adds per-phase realtime clocks
// (per subgroup, summed over the tiles into push + prof, ZopfliParser::read_prof; needs the
// device's shaderDeviceClock: VBR_SHADER_CLOCK=1). Ablation
// variants (vbr::ZopfliVariant, tests/zopfli/CMakeLists.txt, built from both .comp files):
// -DVBR_ZP_TILE / _WARM / _DOMAIN geometry, -DNCACHE edges per lane, -DVBR_ZP_DBG edge counters
// (push + dbg), -DVBR_ZP_LITPOS per-position literal costs (push + litpos).
// Phase D Track 1 variants (vbr::ZopfliVariant::fast, bit-exact, a second main() below):
// -DVBR_ZP_NOSHORT (short_mask == 0 only: no short copies, phases X1 + X2 fused, no barrier 1),
// -DVBR_ZP_NODIST (no s_dist / phase C / barrier 4: the winning edge's distance is derived from
// its key = (src chunk, len, cand, sub) when the node is resolved and again in the backtrack),
// -DVBR_ZP_SGPROBE (ring probes + short copies of nodes 2, 3 per subgroup: no barrier 2; the
// resolved info of chunk c is stored one chunk later, chunk c - 1 is read from registers),
// -DVBR_ZP_UNI (wave-uniform reads via subgroupBroadcastFirst: phase X and the edge-segment scans
// on scalar registers; no barrier change).
// Frames: positions are frame positions [0, n) (candidates, dictionary candidates, output);
// input bytes are read at absolute position abs_base + p from pc.data (the whole input), so
// ring probes may reach back_base bytes before the frame (a meta-block parsed on its own with
// references into earlier blocks); dictionary distances use the absolute position.
// Push constants (96 bytes): vbr::ZopfliDpPush (variants VBR_ZP_DBG / VBR_ZP_LITPOS: 104).
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#ifdef ZP_I64
#extension GL_EXT_shader_atomic_int64 : require
#endif
#ifdef VBR_ZP_PROF
#extension GL_KHR_shader_subgroup_basic : require
#ifdef VBR_ZP_PROF_CYC
// subgroup-scope shader clock (cycles; cheap on RDNA) instead of the device realtime clock
#extension GL_ARB_shader_clock : require
#define ZP_CLOCK() clockARB()
#else
#extension GL_EXT_shader_realtime_clock : require
#define ZP_CLOCK() clockRealtimeEXT()
#endif
#define PROF_T(k) { const uint64_t now_ = ZP_CLOCK(); prof[k] += uint(now_ - prof_t); prof_t = now_; }
#else
#define PROF_T(k)
#endif
#if defined(VBR_ZP_NOSHORT) || defined(VBR_ZP_NODIST) || defined(VBR_ZP_SGPROBE) || defined(VBR_ZP_UNI)
#define ZP_FAST 1
#endif
#ifdef VBR_ZP_UNI
#extension GL_KHR_shader_subgroup_ballot : require
#endif
#ifdef VBR_ZP_NOSHORT
#define ZP_SHORT 0
#else
#define ZP_SHORT 1
#endif
#ifdef VBR_ZP_SGPROBE
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

#include "vbr_shared.h"
#include "vbr_zopfli_abi.h"

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ZpU32RO {
  uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer ZpU2RO {
  uvec2 v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer ZpU2WO {
  uvec2 v[];
};
#if defined(VBR_ZP_DBG) || defined(VBR_ZP_PROF)
layout(buffer_reference, std430, buffer_reference_align = 4) buffer ZpU32RW {
  uint v[];
};
#endif

layout(push_constant, std430) uniform Push {
  uint64_t data;
  uint64_t cands;
  uint64_t dcands;
  uint64_t costs;
  uint64_t main_out;
  uint64_t warm_out;
  uint n;
  uint K;
  uint cand_base;
  uint cand_end;
  uint tile_begin;
  uint tile_end;
  uint window;
  uint max_zopfli_len;
  uint region_tiles;
  uint abs_base;   // absolute input position of frame position 0 (data = whole input)
  uint back_base;  // references may reach this many bytes before the frame (<= abs_base)
  uint short_mask; // allowed short-copy candidates (bit idx)
#ifdef VBR_ZP_DBG
  uint64_t dbg;    // diagnostic variant only: uint32[2 * VBR_ZP_DBG_N] (lo, hi) edge counters
#endif
#ifdef VBR_ZP_LITPOS
  uint64_t litpos; // diagnostic variant only: uint32[n] literal cost per frame position
#endif
#ifdef VBR_ZP_PROF
  uint64_t prof;   // diagnostic variant only: uint32[2 + 2 * 16 * 64] clocks (see the end of main)
#endif
} pc;

// ZP_WG threads per workgroup (>= 256): LPN lanes per chunk node, PL lanes per ring probe.
#ifndef ZP_WG
#define ZP_WG 512u
#endif
#define LPN (ZP_WG / 4u)
#define PL (LPN / 16u)
layout(local_size_x = ZP_WG) in;

#define NODES (VBR_ZP_DOMAIN + 4u)
#define PF0 (2u * LPN)  // candidate prefetch threads PF0 .. PF0 + 35 (node 2's, idle during X1)
// Edges per lane cached in registers across phases A..C (a node's first LPN * NCACHE edges;
// further edges are recomputed by edge_at). Variants: -DNCACHE=... (vbr::ZopfliVariant::ncache).
#ifndef NCACHE
#define NCACHE 2u
#endif
#define SHORT_EDGE 30u  // edge_at candidate of a short copy (key / info: VBR_ZP_CAND_SHORT)
#ifdef ZP_I64
// (copy-in cost << 32 | key) per node, relaxed with one 64-bit atomicMin (= the lexicographic
// min of phases A + B); resolved nodes: L << 32 | final edge info + P; after the DP: path marks
shared uint64_t s_ck[NODES];
#else
shared uint s_cost[NODES];  // copy-in cost per node; resolved: L; after the DP: path info
shared uint s_key[NODES];   // copy-in key per node; resolved nodes: final edge info + P
#endif
#ifndef VBR_ZP_NODIST
shared uint s_dist[NODES];  // distance / dictionary token of the winning copy edge per node
#else
shared uint s_hist[256];    // static pass-1 costs: literal histogram of the window
#endif
shared uint s_data[VBR_ZP_DOMAIN / 4u + 1u];
shared uint s_tab[VBR_ZP_TAB_SIZE / 2u];  // cost table, 16 bits per entry (values <= 65535)
shared uint s_clen[2][4][9];   // candidate lengths (slot 8: dictionary out_len), 0 = none
shared uint s_cdist[2][4][9];  // backward distance / dictionary token
shared uint s_ccode[2][4][9];  // explicit distance code (vbr_zp_dist_code) of the candidate
#ifndef VBR_ZP_SGPROBE
shared uint s_plen[2][4][VBR_ZP_RING_PROBES];
shared uint s_hit[2][4];  // ring probes whose first word matched (bit r)
#endif
#if ZP_SHORT
shared uint s_sb[2][4][2];  // best short copy of chunk node q, length 2 + l: cost << 8 | cand
shared uvec4 s_rg[4];       // distance ring of chunk node q
#endif

#ifdef VBR_ZP_DBG
// Diagnostic counters (ZopfliParser variant "counters"; never in the production SPIR-V), see
// vbr::ZopfliDpCounter for the meaning of each index.
#define VBR_ZP_DBG_N 16u
shared uint s_dbg[VBR_ZP_DBG_N];
shared uint s_ec[4];
#endif

// (key, cost) of an unresolved node, (final edge info | P, L) of a resolved one.
uvec2 ck_get(uint i) {
#ifdef ZP_I64
  return unpack32(s_ck[i]);
#else
  return uvec2(s_key[i], s_cost[i]);
#endif
}
void ck_set(uint i, uint cost, uint key) {
#ifdef ZP_I64
  s_ck[i] = pack64(uvec2(key, cost));
#else
  s_cost[i] = cost;
  s_key[i] = key;
#endif
}

uint tabv(uint i) { return (s_tab[i >> 1u] >> (16u * (i & 1u))) & 0xFFFFu; }

uint dom_byte(uint j) { return (s_data[j >> 2u] >> (8u * (j & 3u))) & 0xFFu; }

// Cost of the literal edge into domain node j (frame domain start a).
#ifdef VBR_ZP_LITPOS
#define LIT_COST(a, j) ZpU32RO(pc.litpos).v[(a) + (j) - 1u]
#else
#define LIT_COST(a, j) tabv(VBR_ZP_TAB_LIT + dom_byte((j) - 1u))
#endif

// Candidate prefetch, software pipelined: threads PF0 + (0..35) (argument tid = thread - PF0)
// load (len, dist) of slot tid of chunk c into registers (pf_load) one chunk before storing them
// into shared buffer c & 1 (pf_store), so the global load latency is hidden behind a whole chunk.
uvec2 pf_load(uint c, uint a, uint D, uint tid) {
  if (tid >= 36u) return uvec2(0u);
  const uint q = tid / 9u;
  const uint k = tid - q * 9u;
  const uint j = 4u * c + q;
  uvec2 r = uvec2(0u);
  if (j < D) {
    const uint pos = a + j;
    if (k == 8u) {
      if (pc.dcands != 0ul) {
        const uvec2 mc = ZpU2RO(pc.dcands).v[pos];
        if ((mc.x & 0x10000u) != 0u) r = uvec2(mc.x & 0xFFFFu, vbr_zp_dict_token(mc.x, mc.y));
      }
    } else if (k < pc.K && pos >= pc.cand_base && pos < pc.cand_end) {
      const uvec2 mc = ZpU2RO(pc.cands).v[(pos - pc.cand_base) * pc.K + k];
      if ((mc.x & 0x10000u) == 0u) r = uvec2(mc.x & 0xFFFFu, mc.y);
    }
  }
  return r;
}
void pf_store(uint c, uint a, uint tid, uvec2 v) {
  if (tid >= 36u) return;
  const uint q = tid / 9u;
  const uint k = tid - q * 9u;
  const uint b = c & 1u;
  s_clen[b][q][k] = v.x;
  s_cdist[b][q][k] = v.y;
  uint code = 0u;
  if (v.x != 0u) {
    const uint d = (k == 8u) ? vbr_zp_dict_distance(v.y, a + 4u * c + q, pc.window) : v.y;
    code = vbr_zp_dist_code(d);
  }
  s_ccode[b][q][k] = code;
}

#ifndef ZP_FAST
// pf_store's a is the ABSOLUTE domain start (dictionary distances), pf_load's the frame one.
// Ring probe r's match length for chunk node q (buffer b): 0 unless probe r hit (bit r of
// hit), else the first mismatch capped at cap.
uint ring_len(uint b, uint q, uint hit, uint cap, uint r) {
  return ((hit >> r) & 1u) != 0u ? min(s_plen[b][q][r], cap) : 0u;
}

// Edge e of chunk node q: returns (len, cand); ring edges: cand = VBR_ZP_CAND_RING + probe r
// (the key / info use VBR_ZP_CAND_RING for all of them).
uvec2 edge_at(uint b, uint q, uint maxl, uint hit, uint cap, uint e) {
  uint prev = 3u, e0 = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const uint L = min(s_clen[b][q][k], maxl);
    if (L <= prev) continue;
    const bool longm = L > pc.max_zopfli_len;
    const uint cnt = longm ? 1u : (L - prev);
    if (e < e0 + cnt) return uvec2(longm ? L : prev + 1u + (e - e0), k);
    e0 += cnt;
    prev = L;
  }
  const uint dl = s_clen[b][q][8];
  if (dl >= VBR_ZP_MIN_LEN && dl <= maxl) {
    if (e == e0) return uvec2(dl, VBR_ZP_CAND_DICT);
    ++e0;
  }
  prev = 3u;
  for (uint r = 0u; r < VBR_ZP_RING_PROBES; ++r) {
    const uint L = ring_len(b, q, hit, cap, r);
    if (L <= prev) continue;
    if (e < e0 + L - prev) return uvec2(prev + 1u + (e - e0), VBR_ZP_CAND_RING + r);
    e0 += L - prev;
    prev = L;
  }
  for (uint l = 2u; l <= 3u; ++l) {
    if (q + l >= 4u && s_sb[b][q][l - 2u] != VBR_ZP_INF) {
      if (e == e0) return uvec2(l, SHORT_EDGE);
      ++e0;
    }
  }
  return uvec2(0u);  // unreachable for e < the edge count
}

// One pass over the edge segments of chunk node q (edge count and edge_at in one): returns
// the edge count; lc[k] = (len, cand) of edge want[k] when that edge exists (else unchanged).
uint edge_scan(uint b, uint q, uint maxl, uint hit, uint cap, uint want[NCACHE],
               inout uvec2 lc[NCACHE]) {
  uint prev = 3u, e0 = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const uint L = min(s_clen[b][q][k], maxl);
    if (L <= prev) continue;
    const bool longm = L > pc.max_zopfli_len;
    const uint cnt = longm ? 1u : (L - prev);
    const uint first = longm ? L : prev + 1u;
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      const uint i = want[kk] - e0;  // wraps for e < e0
      if (i < cnt) lc[kk] = uvec2(first + i, k);
    }
    e0 += cnt;
    prev = L;
  }
  const uint dl = s_clen[b][q][8];
  if (dl >= VBR_ZP_MIN_LEN && dl <= maxl) {
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      if (want[kk] == e0) lc[kk] = uvec2(dl, VBR_ZP_CAND_DICT);
    }
    ++e0;
  }
  prev = 3u;
  for (uint r = 0u; r < VBR_ZP_RING_PROBES; ++r) {
    const uint L = ring_len(b, q, hit, cap, r);
    if (L <= prev) continue;
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      const uint i = want[kk] - e0;
      if (i < L - prev) lc[kk] = uvec2(prev + 1u + i, VBR_ZP_CAND_RING + r);
    }
    e0 += L - prev;
    prev = L;
  }
  for (uint l = 2u; l <= 3u; ++l) {
    if (q + l >= 4u && s_sb[b][q][l - 2u] != VBR_ZP_INF) {
      for (uint kk = 0u; kk < NCACHE; ++kk) {
        if (want[kk] == e0) lc[kk] = uvec2(l, SHORT_EDGE);
      }
      ++e0;
    }
  }
  return e0;
}

#ifdef VBR_ZP_DBG
// Lane 0 of chunk node q: split of its ecount edges (candidates / ring / short), edges longer
// than VBR_ZP_MAXZ_Q10 that exist only because max_zopfli_len is larger, single long edges;
// "rounds" are LPN-edge rounds of the node's lanes (LPN = 128 at ZP_WG 512).
void dbg_node(uint b, uint q, uint maxl, uint hit, uint cap, uint ecount) {
  uint prev = 3u, ce = 0u, re = 0u, se = 0u, gt = 0u, lg = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const uint L = min(s_clen[b][q][k], maxl);
    if (L <= prev) continue;
    if (L > pc.max_zopfli_len) {
      ce += 1u;
      lg += 1u;
    } else {
      ce += L - prev;
      if (L > VBR_ZP_MAXZ_Q10) gt += L - max(prev, VBR_ZP_MAXZ_Q10);
    }
    prev = L;
  }
  const uint dl = s_clen[b][q][8];
  if (dl >= VBR_ZP_MIN_LEN && dl <= maxl) ce += 1u;
  prev = 3u;
  for (uint r = 0u; r < VBR_ZP_RING_PROBES; ++r) {
    const uint L = ring_len(b, q, hit, cap, r);
    if (L <= prev) continue;
    re += L - prev;
    if (L > VBR_ZP_MAXZ_Q10) gt += L - max(prev, VBR_ZP_MAXZ_Q10);
    prev = L;
  }
  se = ecount - ce - re;
  const uint rounds = (ecount + LPN - 1u) / LPN;
  atomicAdd(s_dbg[0], 1u);
  atomicAdd(s_dbg[1], ecount);
  if (ecount > LPN * NCACHE) {
    atomicAdd(s_dbg[2], 1u);
    atomicAdd(s_dbg[3], ecount - LPN * NCACHE);
  }
  atomicAdd(s_dbg[6], ce);
  atomicAdd(s_dbg[7], re);
  atomicAdd(s_dbg[8], se);
  atomicAdd(s_dbg[9], gt);
  atomicAdd(s_dbg[11], lg);
  atomicAdd(s_dbg[12u + min(rounds, 4u) - (rounds == 0u ? 0u : 1u)], rounds == 0u ? 0u : 1u);
}
#endif

#endif  // !ZP_FAST

// Key candidate field of an edge_at candidate.
uint key_cand(uint cand) {
  return cand == SHORT_EDGE ? VBR_ZP_CAND_SHORT : min(cand, VBR_ZP_CAND_RING);
}

// Distance of ring probe r from ring rg (0 = invalid).
uint ring_dist(uvec4 rg, uint r) {
  const uint base = rg[vbr_zp_ring_idx(r)];
  return base == 0u ? 0u : uint(int(base) + vbr_zp_ring_off(r));
}

#ifndef ZP_FAST
// Cost of edge lc from node q at absolute pos with state (ins, ring rg); dist = its distance
// (or dictionary token).
uint edge_cost(uint b, uint q, uvec2 lc, uint pos, uint ins, uvec4 rg, out uint dist) {
  if (lc.y == SHORT_EDGE) {
    const uint pk = s_sb[b][q][lc.x - 2u];
    dist = vbr_zp_short_cand_dist(pk & 0xFFu, rg.x, rg.y, rg.z, rg.w);
    return pk >> 8u;
  }
  uint d, lcode;
  const bool dict = lc.y == VBR_ZP_CAND_DICT;
  if (dict) {
    dist = s_cdist[b][q][8];
    d = vbr_zp_dict_distance(dist, pos, pc.window);
    lcode = (dist >> 16u) & 0x1Fu;
  } else {
    d = (lc.y >= VBR_ZP_CAND_RING) ? ring_dist(rg, lc.y - VBR_ZP_CAND_RING) : s_cdist[b][q][lc.y];
    dist = d;
    lcode = lc.x;
  }
  // ring edges always have a short code (their probe's at worst), so no explicit code needed
  const uint dcode = (lc.y < VBR_ZP_CAND_RING) ? s_ccode[b][q][lc.y] : 0u;
  const ZpCopySyms sy = vbr_zp_copy_syms_pre(ins, lcode, d, rg.x, rg.y, rg.z, rg.w, dict, dcode);
  uint c = tabv(VBR_ZP_TAB_CMD + sy.cmd) + vbr_zp_cmd_extra_cost(ins, lcode);
  if (sy.has_dist != 0u) c += tabv(VBR_ZP_TAB_DIST + sy.dsym) + VBR_ZP_ONE * sy.dnbits;
  return c;
}
#endif  // !ZP_FAST

// 4 input bytes at absolute offset o (little-endian): from the shared domain copy when inside
// it (a = absolute domain start, nw = staged words), else from global memory.
uint load4(uint o, uint a, uint nw) {
  if (o >= a && (o - a) + 8u <= 4u * nw) {
    const uint r = o - a;
    const uint w0 = s_data[r >> 2u];
    const uint sh = 8u * (r & 3u);
    if (sh == 0u) return w0;
    return (w0 >> sh) | (s_data[(r >> 2u) + 1u] << (32u - sh));
  }
  ZpU32RO d32 = ZpU32RO(pc.data);
  const uint w0 = d32.v[o >> 2u];
  const uint sh = 8u * (o & 3u);
  if (sh == 0u) return w0;
  return (w0 >> sh) | (d32.v[(o >> 2u) + 1u] << (32u - sh));
}

#ifdef VBR_ZP_PROF
// Diagnostics: per-phase clocks (realtime ticks) of this subgroup, summed over every tile into
// pc.prof: [0] = subgroup size, then per subgroup s, slot k: uint64 (lo, hi) at 2 + 32 s + 2 k.
// Slots: 0 setup, 1 X1, 2 barrier 1 wait, 3 X2 + ring, 4 ring probes, 5 short copies (nodes 2, 3),
// 6 barrier 2 wait, 7 store resolved + edge scan, 8 phase A, 9 barrier 3 wait, 10 phase B,
// 11 barrier B wait, 12 phase C, 13 barrier 4 wait, 14 backtrack + output, 15 chunks (count).
void prof_write(uint prof[16]) {
  if (subgroupElect()) {
    ZpU32RW g = ZpU32RW(pc.prof);
    const uint base = 2u + 32u * gl_SubgroupID;
    for (uint k = 0u; k < 16u; ++k) {
      const uint v = prof[k];
      const uint old = atomicAdd(g.v[base + 2u * k], v);
      if (old + v < old) atomicAdd(g.v[base + 2u * k + 1u], 1u);
    }
    if (gl_SubgroupID == 0u) g.v[0] = gl_SubgroupSize;
  }
}
#endif

#ifndef ZP_FAST
// Short copies of chunk node q (domain node j, frame position pos, absolute posA, path state
// ins / ring rg): lane l < 64 of the node evaluates length 2 + (l >> 5), candidate l & 31
// (vbr_zp_short_cand_dist) and keeps the cheapest per length in s_sb (cost << 8 | cand).
void short_eval(uint b, uint q, uint lane, uint j, uint D, uint pos, uint posA, uint aA, uint nw,
                uint ins, uvec4 rg) {
  if (lane >= 64u) return;
  const uint l = 2u + (lane >> 5u);
  const uint idx = lane & 31u;
  if (j + l > D || ((pc.short_mask >> idx) & 1u) == 0u) return;
  const uint d = vbr_zp_short_cand_dist(idx, rg.x, rg.y, rg.z, rg.w);
  if (d == 0u || d > pos + pc.back_base || d > pc.window) return;
  const uint mask = (l == 2u) ? 0xFFFFu : 0xFFFFFFu;
  if (((load4(posA, aA, nw) ^ load4(posA - d, aA, nw)) & mask) != 0u) return;
  const ZpCopySyms sy = vbr_zp_copy_syms(ins, l, d, rg.x, rg.y, rg.z, rg.w, false);
  uint ec = tabv(VBR_ZP_TAB_CMD + sy.cmd) + vbr_zp_cmd_extra_cost(ins, l);
  if (sy.has_dist != 0u) ec += tabv(VBR_ZP_TAB_DIST + sy.dsym) + VBR_ZP_ONE * sy.dnbits;
  atomicMin(s_sb[b][q][l - 2u], (ec << 8u) | idx);
}

void main() {
  const uint tid = gl_LocalInvocationID.x;
  const uint t = pc.tile_begin + gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
  if (t >= pc.tile_end) return;  // uniform per workgroup
  const uint T0 = t * VBR_ZP_TILE;
  if (T0 >= pc.n) return;
  const uint a = (T0 >= VBR_ZP_WARM) ? T0 - VBR_ZP_WARM : 0u;
  const uint b = min(pc.n, T0 + VBR_ZP_TILE);
  const uint D = b - a;  // 1 .. VBR_ZP_DOMAIN
  const uint A = pc.abs_base;  // frame -> absolute (multiple of 4)
  const uint aA = A + a;       // absolute domain start
  ZpU32RO data32 = ZpU32RO(pc.data);
#ifdef VBR_ZP_PROF
  uint prof[16];
  for (uint k = 0u; k < 16u; ++k) prof[k] = 0u;
  uint64_t prof_t = ZP_CLOCK();
#endif

  // ---- domain bytes + cost tables ------------------------------------------------------------
  const uint nw = (D + 3u) / 4u;  // staged domain words
  for (uint w = tid; w < nw; w += ZP_WG) s_data[w] = data32.v[(aA >> 2u) + w];
  if (pc.costs != 0ul) {
    const uint region = t / pc.region_tiles;
    ZpU32RO ct = ZpU32RO(pc.costs);
    for (uint i = tid; i < VBR_ZP_TAB_SIZE; i += ZP_WG) {
      s_dist[i] = ct.v[region * VBR_ZP_TAB_SIZE + i];
    }
  } else {
    for (uint i = tid; i < VBR_ZP_NUM_CMD; i += ZP_WG) {
      s_dist[VBR_ZP_TAB_CMD + i] = vbr_zp_static_cmd_cost(i);
    }
    if (tid < VBR_ZP_NUM_DIST) s_dist[VBR_ZP_TAB_DIST + tid] = vbr_zp_static_dist_cost(tid);
    if (tid < 256u) s_dist[VBR_ZP_TAB_LIT + tid] = 0u;  // literal window histogram (in place)
    barrier();
    const uint ws = (T0 >= VBR_ZP_LIT_MARGIN) ? T0 - VBR_ZP_LIT_MARGIN : 0u;
    const uint we = min(pc.n, T0 + VBR_ZP_TILE + VBR_ZP_LIT_MARGIN);
    for (uint w = (ws >> 2u) + tid; w < (we + 3u) >> 2u; w += ZP_WG) {
      const uint v = data32.v[(A >> 2u) + w];
      for (uint k = 0u; k < 4u; ++k) {
        if (4u * w + k < we) atomicAdd(s_dist[VBR_ZP_TAB_LIT + ((v >> (8u * k)) & 0xFFu)], 1u);
      }
    }
    barrier();
    if (tid < 256u) {
      s_dist[VBR_ZP_TAB_LIT + tid] = vbr_zp_static_lit_cost(we - ws, s_dist[VBR_ZP_TAB_LIT + tid]);
    }
  }
  barrier();
  // pack the table (staged in s_dist) to 16 bits per entry, clamped (as the CPU reference)
  for (uint w = tid; w < VBR_ZP_TAB_SIZE / 2u; w += ZP_WG) {
    s_tab[w] = min(s_dist[2u * w], 0xFFFFu) | (min(s_dist[2u * w + 1u], 0xFFFFu) << 16u);
  }
  barrier();
  for (uint i = tid; i <= D; i += ZP_WG) {
    ck_set(i, VBR_ZP_INF, VBR_ZP_INF);
    s_dist[i] = 0u;
  }
  pf_store(0u, aA, tid - PF0, pf_load(0u, a, D, tid - PF0));
  if (tid < 4u * VBR_ZP_RING_PROBES) s_plen[0][tid / VBR_ZP_RING_PROBES][tid % VBR_ZP_RING_PROBES] = VBR_ZP_INF;
  if (tid < 4u) s_hit[0][tid] = 0u;
  if (tid < 8u) s_sb[0][tid >> 1u][tid & 1u] = VBR_ZP_INF;
#ifdef VBR_ZP_DBG
  if (tid < VBR_ZP_DBG_N) s_dbg[tid] = 0u;
#endif
  uvec2 pf = pf_load(1u, a, D, tid - PF0);
  barrier();
  PROF_T(0)

  // ---- forward DP ----------------------------------------------------------------------------
  const uint nchunks = D / 4u + 1u;  // chunk c holds nodes 4c .. 4c + 3 (<= D)
  const uint q = tid / LPN;
  const uint lane = tid % LPN;
  uint pcost = 0u, pins = 0u, pL = 0u, pP = VBR_ZP_PNONE;  // node 4c - 1
  for (uint c = 0u; c < nchunks; ++c) {
    const uint buf = c & 1u;
    // phase X: resolve chunk c. Distance ring of a node = (L, L(P), L(P(P)), L(P(P(P)))) with
    // L = last distance and P = the node whose ring continues it (see vbr_zopfli_abi.h); L / P
    // of resolved nodes live in s_cost / the spare bits of s_key, those of chunk c in the
    // registers nL / nP. X1 resolves nodes 4c, 4c + 1 (all in-edges from earlier chunks), the
    // lanes of these two nodes evaluate their short copies, X2 resolves 4c + 2, 4c + 3 (whose
    // short in-edges from 4c / 4c + 1 come from s_sb).
    const uint c4 = 4u * c;
    uint nc[4], ni[4], nL[4], nP[4], nI[4];
    for (uint r = 0u; r < 4u; ++r) {
      nc[r] = VBR_ZP_INF;
      ni[r] = 0u;
      nL[r] = 0u;
      nP[r] = VBR_ZP_PNONE;
      nI[r] = 0u;
    }
    for (uint r = 0u; r < 2u; ++r) {
      const uint j = c4 + r;
      if (j > D) break;
      if (j == 0u) {
        nc[r] = 0u;
      } else {
        const uint lit = pcost + LIT_COST(a, j);
        const uvec2 kc = ck_get(j);
        const uint ci = kc.y;
        if (ci <= lit) {
          const uint key = kc.x;
          const uint dj = s_dist[j];
          const uint len = (key >> 4u) & 0x1FFFu;
          const uint src = j - len;  // < 4c
          const uvec2 vs = ck_get(src);
          const uint Ls = vs.y;
          nc[r] = ci;
          if ((dj & 0x80000000u) != 0u || dj == Ls) {  // dictionary word / short code 0
            nL[r] = Ls;
            nP[r] = vbr_zp_unpack_p(vs.x);
          } else {
            nL[r] = dj;
            nP[r] = src;
          }
          nI[r] = VBR_ZP_NODE | ((key & 0xFu) << 16u) | len;
        } else {
          nc[r] = lit;
          ni[r] = min(pins + 1u, VBR_ZP_MAX_INS);
          nL[r] = pL;
          nP[r] = pP;
          nI[r] = VBR_ZP_LIT_INFO;
        }
      }
      pcost = nc[r];
      pins = ni[r];
      pL = nL[r];
      pP = nP[r];
    }
    // ring of node q (q < 2 now, q >= 2 after X2): chain through s_cost / s_key, or the
    // registers for nodes of this chunk
    uvec4 rg = uvec4(0u);
    if (q < 2u) {
      rg.x = nL[q];
      uint pp = nP[q];
      for (uint k = 1u; k < 4u && pp != VBR_ZP_PNONE; ++k) {
        const uvec2 v = ck_get(pp);  // pp < 4c
        rg[k] = v.y;
        pp = vbr_zp_unpack_p(v.x);
      }
      if (lane == 0u) s_rg[q] = rg;
      const uint jq = c4 + q;
      if (jq < D) short_eval(buf, q, lane, jq, D, a + jq, A + a + jq, aA, nw, ni[q], rg);
    }
    else {
      // nodes 2, 3 are idle until X2, and chunk c - 1's buffer half (buf ^ 1) is no longer read:
      // store chunk c + 1's candidates there and reset its probe / short-copy state
      pf_store(c + 1u, aA, tid - PF0, pf);
      pf = pf_load(c + 2u, a, D, tid - PF0);
      const uint t3 = tid - 3u * LPN;  // node 3's lanes
      if (t3 < 4u * VBR_ZP_RING_PROBES) s_plen[buf ^ 1u][t3 / VBR_ZP_RING_PROBES][t3 % VBR_ZP_RING_PROBES] = VBR_ZP_INF;
      if (t3 < 4u) s_hit[buf ^ 1u][t3] = 0u;
      if (t3 < 8u) s_sb[buf ^ 1u][t3 >> 1u][t3 & 1u] = VBR_ZP_INF;
    }
    PROF_T(1)
    barrier();
    PROF_T(2)
    // X2
    for (uint r = 2u; r < 4u; ++r) {
      const uint j = c4 + r;
      if (j > D) break;
      const uint lit = pcost + LIT_COST(a, j);
      const uvec2 kc = ck_get(j);
      uint ci = kc.y;
      uint key = kc.x;
      uint sq = 4u, sl = 0u;  // winning intra-chunk short copy: source node 4c + sq, length sl
      for (uint l = 2u; l <= 3u; ++l) {
        if (r < l) continue;
        const uint qs = r - l;
        const uint pk = s_sb[buf][qs][l - 2u];
        if (pk == VBR_ZP_INF) continue;
        const uint sc = nc[qs] + (pk >> 8u);
        const uint sk = vbr_zp_key(c4 + qs, l, VBR_ZP_CAND_SHORT);
        if (sc < ci || (sc == ci && sk < key)) {
          ci = sc;
          key = sk;
          sq = qs;
          sl = l;
        }
      }
      if (ci <= lit) {
        uint src, dj, Ls, Ps;
        if (sq < 4u) {
          src = c4 + sq;
          dj = vbr_zp_short_cand_dist(s_sb[buf][sq][sl - 2u] & 0xFFu, s_rg[sq].x, s_rg[sq].y,
                                      s_rg[sq].z, s_rg[sq].w);
          Ls = nL[sq];
          Ps = nP[sq];
          if (tid == r) s_dist[j] = dj;  // the copy-in distance is not used by anyone
        } else {
          dj = s_dist[j];
          src = j - ((key >> 4u) & 0x1FFFu);  // < 4c
          const uvec2 vs = ck_get(src);
          Ls = vs.y;
          Ps = vbr_zp_unpack_p(vs.x);
        }
        nc[r] = ci;
        if ((dj & 0x80000000u) != 0u || dj == Ls) {
          nL[r] = Ls;
          nP[r] = Ps;
        } else {
          nL[r] = dj;
          nP[r] = src;
        }
        nI[r] = VBR_ZP_NODE | ((key & 0xFu) << 16u) | ((key >> 4u) & 0x1FFFu);
      } else {
        nc[r] = lit;
        ni[r] = min(pins + 1u, VBR_ZP_MAX_INS);
        nL[r] = pL;
        nP[r] = pP;
        nI[r] = VBR_ZP_LIT_INFO;
      }
      pcost = nc[r];
      pins = ni[r];
      pL = nL[r];
      pP = nP[r];
    }
    const uint my_cost = nc[q], my_ins = ni[q], my_L = nL[q];
    if (q >= 2u) {
      rg.x = my_L;
      uint pp = nP[q];
      for (uint k = 1u; k < 4u && pp != VBR_ZP_PNONE; ++k) {
        if (pp >= c4) {
          rg[k] = nL[pp - c4];
          pp = nP[pp - c4];
        } else {
          const uvec2 v = ck_get(pp);
          rg[k] = v.y;
          pp = vbr_zp_unpack_p(v.x);
        }
      }
    }
    PROF_T(3)

    const uint j = 4u * c + q;
    const uint maxl = (j < D) ? D - j : 0u;
    uint ecount = 0u;
    // ring probes (short codes 0..15): PL lanes per probe r = lane / PL check its first word, a
    // hit sets bit r of s_hit; the lanes then compare words 4 + 4w, w = lane % PL + PL * i, up
    // to their first mismatch (the probe's first mismatch = atomicMin over the PL lanes).
    const uint cap = min(maxl, pc.max_zopfli_len);
    if (cap >= VBR_ZP_MIN_LEN && my_L != 0u) {
      const uint pos = a + j;   // frame
      const uint posA = A + pos;
      const uint r = lane / PL;
      const uint d = ring_dist(rg, r);
      if (d != 0u && d <= pos + pc.back_base && d <= pc.window &&
          load4(posA - d, aA, nw) == load4(posA, aA, nw)) {
        if ((lane % PL) == 0u) atomicOr(s_hit[buf][q], 1u << r);
        for (uint off = 4u + 4u * (lane % PL); off < cap; off += 4u * PL) {
          const uint z = load4(posA + off, aA, nw) ^ load4(posA - d + off, aA, nw);
          if (z != 0u) {
            atomicMin(s_plen[buf][q][r], off + (uint(findLSB(z)) >> 3u));
            break;
          }
        }
      }
    }
    PROF_T(4)
    if (q >= 2u) {
      if (lane == 0u) s_rg[q] = rg;
      if (j < D) short_eval(buf, q, lane, j, D, a + j, A + a + j, aA, nw, my_ins, rg);
    }
    PROF_T(5)
    barrier();
    PROF_T(6)
    const uint hit = s_hit[buf][q];
    // Chunk c's nodes are resolved: store their final info + P and their L (nobody reads their
    // s_key / s_cost as edge targets any more).
    if (tid < 4u && c4 + tid <= D) {
      ck_set(c4 + tid, nL[tid], nI[tid] | vbr_zp_pack_p(nP[tid]));
    }
    uvec2 lcs[NCACHE];
    uint want[NCACHE];
    for (uint k = 0u; k < NCACHE; ++k) {
      lcs[k] = uvec2(0u);
      want[k] = lane + LPN * k;
    }
    ecount = edge_scan(buf, q, maxl >= 2u ? maxl : 0u, hit, cap, want, lcs);
#ifdef VBR_ZP_DBG
    if (lane == 0u) {
      s_ec[q] = ecount;
      if (maxl >= 2u) dbg_node(buf, q, maxl, hit, cap, ecount);
    }
#endif
    PROF_T(7)
    // phase A (the lane's first NCACHE edges keep (target, cost, key, dist) in registers for
    // phase C (and B); further edges are recomputed). ZP_I64: one 64-bit atomicMin on
    // (cost << 32 | key) = the lexicographic min, so phase B is not needed.
    uint c_tgt[NCACHE], c_cost[NCACHE], c_key[NCACHE], c_dist[NCACHE];
    for (uint k = 0u; k < NCACHE; ++k) {
      const uint e = lane + LPN * k;
      c_tgt[k] = 0u;
      c_cost[k] = VBR_ZP_INF;
      c_key[k] = 0u;
      c_dist[k] = 0u;
      if (e < ecount) {
        const uvec2 lc = lcs[k];
        uint dist;
        const uint cost = my_cost + edge_cost(buf, q, lc, aA + j, my_ins, rg, dist);
        const uint key = vbr_zp_key(j, lc.x, key_cand(lc.y));
#ifdef ZP_I64
        atomicMin(s_ck[j + lc.x], pack64(uvec2(key, cost)));
#else
        atomicMin(s_cost[j + lc.x], cost);
#endif
        c_tgt[k] = j + lc.x;
        c_cost[k] = cost;
        c_key[k] = key;
        c_dist[k] = dist;
      }
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = edge_at(buf, q, maxl, hit, cap, e);
      uint dist;
      const uint cost = my_cost + edge_cost(buf, q, lc, aA + j, my_ins, rg, dist);
#ifdef ZP_I64
      atomicMin(s_ck[j + lc.x], pack64(uvec2(vbr_zp_key(j, lc.x, key_cand(lc.y)), cost)));
#else
      atomicMin(s_cost[j + lc.x], cost);
#endif
    }
    PROF_T(8)
    barrier();
    PROF_T(9)
#ifdef VBR_ZP_DBG
    if (tid == 0u) {
      const uint mx = max(max(s_ec[0], s_ec[1]), max(s_ec[2], s_ec[3]));
      const uint rounds = (mx + LPN - 1u) / LPN;
      s_dbg[4] += rounds;
      s_dbg[5] += rounds > NCACHE ? rounds - NCACHE : 0u;
      s_dbg[10] += 1u;
    }
#endif
#ifndef ZP_I64
    // phase B
    for (uint k = 0u; k < NCACHE; ++k) {
      if (c_cost[k] != VBR_ZP_INF && c_cost[k] == s_cost[c_tgt[k]]) atomicMin(s_key[c_tgt[k]], c_key[k]);
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = edge_at(buf, q, maxl, hit, cap, e);
      uint dist;
      const uint cost = my_cost + edge_cost(buf, q, lc, aA + j, my_ins, rg, dist);
      if (cost == s_cost[j + lc.x]) {
        atomicMin(s_key[j + lc.x], vbr_zp_key(j, lc.x, key_cand(lc.y)));
      }
    }
    PROF_T(10)
    barrier();
    PROF_T(11)
#endif
    // phase C
    for (uint k = 0u; k < NCACHE; ++k) {
      if (c_cost[k] != VBR_ZP_INF && ck_get(c_tgt[k]) == uvec2(c_key[k], c_cost[k])) {
        s_dist[c_tgt[k]] = c_dist[k];
      }
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = edge_at(buf, q, maxl, hit, cap, e);
      uint dist;
      const uint cost = my_cost + edge_cost(buf, q, lc, aA + j, my_ins, rg, dist);
      if (ck_get(j + lc.x) == uvec2(vbr_zp_key(j, lc.x, key_cand(lc.y)), cost)) {
        s_dist[j + lc.x] = dist;
      }
    }
    PROF_T(12)
    barrier();
    PROF_T(13)
  }

  // ---- backtrack: path node src gets (edge info, edge distance) of its out-edge --------------
#ifdef ZP_I64
  // marks: s_ck[src] = 0xFFFFFFFF << 32 | info (no resolved L is 0xFFFFFFFF), s_dist[src] = dist
  if (tid == 0u) {
    uint j = D;
    uint info = ck_get(j).x & VBR_ZP_INFO_MASK, dist = s_dist[j];
    for (uint guard = 0u; j > 0u && guard <= VBR_ZP_DOMAIN; ++guard) {
      const uint len = info & 0xFFFFu;
      if (len == 0u || len > j) break;  // cannot happen (every node is reachable)
      const uint src = j - len;
      const uint ninfo = ck_get(src).x & VBR_ZP_INFO_MASK, ndist = s_dist[src];
      ck_set(src, 0xFFFFFFFFu, info);
      s_dist[src] = vbr_zp_is_copy(info) ? dist : 0u;
      j = src;
      info = ninfo;
      dist = ndist;
    }
  }
  barrier();
#else
  // s_cost[src] = edge info, s_key[src] = edge distance
  for (uint i = tid; i <= D; i += ZP_WG) s_cost[i] = 0u;
  barrier();
  if (tid == 0u) {
    uint j = D;
    uint info = s_key[j] & VBR_ZP_INFO_MASK, dist = s_dist[j];
    for (uint guard = 0u; j > 0u && guard <= VBR_ZP_DOMAIN; ++guard) {
      const uint len = info & 0xFFFFu;
      if (len == 0u || len > j) break;  // cannot happen (every node is reachable)
      const uint src = j - len;
      const uint ninfo = s_key[src] & VBR_ZP_INFO_MASK, ndist = s_dist[src];
      s_cost[src] = info;
      s_key[src] = vbr_zp_is_copy(info) ? dist : 0u;
      j = src;
      info = ninfo;
      dist = ndist;
    }
  }
  barrier();
#endif

  // ---- output --------------------------------------------------------------------------------
  ZpU2WO mo = ZpU2WO(pc.main_out);
  ZpU2WO wo = ZpU2WO(pc.warm_out);
  for (uint i = tid; i < D; i += ZP_WG) {
#ifdef ZP_I64
    const uvec2 m = ck_get(i);
    const uint info = m.y == 0xFFFFFFFFu ? m.x : 0u;
    const uvec2 v = uvec2(info, info != 0u ? s_dist[i] : 0u);
#else
    const uint info = s_cost[i];
    const uvec2 v = uvec2(info, info != 0u ? s_key[i] : 0u);
#endif
    const uint pos = a + i;
    if (pos >= T0) {
      mo.v[pos] = v;
    } else {
      wo.v[t * VBR_ZP_WARM + (pos - (T0 - VBR_ZP_WARM))] = v;
    }
  }
#ifdef VBR_ZP_PROF
  barrier();
  PROF_T(14)
  prof[15] = nchunks;
  prof_write(prof);
#endif
#ifdef VBR_ZP_DBG
  if (tid < VBR_ZP_DBG_N && s_dbg[tid] != 0u) {  // 64-bit add as (lo, hi) with carry
    ZpU32RW g = ZpU32RW(pc.dbg);
    const uint v = s_dbg[tid];
    const uint old = atomicAdd(g.v[2u * tid], v);
    if (old + v < old) atomicAdd(g.v[2u * tid + 1u], 1u);
  }
#endif
}
#endif  // !ZP_FAST

#ifdef ZP_FAST
// ============================================================================================
// Phase D Track 1 variants (see the top): same DP, same output, fewer barriers per chunk.
// ============================================================================================
#ifdef VBR_ZP_UNI
// Wave-uniform values (phase X is identical in every thread; a subgroup lies inside one chunk
// node's lanes, so node-q data is uniform too): read once into scalar registers, so the serial
// chains and the segment scans run on the SALU instead of 64 identical VALU lanes.
#define ZU(x) subgroupBroadcastFirst(x)
#else
#define ZU(x) (x)
#endif
#ifdef VBR_ZP_NODIST
// Order-isomorphic key with room for the edge's sub index (ring probe r / short candidate idx):
// tag = chunk of src (10 bits; domains < 4096 nodes), len (12 bits), cand (4), sub (6). For a
// given target, (tag, len, cand) already identifies the edge, so the min is the same edge.
#define ZKEY(src, len, cand, sub) (((1023u - ((src) >> 2u)) << 22u) | ((len) << 10u) | ((cand) << 6u) | (sub))
#define ZKLEN(k) (((k) >> 10u) & 0xFFFu)
#define ZKCAND(k) (((k) >> 6u) & 0xFu)
#define ZKSUB(k) ((k) & 0x3Fu)
#define ZP_MARK 0x8000u  // path mark in a resolved node's info (bit 15 is never set there)
#else
#define ZKEY(src, len, cand, sub) vbr_zp_key(src, len, cand)
#define ZKLEN(k) (((k) >> 4u) & 0x1FFFu)
#define ZKCAND(k) ((k) & 0xFu)
#endif

// Ring probe lengths of the node (0 = no hit, else min(first mismatch, cap)): from the shared
// probe state, or (SGPROBE) from 16-bit packed registers of the subgroup.
#ifdef VBR_ZP_SGPROBE
#define FRL_DECL uint rlp[8]
#define FRLEN(r) ((rlp[(r) >> 1u] >> (16u * ((r) & 1u))) & 0xFFFFu)
#define FRL_ARG rlp
#else
#define FRL_DECL uint hit
#define FRLEN(r) ring_len(b, q, hit, cap, r)
#define FRL_ARG hit
uint ring_len(uint b, uint q, uint hit, uint cap, uint r) {
  return ((hit >> r) & 1u) != 0u ? min(ZU(s_plen[b][q][r]), cap) : 0u;
}
#endif
// best short copy of the node per length 2 / 3 (cost << 8 | cand, INF = none)
#if ZP_SHORT
#define FSB_DECL , uvec2 sb
#define FSB_ARG , sb
#else
#define FSB_DECL
#define FSB_ARG
#endif

uvec2 f_edge_at(uint b, uint q, uint maxl, FRL_DECL, uint cap FSB_DECL, uint e) {
  uint prev = 3u, e0 = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const uint L = min(ZU(s_clen[b][q][k]), maxl);
    if (L <= prev) continue;
    const bool longm = L > pc.max_zopfli_len;
    const uint cnt = longm ? 1u : (L - prev);
    if (e < e0 + cnt) return uvec2(longm ? L : prev + 1u + (e - e0), k);
    e0 += cnt;
    prev = L;
  }
  const uint dl = ZU(s_clen[b][q][8]);
  if (dl >= VBR_ZP_MIN_LEN && dl <= maxl) {
    if (e == e0) return uvec2(dl, VBR_ZP_CAND_DICT);
    ++e0;
  }
  prev = 3u;
  for (uint r = 0u; r < VBR_ZP_RING_PROBES; ++r) {
    const uint L = FRLEN(r);
    if (L <= prev) continue;
    if (e < e0 + L - prev) return uvec2(prev + 1u + (e - e0), VBR_ZP_CAND_RING + r);
    e0 += L - prev;
    prev = L;
  }
#if ZP_SHORT
  for (uint l = 2u; l <= 3u; ++l) {
    if (q + l >= 4u && sb[l - 2u] != VBR_ZP_INF) {
      if (e == e0) return uvec2(l, SHORT_EDGE);
      ++e0;
    }
  }
#endif
  return uvec2(0u);
}

uint f_edge_scan(uint b, uint q, uint maxl, FRL_DECL, uint cap FSB_DECL, uint want[NCACHE],
                 inout uvec2 lc[NCACHE]) {
  uint prev = 3u, e0 = 0u;
  for (uint k = 0u; k < 8u; ++k) {
    const uint L = min(ZU(s_clen[b][q][k]), maxl);
    if (L <= prev) continue;
    const bool longm = L > pc.max_zopfli_len;
    const uint cnt = longm ? 1u : (L - prev);
    const uint first = longm ? L : prev + 1u;
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      const uint i = want[kk] - e0;
      if (i < cnt) lc[kk] = uvec2(first + i, k);
    }
    e0 += cnt;
    prev = L;
  }
  const uint dl = ZU(s_clen[b][q][8]);
  if (dl >= VBR_ZP_MIN_LEN && dl <= maxl) {
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      if (want[kk] == e0) lc[kk] = uvec2(dl, VBR_ZP_CAND_DICT);
    }
    ++e0;
  }
  prev = 3u;
  for (uint r = 0u; r < VBR_ZP_RING_PROBES; ++r) {
    const uint L = FRLEN(r);
    if (L <= prev) continue;
    for (uint kk = 0u; kk < NCACHE; ++kk) {
      const uint i = want[kk] - e0;
      if (i < L - prev) lc[kk] = uvec2(prev + 1u + i, VBR_ZP_CAND_RING + r);
    }
    e0 += L - prev;
    prev = L;
  }
#if ZP_SHORT
  for (uint l = 2u; l <= 3u; ++l) {
    if (q + l >= 4u && sb[l - 2u] != VBR_ZP_INF) {
      for (uint kk = 0u; kk < NCACHE; ++kk) {
        if (want[kk] == e0) lc[kk] = uvec2(l, SHORT_EDGE);
      }
      ++e0;
    }
  }
#endif
  return e0;
}

// Cost of edge lc (see edge_cost); key = its relaxation key from node j.
uint f_edge_cost(uint b, uint q, uvec2 lc, uint pos, uint ins, uvec4 rg FSB_DECL, uint j,
                 out uint key, out uint dist) {
#if ZP_SHORT
  if (lc.y == SHORT_EDGE) {
    const uint pk = sb[lc.x - 2u];
    dist = vbr_zp_short_cand_dist(pk & 0xFFu, rg.x, rg.y, rg.z, rg.w);
    key = ZKEY(j, lc.x, VBR_ZP_CAND_SHORT, pk & 0xFFu);
    return pk >> 8u;
  }
#endif
  uint d, lcode;
  const bool dict = lc.y == VBR_ZP_CAND_DICT;
  if (dict) {
    dist = s_cdist[b][q][8];
    d = vbr_zp_dict_distance(dist, pos, pc.window);
    lcode = (dist >> 16u) & 0x1Fu;
  } else {
    d = (lc.y >= VBR_ZP_CAND_RING) ? ring_dist(rg, lc.y - VBR_ZP_CAND_RING) : s_cdist[b][q][lc.y];
    dist = d;
    lcode = lc.x;
  }
  key = ZKEY(j, lc.x, min(lc.y, VBR_ZP_CAND_RING),
             lc.y >= VBR_ZP_CAND_RING ? lc.y - VBR_ZP_CAND_RING : 0u);
  const uint dcode = (lc.y < VBR_ZP_CAND_RING) ? s_ccode[b][q][lc.y] : 0u;
  const ZpCopySyms sy = vbr_zp_copy_syms_pre(ins, lcode, d, rg.x, rg.y, rg.z, rg.w, dict, dcode);
  uint c = tabv(VBR_ZP_TAB_CMD + sy.cmd) + vbr_zp_cmd_extra_cost(ins, lcode);
  if (sy.has_dist != 0u) c += tabv(VBR_ZP_TAB_DIST + sy.dsym) + VBR_ZP_ONE * sy.dnbits;
  return c;
}

#if ZP_SHORT
// Cost << 8 | idx of short copy candidate t (length 2 + (t >> 5), idx t & 31) from domain node j
// (frame pos, absolute posA, path state ins / rg), INF if not allowed / no match.
uint short_val(uint t, uint j, uint D, uint pos, uint posA, uint aA, uint nw, uint ins, uvec4 rg) {
  const uint l = 2u + (t >> 5u);
  const uint idx = t & 31u;
  if (j + l > D || ((pc.short_mask >> idx) & 1u) == 0u) return VBR_ZP_INF;
  const uint d = vbr_zp_short_cand_dist(idx, rg.x, rg.y, rg.z, rg.w);
  if (d == 0u || d > pos + pc.back_base || d > pc.window) return VBR_ZP_INF;
  const uint mask = (l == 2u) ? 0xFFFFu : 0xFFFFFFu;
  if (((load4(posA, aA, nw) ^ load4(posA - d, aA, nw)) & mask) != 0u) return VBR_ZP_INF;
  const ZpCopySyms sy = vbr_zp_copy_syms(ins, l, d, rg.x, rg.y, rg.z, rg.w, false);
  uint ec = tabv(VBR_ZP_TAB_CMD + sy.cmd) + vbr_zp_cmd_extra_cost(ins, l);
  if (sy.has_dist != 0u) ec += tabv(VBR_ZP_TAB_DIST + sy.dsym) + VBR_ZP_ONE * sy.dnbits;
  return (ec << 8u) | idx;
}
#endif

// (info | P, L) of a resolved node i < 4c. SGPROBE: chunk c - 1 is stored one chunk late, so
// its nodes come from the registers prI / prP / prL.
#ifdef VBR_ZP_SGPROBE
#define RES_GET(i) (((i) + 4u >= c4) ? uvec2(prI[(i) + 4u - c4] | vbr_zp_pack_p(prP[(i) + 4u - c4]), prL[(i) + 4u - c4]) : ck_get(i))
#else
#define RES_GET(i) ck_get(i)
#endif
#ifdef VBR_ZP_NODIST
#define DJ(r, j) djv[r]
#else
#define DJ(r, j) s_dist[j]
#endif

void main() {
  const uint tid = gl_LocalInvocationID.x;
  const uint t = pc.tile_begin + gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
  if (t >= pc.tile_end) return;  // uniform per workgroup
  const uint T0 = t * VBR_ZP_TILE;
  if (T0 >= pc.n) return;
  const uint a = (T0 >= VBR_ZP_WARM) ? T0 - VBR_ZP_WARM : 0u;
  const uint b = min(pc.n, T0 + VBR_ZP_TILE);
  const uint D = b - a;
  const uint A = pc.abs_base;
  const uint aA = A + a;
  ZpU32RO data32 = ZpU32RO(pc.data);
#ifdef VBR_ZP_PROF
  uint prof[16];
  for (uint k = 0u; k < 16u; ++k) prof[k] = 0u;
  uint64_t prof_t = ZP_CLOCK();
#endif

  // ---- domain bytes + cost tables ------------------------------------------------------------
  const uint nw = (D + 3u) / 4u;
  for (uint w = tid; w < nw; w += ZP_WG) s_data[w] = data32.v[(aA >> 2u) + w];
#ifdef VBR_ZP_NODIST
  // no s_dist to stage the table in: pack it straight from the source
  if (pc.costs != 0ul) {
    const uint region = t / pc.region_tiles;
    ZpU32RO ct = ZpU32RO(pc.costs);
    const uint cb = region * VBR_ZP_TAB_SIZE;
    for (uint w = tid; w < VBR_ZP_TAB_SIZE / 2u; w += ZP_WG) {
      s_tab[w] = min(ct.v[cb + 2u * w], 0xFFFFu) | (min(ct.v[cb + 2u * w + 1u], 0xFFFFu) << 16u);
    }
  } else {
    if (tid < 256u) s_hist[tid] = 0u;
    barrier();
    const uint ws = (T0 >= VBR_ZP_LIT_MARGIN) ? T0 - VBR_ZP_LIT_MARGIN : 0u;
    const uint we = min(pc.n, T0 + VBR_ZP_TILE + VBR_ZP_LIT_MARGIN);
    for (uint w = (ws >> 2u) + tid; w < (we + 3u) >> 2u; w += ZP_WG) {
      const uint v = data32.v[(A >> 2u) + w];
      for (uint k = 0u; k < 4u; ++k) {
        if (4u * w + k < we) atomicAdd(s_hist[(v >> (8u * k)) & 0xFFu], 1u);
      }
    }
    barrier();
    for (uint w = tid; w < VBR_ZP_TAB_SIZE / 2u; w += ZP_WG) {
      uint v2[2];
      for (uint h = 0u; h < 2u; ++h) {
        const uint i = 2u * w + h;
        uint v;
        if (i < VBR_ZP_TAB_CMD) {
          v = vbr_zp_static_lit_cost(we - ws, s_hist[i - VBR_ZP_TAB_LIT]);
        } else if (i < VBR_ZP_TAB_DIST) {
          v = vbr_zp_static_cmd_cost(i - VBR_ZP_TAB_CMD);
        } else {
          v = (i - VBR_ZP_TAB_DIST < VBR_ZP_NUM_DIST) ? vbr_zp_static_dist_cost(i - VBR_ZP_TAB_DIST) : 0u;
        }
        v2[h] = min(v, 0xFFFFu);
      }
      s_tab[w] = v2[0] | (v2[1] << 16u);
    }
  }
  for (uint i = tid; i <= D; i += ZP_WG) ck_set(i, VBR_ZP_INF, VBR_ZP_INF);
#else
  if (pc.costs != 0ul) {
    const uint region = t / pc.region_tiles;
    ZpU32RO ct = ZpU32RO(pc.costs);
    for (uint i = tid; i < VBR_ZP_TAB_SIZE; i += ZP_WG) {
      s_dist[i] = ct.v[region * VBR_ZP_TAB_SIZE + i];
    }
  } else {
    for (uint i = tid; i < VBR_ZP_NUM_CMD; i += ZP_WG) {
      s_dist[VBR_ZP_TAB_CMD + i] = vbr_zp_static_cmd_cost(i);
    }
    if (tid < VBR_ZP_NUM_DIST) s_dist[VBR_ZP_TAB_DIST + tid] = vbr_zp_static_dist_cost(tid);
    if (tid < 256u) s_dist[VBR_ZP_TAB_LIT + tid] = 0u;
    barrier();
    const uint ws = (T0 >= VBR_ZP_LIT_MARGIN) ? T0 - VBR_ZP_LIT_MARGIN : 0u;
    const uint we = min(pc.n, T0 + VBR_ZP_TILE + VBR_ZP_LIT_MARGIN);
    for (uint w = (ws >> 2u) + tid; w < (we + 3u) >> 2u; w += ZP_WG) {
      const uint v = data32.v[(A >> 2u) + w];
      for (uint k = 0u; k < 4u; ++k) {
        if (4u * w + k < we) atomicAdd(s_dist[VBR_ZP_TAB_LIT + ((v >> (8u * k)) & 0xFFu)], 1u);
      }
    }
    barrier();
    if (tid < 256u) {
      s_dist[VBR_ZP_TAB_LIT + tid] = vbr_zp_static_lit_cost(we - ws, s_dist[VBR_ZP_TAB_LIT + tid]);
    }
  }
  barrier();
  for (uint w = tid; w < VBR_ZP_TAB_SIZE / 2u; w += ZP_WG) {
    s_tab[w] = min(s_dist[2u * w], 0xFFFFu) | (min(s_dist[2u * w + 1u], 0xFFFFu) << 16u);
  }
  barrier();
  for (uint i = tid; i <= D; i += ZP_WG) {
    ck_set(i, VBR_ZP_INF, VBR_ZP_INF);
    s_dist[i] = 0u;
  }
#endif
  pf_store(0u, aA, tid - PF0, pf_load(0u, a, D, tid - PF0));
#ifndef VBR_ZP_SGPROBE
  if (tid < 4u * VBR_ZP_RING_PROBES) s_plen[0][tid / VBR_ZP_RING_PROBES][tid % VBR_ZP_RING_PROBES] = VBR_ZP_INF;
  if (tid < 4u) s_hit[0][tid] = 0u;
#endif
#if ZP_SHORT
  if (tid < 8u) s_sb[0][tid >> 1u][tid & 1u] = VBR_ZP_INF;
#endif
  uvec2 pf = pf_load(1u, a, D, tid - PF0);
  barrier();
  PROF_T(0)

  // ---- forward DP ----------------------------------------------------------------------------
  const uint nchunks = D / 4u + 1u;
  const uint q = ZU(tid) / LPN;
  const uint lane = tid % LPN;
  uint pcost = 0u, pins = 0u, pL = 0u, pP = VBR_ZP_PNONE;  // node 4c - 1
#ifdef VBR_ZP_SGPROBE
  uint prL[4], prP[4], prI[4];  // resolved chunk c - 1 (stored into s_ck during chunk c)
  for (uint r = 0u; r < 4u; ++r) {
    prL[r] = 0u;
    prP[r] = VBR_ZP_PNONE;
    prI[r] = 0u;
  }
  const uint S = gl_SubgroupSize;
  const uint ls = gl_SubgroupInvocationID;
  const uint npl = max(S >> 4u, 1u);  // lanes per ring probe (S >= 16), else 16 / S probes per lane
#endif
  for (uint c = 0u; c < nchunks; ++c) {
    const uint buf = c & 1u;
    const uint c4 = 4u * c;
#ifdef VBR_ZP_SGPROBE
    // chunk c - 1: every read of its copy-in entries happened before the last barrier
    if (c > 0u && tid < 4u && c4 - 4u + tid <= D) {
      ck_set(c4 - 4u + tid, prL[tid], prI[tid] | vbr_zp_pack_p(prP[tid]));
    }
#endif
    uint nc[4], ni[4], nL[4], nP[4], nI[4];
    for (uint r = 0u; r < 4u; ++r) {
      nc[r] = VBR_ZP_INF;
      ni[r] = 0u;
      nL[r] = 0u;
      nP[r] = VBR_ZP_PNONE;
      nI[r] = 0u;
    }
#ifdef VBR_ZP_NODIST
    // distance of each chunk node's copy-in winner (all from earlier chunks), from its key: the
    // candidate slot's distance (global), a dictionary marker, or ring / short codes of ring(src)
    uint djv[4];
    for (uint r = 0u; r < 4u; ++r) {
      const uint j = c4 + r;
      djv[r] = 0u;
      if (j == 0u || j > D) continue;
      const uint key = ZU(ck_get(j).x);
      if (key == VBR_ZP_INF) continue;
      const uint src = j - ZKLEN(key);
      const uint cand = ZKCAND(key);
      const uint sub = ZKSUB(key);
      if (cand < 8u) {
        djv[r] = ZU(ZpU2RO(pc.cands).v[(a + src - pc.cand_base) * pc.K + cand].y);
      } else if (cand == VBR_ZP_CAND_DICT) {
        djv[r] = 0x80000000u;
      } else if (cand == VBR_ZP_CAND_SHORT && sub >= 16u) {
        djv[r] = sub - 15u;
      } else {
        uvec2 v = ZU(RES_GET(src));
        uint base = v.y;
        for (uint k = vbr_zp_ring_idx(sub); k > 0u; --k) {
          const uint pp = vbr_zp_unpack_p(v.x);
          if (pp == VBR_ZP_PNONE) {
            base = 0u;
            break;
          }
          v = ZU(RES_GET(pp));
          base = v.y;
        }
        djv[r] = base == 0u ? 0u : uint(int(base) + vbr_zp_ring_off(sub));
      }
    }
#endif
    // phase X: resolve chunk c (all 4 nodes when there are no short copies; else X1 = nodes 0, 1)
    for (uint r = 0u; r < (ZP_SHORT != 0 ? 2u : 4u); ++r) {
      const uint j = c4 + r;
      if (j > D) break;
      if (j == 0u) {
        nc[r] = 0u;
      } else {
        const uint lit = pcost + ZU(LIT_COST(a, j));
        const uvec2 kc = ZU(ck_get(j));
        const uint ci = kc.y;
        if (ci <= lit) {
          const uint key = kc.x;
          const uint dj = ZU(DJ(r, j));
          const uint len = ZKLEN(key);
          const uint src = j - len;
          const uvec2 vs = ZU(RES_GET(src));
          const uint Ls = vs.y;
          nc[r] = ci;
          if ((dj & 0x80000000u) != 0u || dj == Ls) {
            nL[r] = Ls;
            nP[r] = vbr_zp_unpack_p(vs.x);
          } else {
            nL[r] = dj;
            nP[r] = src;
          }
          nI[r] = VBR_ZP_NODE | (ZKCAND(key) << 16u) | len;
        } else {
          nc[r] = lit;
          ni[r] = min(pins + 1u, VBR_ZP_MAX_INS);
          nL[r] = pL;
          nP[r] = pP;
          nI[r] = VBR_ZP_LIT_INFO;
        }
      }
      pcost = nc[r];
      pins = ni[r];
      pL = nL[r];
      pP = nP[r];
    }
    uvec4 rg = uvec4(0u);
#if ZP_SHORT
    if (q < 2u) {
      rg.x = nL[q];
      uint pp = nP[q];
      for (uint k = 1u; k < 4u && pp != VBR_ZP_PNONE; ++k) {
        const uvec2 v = ZU(RES_GET(pp));  // pp < 4c
        rg[k] = v.y;
        pp = vbr_zp_unpack_p(v.x);
      }
      if (lane == 0u) s_rg[q] = rg;
      const uint jq = c4 + q;
      if (jq < D && lane < 64u) {
        const uint v = short_val(lane, jq, D, a + jq, A + a + jq, aA, nw, ni[q], rg);
        if (v != VBR_ZP_INF) atomicMin(s_sb[buf][q][lane >> 5u], v);
      }
    } else
#endif
    {
      // chunk c - 1's buffer half (buf ^ 1) is no longer read: chunk c + 1's candidates go there
      if (q >= 2u) {
        pf_store(c + 1u, aA, tid - PF0, pf);
        pf = pf_load(c + 2u, a, D, tid - PF0);
      }
      const uint t3 = tid - 3u * LPN;  // node 3's lanes
#ifndef VBR_ZP_SGPROBE
      if (t3 < 4u * VBR_ZP_RING_PROBES) s_plen[buf ^ 1u][t3 / VBR_ZP_RING_PROBES][t3 % VBR_ZP_RING_PROBES] = VBR_ZP_INF;
      if (t3 < 4u) s_hit[buf ^ 1u][t3] = 0u;
#endif
#if ZP_SHORT
      if (t3 < 8u) s_sb[buf ^ 1u][t3 >> 1u][t3 & 1u] = VBR_ZP_INF;
#endif
    }
    PROF_T(1)
#if ZP_SHORT
    barrier();
    PROF_T(2)
    // X2: nodes 2, 3 (short copies from nodes 0, 1 of this chunk)
    for (uint r = 2u; r < 4u; ++r) {
      const uint j = c4 + r;
      if (j > D) break;
      const uint lit = pcost + ZU(LIT_COST(a, j));
      const uvec2 kc = ZU(ck_get(j));
      uint ci = kc.y;
      uint key = kc.x;
      uint sq = 4u, sl = 0u;
      for (uint l = 2u; l <= 3u; ++l) {
        if (r < l) continue;
        const uint qs = r - l;
        const uint pk = ZU(s_sb[buf][qs][l - 2u]);
        if (pk == VBR_ZP_INF) continue;
        const uint sc = nc[qs] + (pk >> 8u);
        const uint sk = ZKEY(c4 + qs, l, VBR_ZP_CAND_SHORT, pk & 0xFFu);
        if (sc < ci || (sc == ci && sk < key)) {
          ci = sc;
          key = sk;
          sq = qs;
          sl = l;
        }
      }
      if (ci <= lit) {
        uint src, dj, Ls, Ps;
        if (sq < 4u) {
          src = c4 + sq;
          const uvec4 rgs = ZU(s_rg[sq]);
          dj = vbr_zp_short_cand_dist(ZU(s_sb[buf][sq][sl - 2u]) & 0xFFu, rgs.x, rgs.y, rgs.z, rgs.w);
          Ls = nL[sq];
          Ps = nP[sq];
#ifndef VBR_ZP_NODIST
          if (tid == r) s_dist[j] = dj;
#endif
        } else {
          dj = ZU(DJ(r, j));
          src = j - ZKLEN(key);
          const uvec2 vs = ZU(RES_GET(src));
          Ls = vs.y;
          Ps = vbr_zp_unpack_p(vs.x);
        }
        nc[r] = ci;
        if ((dj & 0x80000000u) != 0u || dj == Ls) {
          nL[r] = Ls;
          nP[r] = Ps;
        } else {
          nL[r] = dj;
          nP[r] = src;
        }
        nI[r] = VBR_ZP_NODE | (ZKCAND(key) << 16u) | ZKLEN(key);
      } else {
        nc[r] = lit;
        ni[r] = min(pins + 1u, VBR_ZP_MAX_INS);
        nL[r] = pL;
        nP[r] = pP;
        nI[r] = VBR_ZP_LIT_INFO;
      }
      pcost = nc[r];
      pins = ni[r];
      pL = nL[r];
      pP = nP[r];
    }
    if (q >= 2u)
#endif
    {
      rg.x = nL[q];
      uint pp = nP[q];
      for (uint k = 1u; k < 4u && pp != VBR_ZP_PNONE; ++k) {
        if (pp >= c4) {
          rg[k] = nL[pp - c4];
          pp = nP[pp - c4];
        } else {
          const uvec2 v = ZU(RES_GET(pp));
          rg[k] = v.y;
          pp = vbr_zp_unpack_p(v.x);
        }
      }
    }
    PROF_T(3)
    const uint my_cost = nc[q], my_ins = ni[q], my_L = nL[q];
    const uint j = c4 + q;
    const uint maxl = (j < D) ? D - j : 0u;
    const uint cap = min(maxl, pc.max_zopfli_len);
#ifdef VBR_ZP_SGPROBE
    // ring probes of node q by EVERY subgroup of the node (identical results, no shared state):
    // npl lanes per probe (S >= 16; first mismatch = min over the lanes), or 16 / S probes per
    // lane (S = 8); then every lane gathers the 16 lengths (0 = no hit, else <= cap).
    uint rlp[8];
    for (uint k = 0u; k < 8u; ++k) rlp[k] = 0u;
    if (cap >= VBR_ZP_MIN_LEN && my_L != 0u) {  // uniform per node, hence per subgroup
      const uint pos = a + j;
      const uint posA = A + pos;
      uint m01[2];
      m01[0] = 0u;
      m01[1] = 0u;
      for (uint it = 0u; it < 2u; ++it) {
        if (it * S >= 16u) break;  // S >= 16: one round
        const uint r = (S >= 16u) ? ls / npl : ls + S * it;
        const uint part = (S >= 16u) ? ls % npl : 0u;
        const uint d = ring_dist(rg, r);
        uint m = 0u;
        if (d != 0u && d <= pos + pc.back_base && d <= pc.window &&
            load4(posA - d, aA, nw) == load4(posA, aA, nw)) {
          m = VBR_ZP_INF;
          for (uint off = 4u + 4u * part; off < cap; off += 4u * npl) {
            const uint z = load4(posA + off, aA, nw) ^ load4(posA - d + off, aA, nw);
            if (z != 0u) {
              m = off + (uint(findLSB(z)) >> 3u);
              break;
            }
          }
        }
        for (uint o = 1u; o < npl; o <<= 1u) m = min(m, subgroupShuffleXor(m, o));
        m01[it] = min(m, cap);
      }
      for (uint r = 0u; r < 16u; ++r) {
        const uint owner = (S >= 16u) ? r * npl : r % S;
        const uint v = subgroupShuffle(r < S ? m01[0] : m01[1], owner);
        rlp[r >> 1u] |= v << (16u * (r & 1u));
      }
    }
    PROF_T(4)
#if ZP_SHORT
    uvec2 sb;
    if (q < 2u) {
      sb = ZU(uvec2(s_sb[buf][q][0], s_sb[buf][q][1]));  // final since barrier 1
    } else {
      uint m2 = VBR_ZP_INF, m3 = VBR_ZP_INF;
      if (j < D) {
        for (uint tt = ls; tt < 64u; tt += S) {
          const uint v = short_val(tt, j, D, a + j, A + a + j, aA, nw, my_ins, rg);
          if (tt < 32u) m2 = min(m2, v);
          else m3 = min(m3, v);
        }
      }
      sb = uvec2(subgroupMin(m2), subgroupMin(m3));
    }
#endif
    PROF_T(5)
    PROF_T(6)
#else
    // ring probes (shared state, as the production main)
    if (cap >= VBR_ZP_MIN_LEN && my_L != 0u) {
      const uint pos = a + j;
      const uint posA = A + pos;
      const uint r = lane / PL;
      const uint d = ring_dist(rg, r);
      if (d != 0u && d <= pos + pc.back_base && d <= pc.window &&
          load4(posA - d, aA, nw) == load4(posA, aA, nw)) {
        if ((lane % PL) == 0u) atomicOr(s_hit[buf][q], 1u << r);
        for (uint off = 4u + 4u * (lane % PL); off < cap; off += 4u * PL) {
          const uint z = load4(posA + off, aA, nw) ^ load4(posA - d + off, aA, nw);
          if (z != 0u) {
            atomicMin(s_plen[buf][q][r], off + (uint(findLSB(z)) >> 3u));
            break;
          }
        }
      }
    }
    PROF_T(4)
#if ZP_SHORT
    if (q >= 2u) {
      if (j < D && lane < 64u) {
        const uint v = short_val(lane, j, D, a + j, A + a + j, aA, nw, my_ins, rg);
        if (v != VBR_ZP_INF) atomicMin(s_sb[buf][q][lane >> 5u], v);
      }
    }
#endif
    PROF_T(5)
    barrier();
    PROF_T(6)
    const uint hit = ZU(s_hit[buf][q]);
#if ZP_SHORT
    const uvec2 sb = ZU(uvec2(s_sb[buf][q][0], s_sb[buf][q][1]));
#endif
    if (tid < 4u && c4 + tid <= D) {
      ck_set(c4 + tid, nL[tid], nI[tid] | vbr_zp_pack_p(nP[tid]));
    }
#endif
    uvec2 lcs[NCACHE];
    uint want[NCACHE];
    for (uint k = 0u; k < NCACHE; ++k) {
      lcs[k] = uvec2(0u);
      want[k] = lane + LPN * k;
    }
    const uint ecount = f_edge_scan(buf, q, maxl >= 2u ? maxl : 0u, FRL_ARG, cap FSB_ARG, want, lcs);
    PROF_T(7)
    // phase A
#if !defined(ZP_I64) || !defined(VBR_ZP_NODIST)
    uint c_tgt[NCACHE], c_cost[NCACHE], c_key[NCACHE], c_dist[NCACHE];
#endif
    for (uint k = 0u; k < NCACHE; ++k) {
      const uint e = lane + LPN * k;
#if !defined(ZP_I64) || !defined(VBR_ZP_NODIST)
      c_tgt[k] = 0u;
      c_cost[k] = VBR_ZP_INF;
      c_key[k] = 0u;
      c_dist[k] = 0u;
#endif
      if (e < ecount) {
        const uvec2 lc = lcs[k];
        uint key, dist;
        const uint cost = my_cost + f_edge_cost(buf, q, lc, aA + j, my_ins, rg FSB_ARG, j, key, dist);
#ifdef ZP_I64
        atomicMin(s_ck[j + lc.x], pack64(uvec2(key, cost)));
#else
        atomicMin(s_cost[j + lc.x], cost);
#endif
#if !defined(ZP_I64) || !defined(VBR_ZP_NODIST)
        c_tgt[k] = j + lc.x;
        c_cost[k] = cost;
        c_key[k] = key;
        c_dist[k] = dist;
#endif
      }
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = f_edge_at(buf, q, maxl, FRL_ARG, cap FSB_ARG, e);
      uint key, dist;
      const uint cost = my_cost + f_edge_cost(buf, q, lc, aA + j, my_ins, rg FSB_ARG, j, key, dist);
#ifdef ZP_I64
      atomicMin(s_ck[j + lc.x], pack64(uvec2(key, cost)));
#else
      atomicMin(s_cost[j + lc.x], cost);
#endif
    }
    PROF_T(8)
    barrier();
    PROF_T(9)
#ifndef ZP_I64
    // phase B
    for (uint k = 0u; k < NCACHE; ++k) {
      if (c_cost[k] != VBR_ZP_INF && c_cost[k] == s_cost[c_tgt[k]]) atomicMin(s_key[c_tgt[k]], c_key[k]);
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = f_edge_at(buf, q, maxl, FRL_ARG, cap FSB_ARG, e);
      uint key, dist;
      const uint cost = my_cost + f_edge_cost(buf, q, lc, aA + j, my_ins, rg FSB_ARG, j, key, dist);
      if (cost == s_cost[j + lc.x]) atomicMin(s_key[j + lc.x], key);
    }
    PROF_T(10)
    barrier();
    PROF_T(11)
#endif
#ifndef VBR_ZP_NODIST
    // phase C
    for (uint k = 0u; k < NCACHE; ++k) {
      if (c_cost[k] != VBR_ZP_INF && ck_get(c_tgt[k]) == uvec2(c_key[k], c_cost[k])) {
        s_dist[c_tgt[k]] = c_dist[k];
      }
    }
    for (uint e = lane + LPN * NCACHE; e < ecount; e += LPN) {
      const uvec2 lc = f_edge_at(buf, q, maxl, FRL_ARG, cap FSB_ARG, e);
      uint key, dist;
      const uint cost = my_cost + f_edge_cost(buf, q, lc, aA + j, my_ins, rg FSB_ARG, j, key, dist);
      if (ck_get(j + lc.x) == uvec2(key, cost)) s_dist[j + lc.x] = dist;
    }
    PROF_T(12)
    barrier();
    PROF_T(13)
#endif
#ifdef VBR_ZP_SGPROBE
    for (uint r = 0u; r < 4u; ++r) {
      prL[r] = nL[r];
      prP[r] = nP[r];
      prI[r] = nI[r];
    }
#endif
  }
#ifdef VBR_ZP_SGPROBE
  {
    const uint c4 = 4u * (nchunks - 1u);  // the last chunk is still in registers
    if (tid < 4u && c4 + tid <= D) ck_set(c4 + tid, prL[tid], prI[tid] | vbr_zp_pack_p(prP[tid]));
    barrier();
  }
#endif

  // ---- backtrack ------------------------------------------------------------------------------
#ifdef VBR_ZP_NODIST
  // path node src gets (out-edge info | ZP_MARK, out-edge distance) in place of (info | P, L):
  // a backward copy src -> j has distance L(j) if P(j) == src, else L(src) (short code 0); a
  // dictionary word the token of its dictionary candidate.
  if (tid == 0u) {
    uint j = D;
    uvec2 vj = ck_get(j);
    for (uint guard = 0u; j > 0u && guard <= VBR_ZP_DOMAIN; ++guard) {
      const uint info = vj.x & VBR_ZP_INFO_MASK;
      const uint len = info & 0xFFFFu;
      if (len == 0u || len > j) break;  // cannot happen (every node is reachable)
      const uint src = j - len;
      const uvec2 vs = ck_get(src);
      uint dist = 0u;
      if (vbr_zp_is_copy(info)) {
        if (((info >> 16u) & 0xFu) == VBR_ZP_CAND_DICT) {
          const uvec2 mc = ZpU2RO(pc.dcands).v[a + src];
          dist = vbr_zp_dict_token(mc.x, mc.y);
        } else {
          dist = vbr_zp_unpack_p(vj.x) == src ? vj.y : vs.y;
        }
      }
      ck_set(src, dist, info | ZP_MARK);
      j = src;
      vj = vs;
    }
  }
  barrier();
#elif defined(ZP_I64)
  if (tid == 0u) {
    uint j = D;
    uint info = ck_get(j).x & VBR_ZP_INFO_MASK, dist = s_dist[j];
    for (uint guard = 0u; j > 0u && guard <= VBR_ZP_DOMAIN; ++guard) {
      const uint len = info & 0xFFFFu;
      if (len == 0u || len > j) break;
      const uint src = j - len;
      const uint ninfo = ck_get(src).x & VBR_ZP_INFO_MASK, ndist = s_dist[src];
      ck_set(src, 0xFFFFFFFFu, info);
      s_dist[src] = vbr_zp_is_copy(info) ? dist : 0u;
      j = src;
      info = ninfo;
      dist = ndist;
    }
  }
  barrier();
#else
  for (uint i = tid; i <= D; i += ZP_WG) s_cost[i] = 0u;
  barrier();
  if (tid == 0u) {
    uint j = D;
    uint info = s_key[j] & VBR_ZP_INFO_MASK, dist = s_dist[j];
    for (uint guard = 0u; j > 0u && guard <= VBR_ZP_DOMAIN; ++guard) {
      const uint len = info & 0xFFFFu;
      if (len == 0u || len > j) break;
      const uint src = j - len;
      const uint ninfo = s_key[src] & VBR_ZP_INFO_MASK, ndist = s_dist[src];
      s_cost[src] = info;
      s_key[src] = vbr_zp_is_copy(info) ? dist : 0u;
      j = src;
      info = ninfo;
      dist = ndist;
    }
  }
  barrier();
#endif

  // ---- output --------------------------------------------------------------------------------
  ZpU2WO mo = ZpU2WO(pc.main_out);
  ZpU2WO wo = ZpU2WO(pc.warm_out);
  for (uint i = tid; i < D; i += ZP_WG) {
#ifdef VBR_ZP_NODIST
    const uvec2 m = ck_get(i);
    const uvec2 v = (m.x & ZP_MARK) != 0u ? uvec2(m.x & ~ZP_MARK, m.y) : uvec2(0u);
#elif defined(ZP_I64)
    const uvec2 m = ck_get(i);
    const uint info = m.y == 0xFFFFFFFFu ? m.x : 0u;
    const uvec2 v = uvec2(info, info != 0u ? s_dist[i] : 0u);
#else
    const uint info = s_cost[i];
    const uvec2 v = uvec2(info, info != 0u ? s_key[i] : 0u);
#endif
    const uint pos = a + i;
    if (pos >= T0) {
      mo.v[pos] = v;
    } else {
      wo.v[t * VBR_ZP_WARM + (pos - (T0 - VBR_ZP_WARM))] = v;
    }
  }
#ifdef VBR_ZP_PROF
  barrier();
  PROF_T(14)
  prof[15] = nchunks;
  prof_write(prof);
#endif
}
#endif  // ZP_FAST
