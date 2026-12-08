// Fixed-point PopulationCost (port of libbrotli's BrotliPopulationCost; cost model documented
// in src/host/block_splitter.h), evaluated by ONE SUBGROUP ("team") using only subgroup
// arithmetic / ballot operations: no shared memory and no barriers of any kind, so the
// subgroups of a workgroup can cost different histograms independently (and exit early).
// Works for any subgroup size up to 128 (ballots are uvec4).
//
// The includer defines, before including this file,
//   #define BS_COUNT(i) <expression>   count of symbol i (i < alphabet); may use the
//                                       parameters `hist`, `sa`, `sb` of bs_team_cost.
// Must be called in subgroup-uniform control flow; the result is subgroup-uniform.
//
// The alphabet is processed in "rows" of gl_SubgroupSize consecutive symbols, lane l holding
// symbol row * gl_SubgroupSize + l.

#ifndef BS_COUNT
#error "define BS_COUNT(i) before including blocksplit_cost.glsl"
#endif

// Lowest set bit of a ballot, VBR_BS_NONE if empty (per-invocation, no group operation).
uint bs_ballot_lsb(uvec4 b) {
  if (b.x != 0u) return uint(findLSB(b.x));
  if (b.y != 0u) return 32u + uint(findLSB(b.y));
  if (b.z != 0u) return 64u + uint(findLSB(b.z));
  if (b.w != 0u) return 96u + uint(findLSB(b.w));
  return VBR_BS_NONE;
}

bool bs_ballot_bit(uvec4 b, uint lane) { return ((b[lane >> 5u] >> (lane & 31u)) & 1u) != 0u; }

// int64 subgroup sum for values with 0 <= v and sum < 2^55 (no 64-bit subgroup ops needed):
// 24-bit low limbs sum to < 2^24 * 128 < 2^31 for subgroups <= 128 lanes.
int64_t bs_subgroup_sum_i64(int64_t v) {
  const uint lo = subgroupAdd(uint(v & int64_t(0xFFFFFF)));
  const uint hi = subgroupAdd(uint(v >> 24));
  return (int64_t(hi) << 24) + int64_t(lo);
}

int64_t bs_team_cost(U32Ref tab, uint alphabet, U32Ref hist, uint sa, uint sb) {
  const uint lane = gl_SubgroupInvocationID;
  const uint SG = gl_SubgroupSize;
  const uint rows = (alphabet + SG - 1u) / SG;

  // ---- pass 1: total, number of used symbols, and the <= 4 smallest-key statistics ----
  uint ltotal = 0u, lnnz = 0u, lmax = 0u, lmin = 0xFFFFFFFFu;
  for (uint t = 0u; t < rows; ++t) {
    const uint i = t * SG + lane;
    const uint c = i < alphabet ? BS_COUNT(i) : 0u;
    ltotal += c;
    if (c != 0u) {
      ++lnnz;
      lmax = max(lmax, c);
      lmin = min(lmin, c);
    }
  }
  const uint total = subgroupAdd(ltotal);
  const uint nnz = subgroupAdd(lnnz);
  if (total == 0u || nnz == 1u) return 12 * BS_ONE;
  if (nnz == 2u) return (20 + int64_t(total)) * BS_ONE;
  const uint hmax = subgroupMax(lmax);
  if (nnz == 3u) return (28 + 2 * int64_t(total) - int64_t(hmax)) * BS_ONE;
  if (nnz == 4u) {
    // h23 = sum of the two smallest counts: the minimum, then the minimum of the rest after
    // removing one occurrence (the one with the smallest symbol index) of the minimum.
    const uint m1 = subgroupMin(lmin);
    uint lidx = VBR_BS_NONE;
    for (uint t = 0u; t < rows; ++t) {
      const uint i = t * SG + lane;
      const uint c = i < alphabet ? BS_COUNT(i) : 0u;
      if (c == m1 && lidx == VBR_BS_NONE) lidx = i;
    }
    const uint idx1 = subgroupMin(lidx);
    uint lmin2 = 0xFFFFFFFFu;
    for (uint t = 0u; t < rows; ++t) {
      const uint i = t * SG + lane;
      const uint c = i < alphabet ? BS_COUNT(i) : 0u;
      if (c != 0u && i != idx1) lmin2 = min(lmin2, c);
    }
    const uint m2 = subgroupMin(lmin2);
    const uint h23 = m1 + m2;
    const uint h01 = total - h23;
    return (37 + 3 * int64_t(h23) + 2 * int64_t(h01) - int64_t(max(h23, hmax))) * BS_ONE;
  }

  // ---- pass 2 (rows in reverse order, tracking the next nonzero symbol for zero runs) ----
  const uint ltot = bs_log2(tab, total);
  int64_t bits = 0;
  uint lmaxd = 1u;
  uint z0 = 0u, z17 = 0u;   // this lane's zero-run code-length symbols (codes 0 and 17)
  uint depth_count[16];      // subgroup-uniform counts of code lengths 0..15 of used symbols
  for (uint d = 0u; d < 16u; ++d) depth_count[d] = 0u;
  uint next_nz = alphabet;   // first nonzero symbol index >= (t + 1) * SG (uniform)
  for (uint tt = 0u; tt < rows; ++tt) {
    const uint t = rows - 1u - tt;
    const uint base = t * SG;
    const uint i = base + lane;
    const uint c = i < alphabet ? BS_COUNT(i) : 0u;
    const uvec4 nzb = subgroupBallot(c != 0u);
    uint depth = 16u;  // 16: not a used symbol
    if (c != 0u) {
      const uint lp = ltot - bs_log2(tab, c);
      bits += int64_t(c) * int64_t(lp);
      depth = min(15u, (lp + (1u << (BS_FRAC - 1u))) >> BS_FRAC);
      lmaxd = max(lmaxd, depth);
    } else if (i < alphabet) {
      bool prev_nz;
      if (lane > 0u) {
        prev_nz = bs_ballot_bit(nzb, lane - 1u);
      } else {
        prev_nz = base > 0u && BS_COUNT(base - 1u) != 0u;
      }
      if (i == 0u || prev_nz) {  // start of a zero run
        const uint above = bs_ballot_lsb(nzb & gl_SubgroupGtMask);
        const uint r = above != VBR_BS_NONE ? base + above : next_nz;
        if (r < alphabet) {  // trailing zeros are implicit
          uint reps = r - i;
          if (reps < 3u) {
            z0 += reps;
          } else {
            reps -= 2u;
            for (uint guard = 0u; guard < 8u && reps > 0u; ++guard) {
              ++z17;
              bits += 3 * BS_ONE;
              reps >>= 3u;
            }
          }
        }
      }
    }
    for (uint d = 0u; d < 16u; ++d) depth_count[d] += subgroupBallotBitCount(subgroupBallot(depth == d));
    const uint first = bs_ballot_lsb(nzb);
    if (first != VBR_BS_NONE) next_nz = base + first;
  }
  bits = bs_subgroup_sum_i64(bits);
  const uint maxd = subgroupMax(lmaxd);
  depth_count[0] += subgroupAdd(z0);
  const uint d17 = subgroupAdd(z17);
  // BrotliBitsEntropy of the code-length-code histogram (codes 0..15 and 17; code 16 unused),
  // floored at 1 bit per entry. sum(dk) < 2^11, so sum(dk * L(dk)) < 2^31 fits a uint.
  uint dsum = d17, dterm = d17 * bs_log2(tab, d17);
  for (uint d = 0u; d < 16u; ++d) {
    dsum += depth_count[d];
    dterm += depth_count[d] * bs_log2(tab, depth_count[d]);
  }
  int64_t dbits = int64_t(dsum) * int64_t(bs_log2(tab, dsum)) - int64_t(dterm);
  if (dbits < int64_t(dsum) * BS_ONE) dbits = int64_t(dsum) * BS_ONE;
  return bits + int64_t(18u + 2u * maxd) * BS_ONE + dbits;
}
