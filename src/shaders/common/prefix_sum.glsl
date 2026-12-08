// Single-pass decoupled look-back exclusive prefix sum (Merrill & Garland 2016),
// shared by scan_lookback.comp (generic uint32 scan) and token_scan.comp
// (BrotliToken out_offset scan). uint32, wrapping.
//
// The including shader must enable, BEFORE including this file:
//   #extension GL_EXT_buffer_reference : require
//   #extension GL_EXT_shader_explicit_arithmetic_types : require
//   #extension GL_KHR_shader_subgroup_basic / _arithmetic / _ballot / _vote : require
// and declare `layout(local_size_x = VBR_SCAN_LOCAL_SIZE) in;`.
//
// Tiles: VBR_SCAN_TILE = 256 invocations x 16 elements. Invocation `tid`
// owns elements base + k*256 + tid (k = 0..15), so every global load/store is
// coalesced. Within a tile: 16 subgroupInclusiveAdd scans, then subgroup 0
// scans the (16 x NumSubgroups) partial sums; correct for any subgroup size
// >= 4 (gl_SubgroupSize is queried, never assumed).
//
// Tile order: tiles are claimed with an atomic counter (status word 0), not
// gl_WorkGroupID, so a tile's predecessors were all claimed by workgroups that
// are already running; those never wait on later tiles, so the look-back spin
// always makes progress.
//
// Status buffer (uint32 words; zeroed with vkCmdFillBuffer before EVERY use):
//   word 0            tile ticket counter
//   word 1            error flag (1 = look-back spin limit hit; result invalid)
//   word 2 + 2t + 0   tile t: (state << 16) | low 16 bits of value
//   word 2 + 2t + 1   tile t: (state << 16) | high 16 bits of value
// state: 0 = empty, 1 = aggregate (tile sum), 2 = inclusive prefix.
// Each word is written once per state with atomicExchange and read with an
// atomic; a reader only accepts a pair whose two states match, so the 32-bit
// value is always consistent without relying on cross-word memory ordering.

#ifndef VBR_PREFIX_SUM_GLSL
#define VBR_PREFIX_SUM_GLSL

#define VBR_SCAN_LOCAL_SIZE 256u
#define VBR_SCAN_EPT 16u
#define VBR_SCAN_TILE (VBR_SCAN_LOCAL_SIZE * VBR_SCAN_EPT)
// Partial sums per tile: EPT x NumSubgroups, NumSubgroups <= 256 / 4.
#define VBR_SCAN_MAX_PARTS (VBR_SCAN_EPT * (VBR_SCAN_LOCAL_SIZE / 4u))

#define VBR_SCAN_ST_AGG 1u
#define VBR_SCAN_ST_INCL 2u
#define VBR_SCAN_COUNTER_WORD 0u
#define VBR_SCAN_ERROR_WORD 1u
#define VBR_SCAN_STATUS_BASE 2u
// Look-back spin limit (hang safety valve only; never reached when the
// dispatch-order argument above holds).
#define VBR_SCAN_SPIN_LIMIT (1u << 20)

layout(buffer_reference, std430) buffer VbrScanStatusBuf {
  uint w[];
};

shared uint vbr_scan_s_parts[VBR_SCAN_MAX_PARTS];
shared uint vbr_scan_s_prefix;
shared uint vbr_scan_s_tile;

// Claims the next tile index (dispatch order). Call from ALL invocations.
uint vbr_scan_claim_tile(uint64_t status_addr) {
  if (gl_LocalInvocationIndex == 0u) {
    vbr_scan_s_tile = atomicAdd(VbrScanStatusBuf(status_addr).w[VBR_SCAN_COUNTER_WORD], 1u);
  }
  barrier();
  return vbr_scan_s_tile;
}

void vbr_scan_publish(VbrScanStatusBuf st, uint tile, uint state, uint value) {
  uint wi = VBR_SCAN_STATUS_BASE + 2u * tile;
  atomicExchange(st.w[wi], (state << 16) | (value & 0xFFFFu));
  atomicExchange(st.w[wi + 1u], (state << 16) | (value >> 16));
}

// Called by subgroup 0 only (all its lanes active). Publishes the tile's
// aggregate, looks back over predecessors (one tile per lane, a full subgroup
// window at a time) and publishes the inclusive prefix. Returns the tile's
// exclusive prefix (subgroup-uniform).
uint vbr_scan_lookback(uint64_t status_addr, uint tile, uint agg) {
  VbrScanStatusBuf st = VbrScanStatusBuf(status_addr);
  uint lane = gl_SubgroupInvocationID;
  if (tile == 0u) {
    if (lane == 0u) vbr_scan_publish(st, 0u, VBR_SCAN_ST_INCL, agg);
    return 0u;
  }
  if (lane == 0u) vbr_scan_publish(st, tile, VBR_SCAN_ST_AGG, agg);

  uint excl = 0u;
  int top = int(tile) - 1;
  uint spins = 0u;
  // Each full window either finds an inclusive prefix (break) or moves `top`
  // down by gl_SubgroupSize; lanes with t < 0 count as "inclusive 0", so the
  // window that reaches tile 0 always terminates.
  while (top >= 0) {
    int t = top - int(lane);
    bool valid = true;
    bool incl = true;
    uint val = 0u;
    if (t >= 0) {
      uint wi = VBR_SCAN_STATUS_BASE + 2u * uint(t);
      uint lo = atomicOr(st.w[wi], 0u);
      uint hi = atomicOr(st.w[wi + 1u], 0u);
      uint f = lo >> 16;
      valid = (f != 0u) && (f == (hi >> 16));
      incl = (f == VBR_SCAN_ST_INCL);
      val = (lo & 0xFFFFu) | (hi << 16);
    }
    if (!subgroupAll(valid)) {
      spins++;
      if (spins > VBR_SCAN_SPIN_LIMIT) {
        if (lane == 0u) atomicExchange(st.w[VBR_SCAN_ERROR_WORD], 1u);
        break;
      }
      continue;
    }
    uvec4 b = subgroupBallot(incl);
    if (subgroupBallotBitCount(b) != 0u) {
      uint first = subgroupBallotFindLSB(b);  // nearest inclusive predecessor
      excl += subgroupAdd(lane <= first ? val : 0u);
      break;
    }
    excl += subgroupAdd(val);
    top -= int(gl_SubgroupSize);
  }
  if (lane == 0u) vbr_scan_publish(st, tile, VBR_SCAN_ST_INCL, excl + agg);
  return excl;
}

// Exclusive scan of one tile. On entry v[k] is element base + k*256 + tid
// (0 for out-of-range elements); on return v[k] is its global exclusive prefix.
// Call from ALL invocations (contains barriers). Uses VBR_SCAN_EPT registers.
void vbr_scan_tile(uint64_t status_addr, uint tile, inout uint v[VBR_SCAN_EPT]) {
  uint sg = gl_SubgroupID;
  uint nsg = gl_NumSubgroups;
  uint lane = gl_SubgroupInvocationID;
  for (uint k = 0u; k < VBR_SCAN_EPT; k++) {
    uint incl = subgroupInclusiveAdd(v[k]);
    if (lane == gl_SubgroupSize - 1u) vbr_scan_s_parts[k * nsg + sg] = incl;
    v[k] = incl - v[k];
  }
  barrier();
  if (sg == 0u) {
    uint m = VBR_SCAN_EPT * nsg;
    uint per = (m + gl_SubgroupSize - 1u) / gl_SubgroupSize;
    uint beg = lane * per;
    uint end = min(beg + per, m);
    uint sum = 0u;
    for (uint j = beg; j < end; j++) sum += vbr_scan_s_parts[j];
    uint r = subgroupExclusiveAdd(sum);
    uint agg = subgroupAdd(sum);
    for (uint j = beg; j < end; j++) {
      uint x = vbr_scan_s_parts[j];
      vbr_scan_s_parts[j] = r;
      r += x;
    }
    uint prefix = vbr_scan_lookback(status_addr, tile, agg);
    if (lane == 0u) vbr_scan_s_prefix = prefix;
  }
  barrier();
  uint pre = vbr_scan_s_prefix;
  for (uint k = 0u; k < VBR_SCAN_EPT; k++) v[k] += pre + vbr_scan_s_parts[k * nsg + sg];
}

// Number of uint32 status words for `tiles` tiles.
#define VBR_SCAN_STATUS_WORDS(tiles) (VBR_SCAN_STATUS_BASE + 2u * (tiles))

#endif  // VBR_PREFIX_SUM_GLSL
