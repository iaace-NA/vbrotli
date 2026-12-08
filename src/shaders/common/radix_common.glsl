// Shared definitions for the GPU LSD radix sort (radix_hist / radix_scan / radix_scatter .comp)
// and its host driver vbr::RadixSortGpu (src/host/match_finder.h mirrors the constants).
//
// Sort layout: SoA uint32 keys + uint32 values. One pass sorts by the 8-bit digit
// (key >> shift) & 255. Tile t covers elements [t * TILE, (t + 1) * TILE). Per pass:
//   radix_hist    one workgroup per tile: hist[d * tiles + t] = count of digit d in tile t
//   radix_scan    one workgroup per digit: exclusive scan of hist[d * tiles + 0 .. tiles) in
//                 place, totals[d] = digit total
//   radix_scatter one workgroup per tile: stable scatter to
//                 excl_scan(totals)[d] + hist[d * tiles + t] + rank within the tile
//
// Inside a tile the element order is (subgroup id, round, lane):
//   element = tile * TILE + gl_SubgroupID * (gl_SubgroupSize * ITEMS) + r * gl_SubgroupSize + lane
// which is the natural index order, so ranks computed in that order make the sort stable for any
// subgroup size (requires full subgroups: 256 is a multiple of every supported subgroup size).
//
// The includer must enable GL_EXT_buffer_reference, GL_EXT_shader_explicit_arithmetic_types,
// GL_KHR_shader_subgroup_basic and GL_KHR_shader_subgroup_ballot.
#ifndef VBR_RADIX_COMMON_GLSL
#define VBR_RADIX_COMMON_GLSL

#define VBR_RADIX_LOCAL_SIZE 256
#define VBR_RADIX_ITEMS 16                                       // elements per thread per tile
#define VBR_RADIX_TILE (VBR_RADIX_LOCAL_SIZE * VBR_RADIX_ITEMS)  // 4096
// Workgroups per dispatch row: tiles are dispatched as a 2-D grid (x <= this) so that
// n up to 2^28 (65536 tiles) stays below maxComputeWorkGroupCount[0] (>= 65535).
#define VBR_RADIX_GRID_X 32768u

layout(buffer_reference, std430, buffer_reference_align = 4) buffer VbrRadixU32 {
  uint v[];
};

// Linear workgroup index of a 2-D tile grid.
uint vbr_radix_tile_index() {
  return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

// Ballot of the lanes that are `valid` and whose 8-bit digit equals this lane's digit
// (warp-level multisplit: 8 ballots). Must be reached by every lane of the subgroup.
uvec4 vbr_radix_match8(uint d, bool valid) {
  uvec4 m = subgroupBallot(valid);
  for (uint b = 0u; b < 8u; ++b) {
    bool bit = ((d >> b) & 1u) != 0u;
    uvec4 bb = subgroupBallot(bit);
    m &= bit ? bb : ~bb;
  }
  return m;
}

#endif  // VBR_RADIX_COMMON_GLSL
