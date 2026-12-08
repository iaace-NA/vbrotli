// Shared pieces of the block-split kernels (block_split_*.comp).
//
// Includer must declare `#version 460` and nothing else first; this file enables the
// extensions, declares the push-constant block, the buffer-reference types, the fixed-point
// log2 and a workgroup scan. The cost function lives in blocksplit_cost.glsl. Workgroup size
// is VBR_BS_WG for every kernel; workgroup helpers must be called in uniform control flow.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require

#include "vbr_blocksplit_abi.h"

#ifndef BS_LOCAL_SIZE
#define BS_LOCAL_SIZE VBR_BS_WG
#endif
layout(local_size_x = BS_LOCAL_SIZE) in;

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer BsDescRef {
  BsDesc d;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer BsStateRef {
  BsState s;
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32Ref {
  uint v[];
};
layout(buffer_reference, std430, buffer_reference_align = 8) buffer I64Ref {
  int64_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer U16Ref {
  uint16_t v[];
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer GroupRef {
  BsGroupState v[];
};

layout(push_constant, scalar) uniform PushBlock {
  BsPush pc;
};

#define BS_D (BsDescRef(pc.desc).d)
#define BS_FRAC VBR_BS_FRAC_BITS
#define BS_ONE (int64_t(1) << BS_FRAC)

// ---- fixed-point log2 ---------------------------------------------------------------------
// L(x) = table[x] for x < 4096, else table[x >> e] + e * 2^16 with e = msb(x) - 11 (mantissa
// truncated to 12 bits). Identical integer recipe on the CPU reference.
uint bs_log2(U32Ref tab, uint x) {
  if (x < VBR_BS_LOG_TABLE_SIZE) return tab.v[x];
  const int e = findMSB(x) - int(VBR_BS_LOG_TABLE_BITS - 1u);
  return tab.v[x >> uint(e)] + (uint(e) << BS_FRAC);
}

// Exclusive scan of one uint per lane over the workgroup (serial over VBR_BS_WG partials;
// these kernels run as a single workgroup and the scan is not the bottleneck).
#ifndef BS_NO_WG_SCAN
shared uint bs_scan[VBR_BS_WG];
shared uint bs_scan_total;
uint bs_wg_exclusive_scan(uint v) {
  const uint lid = gl_LocalInvocationID.x;
  barrier();
  bs_scan[lid] = v;
  barrier();
  if (lid == 0u) {
    uint acc = 0u;
    for (uint t = 0u; t < VBR_BS_WG; ++t) {
      const uint x = bs_scan[t];
      bs_scan[t] = acc;
      acc += x;
    }
    bs_scan_total = acc;
  }
  barrier();
  return bs_scan[lid];
}
#endif  // BS_NO_WG_SCAN
