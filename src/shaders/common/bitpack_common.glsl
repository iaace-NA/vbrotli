// Shared declarations for bitpack_reduce.comp, bitpack_scan.comp and bitpack.comp
// (PLAN.md §5 stage 5; contract in vbr_entropy_abi.h).
//
// The includer must enable GL_EXT_buffer_reference, GL_EXT_shader_explicit_arithmetic_types,
// GL_KHR_shader_subgroup_basic and GL_KHR_shader_subgroup_arithmetic before including this file,
// and declare layout(local_size_x = VBR_BITPACK_WG_SIZE).
// Subgroup operations are used only on uint32 values and work for any subgroup size that divides
// the workgroup size (8, 16, 32, 64, 128).

#ifndef BITPACK_COMMON_GLSL
#define BITPACK_COMMON_GLSL

#include "vbr_entropy_abi.h"

layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer BpEntries { uvec2 e[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer BpU32 { uint32_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer BpU64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer BpStatus { BitpackStatus s; };

layout(push_constant) uniform BpPush { BitpackPush pc; };

// Workgroup id over a 2D dispatch grid (x <= 65535 groups per row).
uint bp_group_id() { return gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x; }

uint bp_clamp_nbits(uint nb) { return min(nb, 32u); }
uint bp_mask_bits(uint bits, uint nb) { return nb >= 32u ? bits : (bits & ((1u << nb) - 1u)); }

// Workgroup-wide exclusive scan of one uint32 per invocation (sum must fit in 32 bits).
// Must be called by every invocation of the workgroup (contains barriers).
shared uint bp_s_sg[VBR_BITPACK_WG_SIZE];
shared uint bp_s_total;
uint bp_wg_exclusive_scan(uint v, out uint total) {
  const uint incl = subgroupInclusiveAdd(v);
  const uint sg_total = subgroupAdd(v);
  if (subgroupElect()) bp_s_sg[gl_SubgroupID] = sg_total;
  barrier();
  if (gl_LocalInvocationID.x == 0u) {
    uint run = 0u;
    for (uint i = 0u; i < gl_NumSubgroups && i < VBR_BITPACK_WG_SIZE; ++i) {
      const uint x = bp_s_sg[i];
      bp_s_sg[i] = run;
      run += x;
    }
    bp_s_total = run;
  }
  barrier();
  total = bp_s_total;
  const uint r = bp_s_sg[gl_SubgroupID] + incl - v;
  barrier();  // bp_s_sg / bp_s_total may be reused by the next call
  return r;
}

#endif  // BITPACK_COMMON_GLSL
