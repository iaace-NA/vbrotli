// GPU upload helper for the RFC 7932 static tables (lives in tests/gpu because
// it needs vbr::Context from the host library, which src/common must not depend
// on). Only built when the vbr_host target exists.
#pragma once

#include "rfc7932_tables.h"
#include "vk_context.h"

namespace vbr {

// Device-local buffers holding the static tables, ready for buffer_reference
// addresses in push constants.
struct GpuStaticTables {
  Buffer dict;      // VBR_DICT_SIZE bytes
  Buffer lut;       // DictLUT
  Buffer transforms;  // TransformEntry[VBR_NUM_TRANSFORMS]
  Buffer affixes;   // concatenated affix strings
};

// Creates DEVICE_LOCAL buffers and uploads the table contents.
GpuStaticTables upload_static_tables(Context& ctx, const StaticTables& tables);

// Destroys all buffers (resets them to {}).
void destroy(Context& ctx, GpuStaticTables& tables);

}  // namespace vbr
