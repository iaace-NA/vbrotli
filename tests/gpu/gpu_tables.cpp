#include "gpu_tables.h"

namespace vbr {

GpuStaticTables upload_static_tables(Context& ctx, const StaticTables& tables) {
  GpuStaticTables g;
  auto put = [&ctx](Buffer& b, const void* data, VkDeviceSize bytes) {
    b = ctx.create_device_buffer(bytes);
    if (bytes > 0) ctx.upload(b, data, bytes);
  };
  put(g.dict, tables.dict.data(), tables.dict.size());
  put(g.lut, &tables.lut, sizeof(tables.lut));
  put(g.transforms, tables.transforms.data(),
      tables.transforms.size() * sizeof(TransformEntry));
  put(g.affixes, tables.affixes.data(), tables.affixes.size());
  return g;
}

void destroy(Context& ctx, GpuStaticTables& tables) {
  ctx.destroy_buffer(tables.dict);
  ctx.destroy_buffer(tables.lut);
  ctx.destroy_buffer(tables.transforms);
  ctx.destroy_buffer(tables.affixes);
}

}  // namespace vbr
