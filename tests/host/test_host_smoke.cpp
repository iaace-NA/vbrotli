// vbrotli host smoke test: device init, staging ring transfers, fill_zero, add_one dispatch,
// bounds checking, validation error count. Exit 77 = no usable device (skipped).
#include "vk_context.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

[[noreturn]] void fail(const char* message) {
  std::fprintf(stderr, "FAIL: %s\n", message);
  std::exit(1);
}

void fill_pseudo_random(uint8_t* data, size_t bytes) {
  uint64_t state = 0x243F6A8885A308D3ull;
  for (size_t i = 0; i < bytes; ++i) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    data[i] = static_cast<uint8_t>(state);
  }
}

int run(vbr::Context& ctx) {
  const vbr::DeviceInfo& info = ctx.info();
  std::printf("device: %s\n", info.name.c_str());
  std::printf("  api version:      %u.%u.%u\n", VK_VERSION_MAJOR(info.api_version),
              VK_VERSION_MINOR(info.api_version), VK_VERSION_PATCH(info.api_version));
  std::printf("  vendor id:        0x%04x\n", info.vendor_id);
  std::printf("  subgroup size:    %u (min %u, max %u)\n", info.subgroup_size,
              info.min_subgroup_size, info.max_subgroup_size);
  std::printf("  max workgroup:    %u invocations, %u bytes shared\n",
              info.max_compute_workgroup_invocations, info.max_compute_shared_memory);
  std::printf("  device-local:     %llu bytes\n",
              static_cast<unsigned long long>(info.device_local_bytes));
  std::printf("  validation:       %s\n", ctx.validation_enabled() ? "enabled" : "disabled");

  // --- 1. 200 MiB upload/download round trip (crosses many 64 MiB staging slots) ---
  {
    const VkDeviceSize bytes = 200ull << 20;
    auto original = std::make_unique<uint8_t[]>(static_cast<size_t>(bytes));
    fill_pseudo_random(original.get(), static_cast<size_t>(bytes));

    vbr::Buffer device_buffer = ctx.create_device_buffer(bytes);
    ctx.upload(device_buffer, original.get(), bytes);
    auto round_trip = std::make_unique<uint8_t[]>(static_cast<size_t>(bytes));
    ctx.download(device_buffer, round_trip.get(), bytes);
    if (std::memcmp(original.get(), round_trip.get(), static_cast<size_t>(bytes)) != 0) {
      fail("200 MiB round-trip mismatch");
    }
    ctx.destroy_buffer(device_buffer);
    std::printf("200 MiB upload/download round-trip: OK\n");
  }

  // --- 2. unaligned small transfer at dst_offset 100 ---
  {
    constexpr VkDeviceSize bytes = 12345;
    constexpr VkDeviceSize offset = 100;
    auto original = std::make_unique<uint8_t[]>(bytes);
    fill_pseudo_random(original.get(), static_cast<size_t>(bytes));

    vbr::Buffer device_buffer = ctx.create_device_buffer(bytes + offset + 7);
    ctx.upload(device_buffer, original.get(), bytes, offset);
    std::vector<uint8_t> round_trip(static_cast<size_t>(bytes));
    ctx.download(device_buffer, round_trip.data(), bytes, offset);
    if (std::memcmp(original.get(), round_trip.data(), static_cast<size_t>(bytes)) != 0) {
      fail("unaligned (12345 bytes @ 100) round-trip mismatch");
    }
    ctx.destroy_buffer(device_buffer);
    std::printf("unaligned 12345-byte upload/download @ offset 100: OK\n");
  }

  // --- 3. fill_zero ---
  {
    const VkDeviceSize bytes = (5ull << 20) + 13;
    vbr::Buffer device_buffer = ctx.create_device_buffer(bytes);
    std::vector<uint8_t> garbage(static_cast<size_t>(bytes), 0xA5);
    ctx.upload(device_buffer, garbage.data(), bytes);
    ctx.fill_zero(device_buffer);
    std::vector<uint8_t> zeros(static_cast<size_t>(bytes), 0x5A);
    ctx.download(device_buffer, zeros.data(), bytes);
    for (VkDeviceSize i = 0; i < bytes; ++i) {
      if (zeros[static_cast<size_t>(i)] != 0) fail("fill_zero left non-zero bytes");
    }
    ctx.destroy_buffer(device_buffer);
    std::printf("fill_zero + download: OK\n");
  }

  // --- 4. add_one compute pipeline over 10,000,000 uint32 ---
  {
    constexpr uint32_t count = 10000000;
    const VkDeviceSize bytes = VkDeviceSize(count) * sizeof(uint32_t);
    const std::string spirv = vbr::shader_path("add_one.spv");

    vbr::Pipeline pipeline = ctx.create_compute_pipeline(spirv, 24);

    vbr::Buffer src_buffer = ctx.create_device_buffer(bytes);
    vbr::Buffer dst_buffer = ctx.create_device_buffer(bytes);

    std::vector<uint32_t> input(count);
    for (uint32_t i = 0; i < count; ++i) input[i] = (i * 2654435761u) ^ 0x9E3779B9u;
    ctx.upload(src_buffer, input.data(), bytes);

    struct PushConstants {
      uint64_t src;
      uint64_t dst;
      uint32_t n;
    } push{src_buffer.address, dst_buffer.address, count};
    static_assert(sizeof(PushConstants) == 24, "push constant block must be 24 bytes");

    const uint32_t groups = (count + 255) / 256;
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      ctx.cmd_dispatch(cmd, pipeline, &push, groups);
    });

    std::vector<uint32_t> output(count, 0);
    ctx.download(dst_buffer, output.data(), bytes);
    for (uint32_t i = 0; i < count; ++i) {
      if (output[i] != input[i] + 1u) fail("add_one produced wrong results");
    }

    ctx.destroy_buffer(src_buffer);
    ctx.destroy_buffer(dst_buffer);
    ctx.destroy_pipeline(pipeline);
    std::printf("add_one on 10,000,000 uint32: OK\n");
  }

  // --- 5. out-of-range transfers must throw std::out_of_range ---
  {
    vbr::Buffer tiny = ctx.create_device_buffer(1024);
    const std::vector<uint8_t> data(2048, 0);

    bool threw = false;
    try {
      ctx.upload(tiny, data.data(), 2048);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    if (!threw) fail("out-of-range upload did not throw std::out_of_range");

    threw = false;
    try {
      ctx.upload(tiny, data.data(), 100, 2000);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    if (!threw) fail("out-of-range upload offset did not throw std::out_of_range");

    threw = false;
    try {
      std::vector<uint8_t> out(2048);
      ctx.download(tiny, out.data(), 2048);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    if (!threw) fail("out-of-range download did not throw std::out_of_range");

    ctx.destroy_buffer(tiny);
    std::printf("out-of-range upload/download: OK (std::out_of_range)\n");
  }

  return 0;
}

}  // namespace

int main() {
  vbr::ContextOptions opts;
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create(opts);
  } catch (const std::exception& e) {
    std::printf("no usable Vulkan device: %s\n", e.what());
    return 77;
  }

  int status = 0;
  try {
    status = run(*ctx);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
    status = 1;
  }

  const uint32_t errors = ctx->validation_error_count();
  std::printf("validation errors: %u\n", errors);
  if (errors != 0) {
    std::fprintf(stderr, "FAIL: %u validation error(s) reported\n", errors);
    status = 1;
  }
  if (status == 0) std::printf("host smoke test: PASS\n");
  return status;
}