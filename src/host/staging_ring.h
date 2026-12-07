// vbrotli host runtime: 3-slot staging ring for synchronous chunked uploads/downloads
// (private to src/host).
#pragma once

#include "vk_context.h"

#include <vector>

namespace vbr {

struct StagingSlot {
  Buffer buffer{};               // host-visible, persistently mapped
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  uint64_t last_value = 0;       // timeline value of this slot's last submission
  bool pending = false;          // a copy touching this slot is still in flight
};

struct StagingRing;
// Frees the slot command buffers and VMA buffers. Called by ~StagingRing; must run
// before vmaDestroyAllocator() (VMA asserts on leaked allocations).
void staging_ring_destroy(StagingRing& ring);

struct StagingRing {
  ~StagingRing() {
    if (device != VK_NULL_HANDLE) staging_ring_destroy(*this);
  }

  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  VmaAllocator allocator = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkSemaphore timeline = VK_NULL_HANDLE;
  uint64_t* timeline_value = nullptr;  // shared with Context::Impl (all signal values strictly increase)
  VkDeviceSize slot_bytes = 0;
  std::vector<StagingSlot> slots;  // 3 slots
};

// Creates 3 mapped host-visible slot buffers + one command buffer per slot.
// readback=false -> HOST_ACCESS_SEQUENTIAL_WRITE (upload ring);
// readback=true  -> HOST_ACCESS_RANDOM (download ring, typically HOST_CACHED).
void staging_ring_init(StagingRing& ring, VkDevice device, VkQueue queue, VmaAllocator allocator,
                       VkCommandPool pool, VkSemaphore timeline, uint64_t* timeline_value,
                       VkDeviceSize slot_bytes, bool readback);

// Blocks until the shared timeline semaphore reaches `value`.
void staging_ring_wait(const StagingRing& ring, uint64_t value);

// Chunked host -> device transfer through the ring; returns when all data has landed.
// Throws std::out_of_range if [dst_offset, dst_offset+bytes) exceeds dst.size.
void staging_ring_upload(StagingRing& ring, const Buffer& dst, const void* src,
                         VkDeviceSize bytes, VkDeviceSize dst_offset);

// Chunked device -> host transfer through the ring (pipelined); returns when all data
// has been memcpy'd out. Throws std::out_of_range if the src range exceeds src.size.
void staging_ring_download(StagingRing& ring, const Buffer& src, void* dst, VkDeviceSize bytes,
                           VkDeviceSize src_offset);

}  // namespace vbr