#include "staging_ring.h"

#include "vk_util.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace vbr {
namespace {

constexpr size_t kSlotCount = 3;

void check_range(VkDeviceSize offset, VkDeviceSize bytes, VkDeviceSize size, const char* what) {
  if (bytes > size || offset > size - bytes) {
    throw std::out_of_range(std::string(what) + ": range [" + std::to_string(offset) + ", " +
                            std::to_string(offset + bytes) + ") exceeds buffer size " +
                            std::to_string(size));
  }
}

uint64_t submit_signal(StagingRing& ring, VkCommandBuffer cmd) {
  const uint64_t value = ++(*ring.timeline_value);
  VkSemaphoreSubmitInfo signal{};
  signal.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  signal.semaphore = ring.timeline;
  signal.value = value;

  VkCommandBufferSubmitInfo cb{};
  cb.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  cb.commandBuffer = cmd;

  VkSubmitInfo2 submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &cb;

  check(vkQueueSubmit2(ring.queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit2");
  return value;
}

void record_copy(StagingSlot& slot, size_t slot_index, const StagingHooks* hooks, VkBuffer src,
                 VkDeviceSize src_offset, VkBuffer dst, VkDeviceSize dst_offset,
                 VkDeviceSize bytes) {
  check(vkResetCommandBuffer(slot.cmd, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(slot.cmd, &begin), "vkBeginCommandBuffer");
  if (hooks && hooks->begin_copy) hooks->begin_copy(hooks->user, slot.cmd, slot_index);
  VkBufferCopy copy{};
  copy.srcOffset = src_offset;
  copy.dstOffset = dst_offset;
  copy.size = bytes;
  vkCmdCopyBuffer(slot.cmd, src, dst, 1, &copy);
  if (hooks && hooks->end_copy) hooks->end_copy(hooks->user, slot.cmd, slot_index);
  check(vkEndCommandBuffer(slot.cmd), "vkEndCommandBuffer");
}

// Waits for slot `slot_index`'s last copy (through the hooks when given).
void wait_slot(const StagingRing& ring, size_t slot_index, const StagingHooks* hooks) {
  const uint64_t value = ring.slots[slot_index].last_value;
  if (hooks && hooks->wait) hooks->wait(hooks->user, ring, value);
  else staging_ring_wait(ring, value);
  if (hooks && hooks->copy_done) hooks->copy_done(hooks->user, slot_index);
}

}  // namespace

void staging_ring_wait(const StagingRing& ring, uint64_t value) {
  VkSemaphoreWaitInfo wait{};
  wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wait.semaphoreCount = 1;
  wait.pSemaphores = &ring.timeline;
  wait.pValues = &value;
  check(vkWaitSemaphores(ring.device, &wait, UINT64_MAX), "vkWaitSemaphores");
}

void staging_ring_init(StagingRing& ring, VkDevice device, VkQueue queue, VmaAllocator allocator,
                       VkCommandPool pool, VkSemaphore timeline, uint64_t* timeline_value,
                       VkDeviceSize slot_bytes, bool readback) {
  ring.device = device;
  ring.queue = queue;
  ring.allocator = allocator;
  ring.pool = pool;
  ring.timeline = timeline;
  ring.timeline_value = timeline_value;
  ring.slot_bytes = slot_bytes;
  ring.slots.resize(kSlotCount);

  for (StagingSlot& slot : ring.slots) {
    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = slot_bytes;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    alloc_info.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                       (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                 : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);

    VmaAllocationInfo vma_info{};
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    const VkResult vma_result =
        vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &buffer, &allocation, &vma_info);
    if (vma_result != VK_SUCCESS) {
      throw VulkanError(vma_result,
                        std::string("vmaCreateBuffer (staging slot) failed: ") +
                            result_name(vma_result));
    }

    slot.buffer.buffer = buffer;
    slot.buffer.allocation = allocation;
    slot.buffer.size = slot_bytes;
    slot.buffer.mapped = vma_info.pMappedData;
    // No device address: staging buffers are never shader-visible and lack
    // VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT.

    VkCommandBufferAllocateInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_info.commandPool = pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device, &cmd_info, &slot.cmd), "vkAllocateCommandBuffers");
  }
}

void staging_ring_destroy(StagingRing& ring) {
  for (StagingSlot& slot : ring.slots) {
    if (slot.cmd != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(ring.device, ring.pool, 1, &slot.cmd);
    }
    if (slot.buffer.buffer != VK_NULL_HANDLE) {
      vmaDestroyBuffer(ring.allocator, slot.buffer.buffer, slot.buffer.allocation);
    }
    slot = StagingSlot{};
  }
  ring.slots.clear();
  ring.device = VK_NULL_HANDLE;  // idempotent: the destructor checks this flag
}

void staging_ring_upload(StagingRing& ring, const Buffer& dst, const void* src,
                         VkDeviceSize bytes, VkDeviceSize dst_offset, const StagingHooks* hooks) {
  check_range(dst_offset, bytes, dst.size, "upload");
  if (bytes == 0) return;

  const VkDeviceSize slot_bytes = ring.slot_bytes;
  const VkDeviceSize chunk_count = (bytes + slot_bytes - 1) / slot_bytes;
  for (VkDeviceSize i = 0; i < chunk_count; ++i) {
    const size_t s = static_cast<size_t>(i % kSlotCount);
    StagingSlot& slot = ring.slots[s];
    const VkDeviceSize offset = i * slot_bytes;
    const VkDeviceSize chunk = std::min(slot_bytes, bytes - offset);

    if (slot.pending) {
      wait_slot(ring, s, hooks);
      slot.pending = false;
    }
    std::memcpy(slot.buffer.mapped, static_cast<const uint8_t*>(src) + offset,
                static_cast<size_t>(chunk));
    record_copy(slot, s, hooks, slot.buffer.buffer, 0, dst.buffer, dst.offset + dst_offset + offset, chunk);
    slot.last_value = submit_signal(ring, slot.cmd);
    slot.pending = true;
  }
  for (size_t s = 0; s < ring.slots.size(); ++s) {
    StagingSlot& slot = ring.slots[s];
    if (slot.pending) {
      wait_slot(ring, s, hooks);
      // Done: a later call must not wait for (and count) this copy again.
      slot.pending = false;
    }
  }
}

void staging_ring_download(StagingRing& ring, const Buffer& src, void* dst, VkDeviceSize bytes,
                           VkDeviceSize src_offset, const StagingHooks* hooks) {
  check_range(src_offset, bytes, src.size, "download");
  if (bytes == 0) return;

  const VkDeviceSize slot_bytes = ring.slot_bytes;
  const VkDeviceSize chunk_count = (bytes + slot_bytes - 1) / slot_bytes;

  auto drain = [&](VkDeviceSize chunk_index) {
    const size_t s = static_cast<size_t>(chunk_index % kSlotCount);
    StagingSlot& slot = ring.slots[s];
    wait_slot(ring, s, hooks);
    const VkDeviceSize offset = chunk_index * slot_bytes;
    const VkDeviceSize chunk = std::min(slot_bytes, bytes - offset);
    std::memcpy(static_cast<uint8_t*>(dst) + offset, slot.buffer.mapped,
                static_cast<size_t>(chunk));
    slot.pending = false;
  };

  for (VkDeviceSize i = 0; i < chunk_count; ++i) {
    const size_t s = static_cast<size_t>(i % kSlotCount);
    StagingSlot& slot = ring.slots[s];
    const VkDeviceSize offset = i * slot_bytes;
    const VkDeviceSize chunk = std::min(slot_bytes, bytes - offset);

    if (i >= kSlotCount) {
      // Reusing this slot: first drain the chunk submitted kSlotCount iterations ago
      // (its copy may already be done while more recent copies are in flight).
      drain(i - kSlotCount);
    }
    record_copy(slot, s, hooks, src.buffer, src.offset + src_offset + offset, slot.buffer.buffer, 0, chunk);
    slot.last_value = submit_signal(ring, slot.cmd);
    slot.pending = true;
  }
  for (VkDeviceSize i = chunk_count > kSlotCount ? chunk_count - kSlotCount : 0; i < chunk_count;
       ++i) {
    drain(i);
  }
}

}  // namespace vbr
