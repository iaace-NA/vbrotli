// Compilation unit for the VulkanMemoryAllocator implementation.
// Included exactly once, after <volk.h>, so VMA binds to volk's dynamic function pointers.
//
// VMA is third-party code: its warnings are silenced for this translation unit only,
// via set_source_files_properties(vma_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
// in CMakeLists.txt (see src/host/CMakeLists.txt).
#include <volk.h>

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>