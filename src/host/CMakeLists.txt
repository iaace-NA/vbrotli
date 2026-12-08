# vbrotli host runtime: headless Vulkan 1.3 compute context (volk + VMA).
add_library(vbr_host STATIC
  vk_context.cpp
  vk_util.cpp
  staging_ring.cpp
  vma_impl.cpp
  batch_decoder.cpp)

target_include_directories(vbr_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# batch_decoder.cpp includes vbr_decode_abi.h from src/common.
target_include_directories(vbr_host PRIVATE ${PROJECT_SOURCE_DIR}/src/common)

target_link_libraries(vbr_host PUBLIC
  volk::volk
  GPUOpen::VulkanMemoryAllocator)

target_compile_definitions(vbr_host PUBLIC
  VMA_STATIC_VULKAN_FUNCTIONS=0
  VMA_DYNAMIC_VULKAN_FUNCTIONS=1
  VBR_SHADER_DIR="${VBR_SHADER_OUT_DIR}")

target_compile_options(vbr_host PRIVATE -Wall -Wextra)

# Silence third-party (VMA) warnings in the VMA implementation TU only.
set_source_files_properties(vma_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")