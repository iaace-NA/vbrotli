cmake_minimum_required(VERSION 3.24)
project(vbrotli LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

option(VBR_ASAN "Build with AddressSanitizer + UBSan" OFF)
if(VBR_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(Vulkan 1.3 REQUIRED)   # headers only; the loader is resolved at runtime by volk
find_program(GLSLC glslc REQUIRED)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# --- libbrotli (oracle), static so internal common symbols are linkable ------------------------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BROTLI_DISABLE_TESTS ON CACHE BOOL "" FORCE)
set(BROTLI_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(brotli
  GIT_REPOSITORY https://github.com/google/brotli.git
  GIT_TAG        v1.2.1
  GIT_SHALLOW    TRUE)

# --- volk (Vulkan meta-loader) -----------------------------------------------------------------
set(VOLK_PULL_IN_VULKAN ON CACHE BOOL "" FORCE)
FetchContent_Declare(volk
  GIT_REPOSITORY https://github.com/zeux/volk.git
  GIT_TAG        vulkan-sdk-1.4.341.0
  GIT_SHALLOW    TRUE)

# --- VMA (header-only; implementation compiled in src/host/vma_impl.cpp) -----------------------
FetchContent_Declare(vma
  GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
  GIT_TAG        v3.3.0
  GIT_SHALLOW    TRUE)

FetchContent_MakeAvailable(brotli volk vma)

# Internal brotli headers (c/common/transform.h, dictionary.h) for the oracle / tables.
add_library(vbr_brotli INTERFACE)
target_link_libraries(vbr_brotli INTERFACE brotlienc brotlidec brotlicommon)
target_include_directories(vbr_brotli INTERFACE
  ${brotli_SOURCE_DIR}/c/include
  ${brotli_SOURCE_DIR}/c)

set(VBR_BROTLI_TESTDATA_DIR "${brotli_SOURCE_DIR}/tests/testdata" CACHE PATH "libbrotli official test vectors")
set(VBR_SILESIA_DIR "${PROJECT_SOURCE_DIR}/tests/vectors/silesia" CACHE PATH "Unpacked Silesia corpus")
set(VBR_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")

enable_testing()

include(cmake/VbrShaders.cmake OPTIONAL)   # defines vbr_add_shaders(); owned by the shaders work

add_subdirectory(src/host)
add_subdirectory(src/common)
add_subdirectory(src/shaders)
add_subdirectory(src/refdec)
add_subdirectory(tests/host)
add_subdirectory(tests/oracle)
add_subdirectory(tests/gpu)
add_subdirectory(tests/refdec)
add_subdirectory(tests/decode)
add_subdirectory(tests/materialize)
add_subdirectory(tests/entropy)
add_subdirectory(tests/match)
add_subdirectory(tests/dictmatch)
add_subdirectory(tests/blocksplit)
add_subdirectory(tests/treeser)
add_subdirectory(tests/cmdenc)
add_subdirectory(tests/q9parse)
add_subdirectory(tests/tier2)
add_subdirectory(tools)
add_subdirectory(tests/compress)
add_subdirectory(tests/zopfli)
add_subdirectory(tests/tier1)
add_subdirectory(tests/bench)
add_subdirectory(tests/spike)
