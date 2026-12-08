# tests/tier1 — Milestone 3 gate, Tier 1: block-parallel decode of indexed self-contained streams.
#   vbr_tier1    static lib: vbr::IndexedDecoder (src/host/indexed_decoder.cpp) over the M1 decoder
#                (parse_subgroup.comp, "indexed block jobs" in src/common/vbr_decode_abi.h)
#   test_tier1   GPU --self-contained compress (vbr::Compressor) -> Tier-1 decode, vs the original
#                bytes and libbrotli; speedup over whole-stream M1 decode; corrupt index / blocks
if(NOT TARGET vbr_compress OR NOT TARGET gpu_tables OR NOT TARGET vbr_oracle)
  message(WARNING "tests/tier1: vbr_compress / gpu_tables / vbr_oracle missing; skipping")
  return()
endif()

add_library(vbr_tier1 STATIC ${PROJECT_SOURCE_DIR}/src/host/indexed_decoder.cpp)
target_include_directories(vbr_tier1 PUBLIC ${PROJECT_SOURCE_DIR}/src/host
                                            ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_tier1 PUBLIC vbr_host vbr_common)
add_dependencies(vbr_tier1 vbr_decode_shaders)
target_compile_options(vbr_tier1 PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
add_executable(test_tier1 test_tier1.cpp)
target_link_libraries(test_tier1 PRIVATE vbr_tier1 vbr_compress vbr_oracle gpu_tables
                                         Threads::Threads)
target_include_directories(test_tier1 PRIVATE ${PROJECT_SOURCE_DIR}/tests/gpu)
target_compile_definitions(test_tier1 PRIVATE
  VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}"
  VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_tier1 PRIVATE -Wall -Wextra)
add_test(NAME tier1 COMMAND test_tier1)
set_tests_properties(tier1 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
