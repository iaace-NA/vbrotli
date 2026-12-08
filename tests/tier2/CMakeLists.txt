# tests/tier2 — Milestone 2 Tier-2 decoder: Pass 1 token parser (parse_tokens.comp) + Pass 2
# materializer (vbr_materialize), host class vbr::Tier2Decoder built here as vbr_tier2.
if(NOT TARGET vbr_materialize OR NOT TARGET gpu_tables OR NOT TARGET vbr_corpus)
  message(WARNING "tests/tier2: vbr_materialize / gpu_tables / vbr_corpus missing; skipping")
  return()
endif()

vbr_add_shaders(TARGET tier2_shaders SOURCES
  ${PROJECT_SOURCE_DIR}/src/shaders/decompress/parse_tokens.comp)

add_library(vbr_tier2 STATIC ${PROJECT_SOURCE_DIR}/src/host/tier2_decoder.cpp)
target_include_directories(vbr_tier2 PUBLIC ${PROJECT_SOURCE_DIR}/src/host
                                            ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_tier2 PUBLIC vbr_materialize vbr_host vbr_common)
add_dependencies(vbr_tier2 tier2_shaders vbr_decode_shaders)
target_compile_options(vbr_tier2 PRIVATE -Wall -Wextra)

add_executable(test_tier2 test_tier2.cpp)
target_link_libraries(test_tier2 PRIVATE vbr_tier2 vbr_corpus vbr_refdec gpu_tables)
target_include_directories(test_tier2 PRIVATE ${PROJECT_SOURCE_DIR}/tests/gpu)
target_compile_definitions(test_tier2 PRIVATE
  VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}"
  VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_tier2 PRIVATE -Wall -Wextra)
add_test(NAME tier2 COMMAND test_tier2)
set_tests_properties(tier2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
