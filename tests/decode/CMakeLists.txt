# Milestone 1, phase B: differential decode corpus + GPU batch-decoder plumbing.
#
# vbr_corpus: deterministic random corpus + official libbrotli test vectors
#             (links the libbrotli oracle; every case round-trips at generation),
#             plus crafted.cpp: hand-built adversarial streams (maximal IMTF context maps,
#             the most expensive meta-block header, Tier-2 copy chains).
# decode_stub.comp: stub "decoder" implementing the real parse_subgroup ABI
#             (push constants, job/result layout, persistent-worker loop) that
#             copies stored bytes — used by test_batch_plumbing to exercise
#             vbr::BatchDecoder without the real bitstream parser.

add_library(vbr_corpus STATIC corpus.cpp crafted.cpp)
target_include_directories(vbr_corpus PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vbr_corpus PUBLIC vbr_oracle)
target_compile_options(vbr_corpus PRIVATE -Wall -Wextra)

vbr_add_shaders(TARGET vbr_decode_stub_shaders SOURCES shaders/decode_stub.comp)

add_executable(test_batch_plumbing test_batch_plumbing.cpp)
target_link_libraries(test_batch_plumbing PRIVATE vbr_host)
# batch_decoder.h includes vbr_decode_abi.h from src/common (PRIVATE to vbr_host).
target_include_directories(test_batch_plumbing PRIVATE ${PROJECT_SOURCE_DIR}/src/common)
# vbr_decode_stub_shaders is a UTILITY target: order the generated SPIR-V explicitly.
add_dependencies(test_batch_plumbing vbr_decode_stub_shaders)
target_compile_options(test_batch_plumbing PRIVATE -Wall -Wextra)
add_test(NAME batch_plumbing COMMAND test_batch_plumbing)
set_tests_properties(batch_plumbing PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)

add_executable(test_corpus test_corpus.cpp)
target_link_libraries(test_corpus PRIVATE vbr_corpus)
target_compile_definitions(test_corpus PRIVATE VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}")
target_compile_options(test_corpus PRIVATE -Wall -Wextra)
add_test(NAME corpus COMMAND test_corpus)
set_tests_properties(corpus PROPERTIES TIMEOUT 3600)
# Milestone 1 gate: GPU batch decoder (src/shaders/decompress/parse_subgroup.comp) vs the
# original bytes, the libbrotli oracle and the CPU reference decoder (src/refdec).
if(TARGET gpu_tables)
  add_executable(test_gpu_decode test_gpu_decode.cpp)
  target_link_libraries(test_gpu_decode PRIVATE vbr_host vbr_corpus vbr_refdec gpu_tables)
  target_include_directories(test_gpu_decode PRIVATE ${PROJECT_SOURCE_DIR}/src/common
                                                     ${PROJECT_SOURCE_DIR}/tests/gpu)
  target_compile_definitions(test_gpu_decode PRIVATE
    VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}"
    VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
  add_dependencies(test_gpu_decode vbr_decode_shaders)
  target_compile_options(test_gpu_decode PRIVATE -Wall -Wextra)
  add_test(NAME gpu_decode COMMAND test_gpu_decode)
  set_tests_properties(gpu_decode PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
