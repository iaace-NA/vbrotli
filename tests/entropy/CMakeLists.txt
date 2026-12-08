# PLAN.md §5 stage 5 / Milestone 3 (built ahead): GPU entropy back end.
#
# vbr_entropy: host driver (src/host/entropy_gpu.cpp) for huffman_build.comp and the bitpack
#              kernels. Built here until it moves into vbr_host.
# test_huffman_build: optimality (cost == exact CPU package-merge), Kraft equality, length limit
#              and canonical codes == libbrotli BrotliConvertBitDepthsToSymbols.
# test_bitpack: byte-identical to a sequential LSB-first bit writer (initial bit offset, 64-bit
#              offsets) + throughput benchmark.

vbr_add_shaders(TARGET vbr_entropy_shaders
  SOURCES
    ${PROJECT_SOURCE_DIR}/src/shaders/compress/huffman_build.comp
    ${PROJECT_SOURCE_DIR}/src/shaders/compress/bitpack_reduce.comp
    ${PROJECT_SOURCE_DIR}/src/shaders/compress/bitpack_scan.comp
    ${PROJECT_SOURCE_DIR}/src/shaders/compress/bitpack.comp)

add_library(vbr_entropy STATIC ${PROJECT_SOURCE_DIR}/src/host/entropy_gpu.cpp)
target_include_directories(vbr_entropy PUBLIC
  ${PROJECT_SOURCE_DIR}/src/common
  ${PROJECT_SOURCE_DIR}/src/host)
target_link_libraries(vbr_entropy PUBLIC vbr_host vbr_common)
add_dependencies(vbr_entropy vbr_entropy_shaders)
target_compile_options(vbr_entropy PRIVATE -Wall -Wextra)

add_executable(test_huffman_build test_huffman_build.cpp)
target_link_libraries(test_huffman_build PRIVATE vbr_entropy vbr_brotli)
target_compile_options(test_huffman_build PRIVATE -Wall -Wextra)
add_test(NAME huffman_build COMMAND test_huffman_build)
set_tests_properties(huffman_build PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)

add_executable(test_bitpack test_bitpack.cpp)
target_link_libraries(test_bitpack PRIVATE vbr_entropy)
target_compile_options(test_bitpack PRIVATE -Wall -Wextra)
add_test(NAME bitpack COMMAND test_bitpack)
set_tests_properties(bitpack PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
