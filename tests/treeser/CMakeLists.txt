# PLAN.md §5 stage 5 / Milestone 3 (built ahead): RFC 7932 prefix-code serializer.
#
# treeser_shaders: tree_serialize.comp (one workgroup per prefix code).
# vbr_treeser:     host driver (TreeSerializerGpu); moves to vbr_host with the compressor.
# treeser_ref:     CPU oracle (libbrotli BrotliStoreHuffmanTree + ported simple-code path), LSB-first
#                  bit writer, independent RFC 7932 §3.4/§3.5 reader, test-case generators.
# test_treeser:    GPU entries packed == libbrotli bits (byte-identical), decode round trip,
#                  overflow / error handling, BitPackerGpu end to end, huffman_build.comp -> serializer
#                  chain, throughput benchmark.

vbr_add_shaders(TARGET treeser_shaders
  SOURCES ${PROJECT_SOURCE_DIR}/src/shaders/compress/tree_serialize.comp)

add_library(vbr_treeser STATIC treeser_gpu.cpp)
target_include_directories(vbr_treeser PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_treeser PUBLIC vbr_host)
add_dependencies(vbr_treeser treeser_shaders)
target_compile_options(vbr_treeser PRIVATE -Wall -Wextra)

add_library(treeser_ref STATIC treeser_ref.cpp)
target_include_directories(treeser_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(treeser_ref PUBLIC vbr_brotli)
target_compile_options(treeser_ref PRIVATE -Wall -Wextra)

add_executable(test_treeser test_treeser.cpp)
target_link_libraries(test_treeser PRIVATE vbr_treeser treeser_ref vbr_entropy)
target_compile_options(test_treeser PRIVATE -Wall -Wextra)
add_test(NAME treeser COMMAND test_treeser)
set_tests_properties(treeser PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
