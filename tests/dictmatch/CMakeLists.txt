# PLAN.md §5 stage 2 / Milestone 4: GPU static-dictionary matcher (dict_match.comp).
#
# vbr_dictmatch: host-side table builder (src/common/dict_hash.cpp) + GPU driver
#                (src/host/dict_matcher.cpp). Built here until they move into vbr_common /
#                vbr_host.
# test_dict_match: exactness test against a brute force over all 13,504 words x 121
#                transforms (BrotliTransformDictionaryWord), plus a throughput benchmark.
find_package(Threads REQUIRED)

vbr_add_shaders(TARGET vbr_dictmatch_shaders
  SOURCES ${PROJECT_SOURCE_DIR}/src/shaders/compress/dict_match.comp)

add_library(vbr_dictmatch STATIC
  ${PROJECT_SOURCE_DIR}/src/common/dict_hash.cpp
  ${PROJECT_SOURCE_DIR}/src/host/dict_matcher.cpp)
target_include_directories(vbr_dictmatch PUBLIC
  ${PROJECT_SOURCE_DIR}/src/common
  ${PROJECT_SOURCE_DIR}/src/host)
target_link_libraries(vbr_dictmatch PUBLIC vbr_host vbr_common)
add_dependencies(vbr_dictmatch vbr_dictmatch_shaders)
target_compile_options(vbr_dictmatch PRIVATE -Wall -Wextra)

add_executable(test_dict_match test_dict_match.cpp dm_reference.cpp dm_inputs.cpp)
target_link_libraries(test_dict_match PRIVATE vbr_dictmatch Threads::Threads)
target_compile_definitions(test_dict_match PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_dict_match PRIVATE -Wall -Wextra)
# CTest runs a modest benchmark size; run the binary directly for the 64 MiB default.
add_test(NAME dict_match COMMAND test_dict_match --size 8388608)
set_tests_properties(dict_match PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
