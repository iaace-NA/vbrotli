# GPU block splitting + histogram clustering (PLAN.md §5 stage 4, Milestone 5).
if(NOT TARGET vbr_host)
  return()
endif()

vbr_add_shaders(TARGET vbr_blocksplit_shaders SOURCES
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_hist.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_pairs.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_select.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_merge.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_labels.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_cpairs.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_cselect.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_ccompact.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_final.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_dpinit.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_dp.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_dpclust.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/block_split_dpfinal.comp)

add_library(vbr_blocksplit STATIC ${PROJECT_SOURCE_DIR}/src/host/block_splitter.cpp)
target_include_directories(vbr_blocksplit PUBLIC
  ${PROJECT_SOURCE_DIR}/src/host
  ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_blocksplit PUBLIC vbr_host)
target_compile_options(vbr_blocksplit PRIVATE -Wall -Wextra)
add_dependencies(vbr_blocksplit vbr_blocksplit_shaders)

add_executable(test_block_split test_block_split.cpp)
target_link_libraries(test_block_split PRIVATE vbr_blocksplit)
target_compile_options(test_block_split PRIVATE -Wall -Wextra)
target_compile_definitions(test_block_split PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
add_test(NAME block_split COMMAND test_block_split)
set_tests_properties(block_split PROPERTIES SKIP_RETURN_CODE 77)
