# PLAN.md §5 stage 1: GPU match finder (radix-sorted 4-byte bucket index) + reusable GPU radix sort.
#
# vbr_matchfind: src/host/match_finder.cpp (vbr::RadixSortGpu, vbr::MatchFinder), built here until
#                it moves into vbr_host.
# test_radix_sort: RadixSortGpu vs std::stable_sort, n up to 2^26, plus a sort benchmark.
# test_match_find: GPU candidates vs the CPU reference (identical), quality vs brute force,
#                  throughput on a 64 MiB input.
vbr_add_shaders(TARGET vbr_matchfind_shaders SOURCES
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/match_keys.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/radix_hist.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/radix_scan.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/radix_scatter.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/match_find_gather.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/match_find.comp
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/match_find_count.comp)

if(TARGET vbr_host)
  find_package(Threads REQUIRED)

  add_library(vbr_matchfind STATIC ${PROJECT_SOURCE_DIR}/src/host/match_finder.cpp)
  target_include_directories(vbr_matchfind PUBLIC ${PROJECT_SOURCE_DIR}/src/host)
  target_link_libraries(vbr_matchfind PUBLIC vbr_host vbr_common)
  add_dependencies(vbr_matchfind vbr_matchfind_shaders)
  target_compile_options(vbr_matchfind PRIVATE -Wall -Wextra)

  add_executable(test_radix_sort test_radix_sort.cpp)
  target_link_libraries(test_radix_sort PRIVATE vbr_matchfind)
  target_compile_options(test_radix_sort PRIVATE -Wall -Wextra)
  add_test(NAME radix_sort COMMAND test_radix_sort)
  set_tests_properties(radix_sort PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)

  add_executable(test_match_find test_match_find.cpp)
  target_link_libraries(test_match_find PRIVATE vbr_matchfind Threads::Threads)
  target_compile_definitions(test_match_find PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
  target_compile_options(test_match_find PRIVATE -Wall -Wextra)
  add_test(NAME match_find COMMAND test_match_find)
  set_tests_properties(match_find PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
