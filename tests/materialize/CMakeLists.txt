# tests/materialize — GPU exclusive prefix sum (vbr::GpuScan) + Milestone-2
# parallel LZ77/dictionary materializer (vbr::Materializer), built ahead of
# the M2 parser and self-contained.
#
# gpu_scan.cpp / materializer.cpp are built here as vbr_materialize until they
# move into vbr_host.
if(NOT TARGET vbr_host)
  message(WARNING "tests/materialize: vbr_host missing; skipping")
  return()
endif()

set(_dec ${PROJECT_SOURCE_DIR}/src/shaders/decompress)
vbr_add_shaders(TARGET materialize_shaders SOURCES
  ${_dec}/scan_lookback.comp
  ${_dec}/token_scan.comp
  ${_dec}/lz77_materialize_dict.comp
  ${_dec}/lz77_materialize_tile.comp)

add_library(vbr_materialize STATIC
  ${PROJECT_SOURCE_DIR}/src/host/gpu_scan.cpp
  ${PROJECT_SOURCE_DIR}/src/host/materializer.cpp)
target_include_directories(vbr_materialize PUBLIC ${PROJECT_SOURCE_DIR}/src/host)
target_link_libraries(vbr_materialize PUBLIC vbr_host vbr_common)
add_dependencies(vbr_materialize materialize_shaders)
target_compile_options(vbr_materialize PRIVATE -Wall -Wextra)

add_executable(test_scan test_scan.cpp)
target_link_libraries(test_scan PRIVATE vbr_materialize)
target_compile_options(test_scan PRIVATE -Wall -Wextra)
add_test(NAME scan COMMAND test_scan)
set_tests_properties(scan PROPERTIES SKIP_RETURN_CODE 77)

if(NOT TARGET gpu_tables)
  message(WARNING "tests/materialize: gpu_tables missing; test_materialize skipped")
  return()
endif()

add_library(materialize_gen STATIC token_gen.cpp)
target_link_libraries(materialize_gen PUBLIC vbr_common)
target_compile_options(materialize_gen PRIVATE -Wall -Wextra)

add_executable(test_materialize test_materialize.cpp)
target_link_libraries(test_materialize PRIVATE vbr_materialize gpu_tables materialize_gen)
target_include_directories(test_materialize PRIVATE ${PROJECT_SOURCE_DIR}/tests/gpu)
target_compile_definitions(test_materialize PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_materialize PRIVATE -Wall -Wextra)
# Default ctest run: 16 MiB big streams, 3 benchmark iterations, Silesia capped at
# 8 MiB per file (run the binary directly for the 64 MiB benchmark).
add_test(NAME materialize COMMAND test_materialize --size 16777216 --iters 3 --silesia-cap 8388608)
set_tests_properties(materialize PROPERTIES SKIP_RETURN_CODE 77)
