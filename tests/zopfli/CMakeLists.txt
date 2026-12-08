# tests/zopfli — PLAN.md §5 stage 3, q10/q11 GPU optimal parse ("Zopfli" shortest path,
# single-file tiled mode), built ahead of Milestone 4 and self-contained:
#   vbr_zopfli   static lib: vbr::ZopfliParser (host side of zopfli_*.comp)
#   zopfli_ref   static lib: CPU reference, greedy baseline, expansion, bit estimate
#   test_zopfli  GPU == CPU per stage, expansion, CmdEncoder acceptance, Silesia bits, benchmark
foreach(_dep vbr_host vbr_materialize vbr_matchfind vbr_dictmatch vbr_cmdenc cmdenc_ref)
  if(NOT TARGET ${_dep})
    message(WARNING "tests/zopfli: ${_dep} missing; skipping")
    return()
  endif()
endforeach()

set(_cmp ${PROJECT_SOURCE_DIR}/src/shaders/compress)
vbr_add_shaders(TARGET zopfli_shaders SOURCES
  ${_cmp}/zopfli_dp.comp
  ${_cmp}/zopfli_dp_i64.comp
  ${_cmp}/zopfli_seam.comp
  ${_cmp}/zopfli_final.comp
  ${_cmp}/zopfli_tokpos.comp
  ${_cmp}/zopfli_emit.comp
  ${_cmp}/zopfli_litcopy.comp
  ${_cmp}/zopfli_costs.comp)

add_library(vbr_zopfli STATIC zopfli_parser.cpp)
target_include_directories(vbr_zopfli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vbr_zopfli PUBLIC vbr_materialize vbr_host vbr_common)
add_dependencies(vbr_zopfli zopfli_shaders)
target_compile_options(vbr_zopfli PRIVATE -Wall -Wextra)

add_library(zopfli_ref STATIC zopfli_ref.cpp)
target_include_directories(zopfli_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(zopfli_ref PUBLIC vbr_common vbr_brotli)
target_compile_options(zopfli_ref PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
add_executable(test_zopfli test_zopfli.cpp)
target_link_libraries(test_zopfli PRIVATE vbr_zopfli zopfli_ref vbr_matchfind vbr_dictmatch
                      vbr_cmdenc cmdenc_ref Threads::Threads)
target_include_directories(test_zopfli PRIVATE ${PROJECT_SOURCE_DIR}/tests/materialize)
target_compile_definitions(test_zopfli PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_zopfli PRIVATE -Wall -Wextra)
# Default ctest run: synthetic cases + Silesia capped at 4 MiB per file, 16 MiB benchmark.
add_test(NAME zopfli COMMAND test_zopfli --silesia-cap 4194304 --bench 16 --iters 2)
set_tests_properties(zopfli PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
