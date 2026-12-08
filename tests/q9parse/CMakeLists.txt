# tests/q9parse — Milestone 3 stage 3: q9 parallel lazy parser on the GPU
# (MatchCandidate[] -> BrotliToken[] + LiteralBuf), built ahead of its milestone and
# self-contained:
#   vbr_q9parse     static lib: vbr::Q9Parser (host side of src/shaders/compress/q9_*.comp)
#   q9parse_ref     static lib: CPU reference, token expander, contract check, cost models
#   test_q9parse    GPU == CPU, round trip, CmdEncoder acceptance, statistics, benchmark
foreach(_t vbr_host vbr_materialize vbr_matchfind vbr_dictmatch vbr_cmdenc cmdenc_ref)
  if(NOT TARGET ${_t})
    message(WARNING "tests/q9parse: ${_t} missing; skipping")
    return()
  endif()
endforeach()

set(_c ${PROJECT_SOURCE_DIR}/src/shaders/compress)
vbr_add_shaders(TARGET q9parse_shaders SOURCES
  ${_c}/q9_score.comp
  ${_c}/q9_take.comp
  ${_c}/q9_tile.comp
  ${_c}/q9_link.comp
  ${_c}/q9_walk.comp
  ${_c}/q9_flags.comp
  ${_c}/q9_tokpos.comp
  ${_c}/q9_slotinfo.comp
  ${_c}/q9_emit.comp
  ${_c}/q9_litcopy.comp)

add_library(vbr_q9parse STATIC q9_parser.cpp)
target_include_directories(vbr_q9parse PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vbr_q9parse PUBLIC vbr_materialize vbr_host vbr_common)
add_dependencies(vbr_q9parse q9parse_shaders)
target_compile_options(vbr_q9parse PRIVATE -Wall -Wextra)

add_library(q9parse_ref STATIC q9parse_ref.cpp)
target_include_directories(q9parse_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(q9parse_ref PUBLIC vbr_common vbr_brotli)
target_compile_options(q9parse_ref PRIVATE -Wall -Wextra)

add_executable(test_q9parse test_q9parse.cpp)
target_link_libraries(test_q9parse PRIVATE vbr_q9parse q9parse_ref vbr_matchfind vbr_dictmatch
  vbr_cmdenc cmdenc_ref)
target_include_directories(test_q9parse PRIVATE ${PROJECT_SOURCE_DIR}/tests/match)
target_compile_definitions(test_q9parse PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_q9parse PRIVATE -Wall -Wextra)
# Default ctest run: Silesia capped at 4 MiB per file, 16 MiB benchmark (run the binary
# directly for the 64 MiB default and full Silesia files).
add_test(NAME q9parse COMMAND test_q9parse --silesia-cap 4194304 --size 16777216 --iters 3)
set_tests_properties(q9parse PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
