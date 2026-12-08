# tests/cmdenc — Milestone 3 command encoder (BrotliToken[] -> RFC 7932 insert-and-copy /
# distance symbols), built ahead of its milestone and self-contained:
#   vbr_cmdenc       static lib: vbr::CmdEncoder (host side of cmd_encode.comp)
#   cmdenc_ref       static lib: CPU reference, libbrotli oracle, semantic check, generators
#   test_cmdenc      GPU == CPU == libbrotli, semantic round trip, benchmark
if(NOT TARGET vbr_host OR NOT TARGET vbr_materialize)
  message(WARNING "tests/cmdenc: vbr_host / vbr_materialize (GpuScan) missing; skipping")
  return()
endif()

vbr_add_shaders(TARGET cmdenc_shaders SOURCES
  ${PROJECT_SOURCE_DIR}/src/shaders/compress/cmd_encode.comp)

add_library(vbr_cmdenc STATIC cmd_encoder.cpp)
target_include_directories(vbr_cmdenc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vbr_cmdenc PUBLIC vbr_materialize vbr_host vbr_common)
add_dependencies(vbr_cmdenc cmdenc_shaders)
target_compile_options(vbr_cmdenc PRIVATE -Wall -Wextra)

add_library(cmdenc_ref STATIC cmdenc_ref.cpp cmdenc_gen.cpp brotli_cmd_oracle.c)
target_include_directories(cmdenc_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cmdenc_ref PUBLIC vbr_common vbr_brotli)
target_compile_options(cmdenc_ref PRIVATE -Wall -Wextra)

add_executable(test_cmdenc test_cmdenc.cpp)
target_link_libraries(test_cmdenc PRIVATE vbr_cmdenc cmdenc_ref)
target_compile_options(test_cmdenc PRIVATE -Wall -Wextra)
# Default ctest run: 100k tokens per random case, 4M-token benchmark x 5.
add_test(NAME cmdenc COMMAND test_cmdenc --count 100000 --bench 4194304 --iters 5)
set_tests_properties(cmdenc PROPERTIES SKIP_RETURN_CODE 77)
