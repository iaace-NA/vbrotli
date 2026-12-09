# vbrotli command-line tool: decompression on the Milestone 1 GPU batch decoder, compression on
# the Milestone 3 GPU compressor (vbr_compress, defined in tests/compress).
# Only built when the GPU table helper (tests/gpu) and the host runtime exist.
include(GNUInstallDirs)
if(TARGET gpu_tables)
  add_executable(vbrotli vbrotli_cli.cpp)
  target_link_libraries(vbrotli PRIVATE vbr_host vbr_common vbr_oracle gpu_tables vbr_compress)
  # batch_decoder.h includes vbr_decode_abi.h (src/common); gpu_tables.h lives in tests/gpu.
  target_include_directories(vbrotli PRIVATE ${PROJECT_SOURCE_DIR}/src/common
                                             ${PROJECT_SOURCE_DIR}/tests/gpu)
  # vbr_decode_shaders is a UTILITY target: order the generated SPIR-V explicitly.
  add_dependencies(vbrotli vbr_decode_shaders)
  target_compile_options(vbrotli PRIVATE -Wall -Wextra)
  install(TARGETS vbrotli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT runtime)

  # Hidden selftest: compresses every file of the official libbrotli testdata with
  # libbrotli at a random quality, decodes it through the GPU batch decoder and
  # compares. 77 (skip) when no Vulkan device is usable.
  add_test(NAME cli_selftest COMMAND vbrotli --selftest ${VBR_BROTLI_TESTDATA_DIR})
  set_tests_properties(cli_selftest PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()