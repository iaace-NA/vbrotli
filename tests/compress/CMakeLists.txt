# tests/compress — Milestones 3 + 4 + 5: end-to-end GPU quality 9 / 10 / 11 compressor.
#   vbr_compress    static lib: vbr::Compressor (src/host/compressor.cpp) + m3_*.comp / m5_*.comp
#                   glue kernels (block splitting, context modeling, distance parameters);
#                   q10 / q11 parse with vbr_zopfli (tests/zopfli, linked by name: that directory
#                   is added after this one)
#   test_compress   gate: GPU compress -> libbrotli AND GPU batch decoder (M1) round trip,
#                   self-contained index check, ratio vs libbrotli q9, throughput
foreach(_t vbr_host vbr_matchfind vbr_dictmatch vbr_q9parse vbr_cmdenc vbr_entropy vbr_treeser
        vbr_materialize vbr_blocksplit)
  if(NOT TARGET ${_t})
    message(WARNING "tests/compress: ${_t} missing; skipping")
    return()
  endif()
endforeach()

set(_c ${PROJECT_SOURCE_DIR}/src/shaders/compress)
vbr_add_shaders(TARGET compress_shaders SOURCES
  ${_c}/m3_score.comp
  ${_c}/m3_tokfix.comp
  ${_c}/m3_blockfin.comp
  ${_c}/m3_layout.comp
  ${_c}/m3_concat.comp
  ${_c}/m5_prep.comp
  ${_c}/m5_lit.comp
  ${_c}/m5_dparam.comp
  ${_c}/m5_achoose.comp
  ${_c}/m5_drewrite.comp
  ${_c}/m5_ctxhist.comp
  ${_c}/m5_hist.comp
  ${_c}/m5_cmap.comp
  ${_c}/m5_header.comp
  ${_c}/m5_emit.comp
  ${_c}/m5_emit_lit.comp
  ${_c}/m5_rleopt.comp
  ${_c}/zp_lkeys.comp
  ${_c}/zp_lmatch.comp
  ${_c}/zp_merge.comp
  ${_c}/zp_tokhist.comp
  ${_c}/zp_calcosts.comp)

add_library(vbr_compress STATIC ${PROJECT_SOURCE_DIR}/src/host/compressor.cpp)
target_include_directories(vbr_compress PUBLIC ${PROJECT_SOURCE_DIR}/src/host
                                               ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_compress PUBLIC vbr_matchfind vbr_dictmatch vbr_q9parse vbr_cmdenc
  vbr_entropy vbr_treeser vbr_materialize vbr_blocksplit vbr_zopfli vbr_host vbr_common)
add_dependencies(vbr_compress compress_shaders)
target_compile_options(vbr_compress PRIVATE -Wall -Wextra)

if(TARGET gpu_tables AND TARGET vbr_oracle AND TARGET vbr_refdec)
  find_package(Threads REQUIRED)
  add_executable(test_compress test_compress.cpp)
  target_link_libraries(test_compress PRIVATE vbr_compress vbr_oracle vbr_refdec gpu_tables
                                              Threads::Threads)
  target_include_directories(test_compress PRIVATE ${PROJECT_SOURCE_DIR}/tests/gpu)
  target_compile_definitions(test_compress PRIVATE
    VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}"
    VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
  add_dependencies(test_compress vbr_decode_shaders)
  target_compile_options(test_compress PRIVATE -Wall -Wextra)
  add_test(NAME compress COMMAND test_compress)
  set_tests_properties(compress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200)
  add_test(NAME compress_q10 COMMAND test_compress --quick --quality 10)
  add_test(NAME compress_q11 COMMAND test_compress --quick --quality 11)
  set_tests_properties(compress_q10 compress_q11 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200)
endif()
