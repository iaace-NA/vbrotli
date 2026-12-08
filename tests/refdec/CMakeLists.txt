# Milestone 1 tests: RFC 7932 constant LUT cross-check + reference decoder
# differential tests (libbrotli oracle is ground truth).
add_executable(test_prefix_lut test_prefix_lut.cpp)
target_link_libraries(test_prefix_lut PRIVATE vbr_common)
target_compile_options(test_prefix_lut PRIVATE -Wall -Wextra)
add_test(NAME refdec_prefix_lut COMMAND test_prefix_lut)

find_package(Threads REQUIRED)
add_executable(test_refdec test_refdec.cpp)
target_link_libraries(test_refdec PRIVATE vbr_refdec vbr_oracle Threads::Threads)
target_compile_definitions(test_refdec PRIVATE
  VBR_BROTLI_TESTDATA_DIR="${VBR_BROTLI_TESTDATA_DIR}")
target_compile_options(test_refdec PRIVATE -Wall -Wextra)
add_test(NAME refdec COMMAND test_refdec)
set_tests_properties(refdec PROPERTIES TIMEOUT 7200)

# libbrotli -q{1,5,9,11} streams of every Silesia file; skipped (77) when the corpus is absent.
add_test(NAME refdec_silesia COMMAND test_refdec --silesia ${VBR_SILESIA_DIR})
set_tests_properties(refdec_silesia PROPERTIES TIMEOUT 7200 SKIP_RETURN_CODE 77)
