# tests/bench — bench_compress: the headline compression table (vbrotli GPU q9/q10/q11 vs
# libbrotli: sizes, % of libbrotli, CPU / GPU MB/s, per-stage GPU time) over Silesia + web corpus,
# with libbrotli and Tier-2 GPU decode verification. See bench_compress.cpp for options.
foreach(_t vbr_compress vbr_tier2 vbr_oracle gpu_tables)
  if(NOT TARGET ${_t})
    message(WARNING "tests/bench: ${_t} missing; skipping")
    return()
  endif()
endforeach()

set(VBR_WEB_DIR "${PROJECT_SOURCE_DIR}/tests/vectors/web" CACHE PATH "Web corpus (html/js/css, recursive)")

find_package(Threads REQUIRED)
add_executable(bench_compress bench_compress.cpp)
target_link_libraries(bench_compress PRIVATE vbr_compress vbr_tier2 vbr_oracle gpu_tables
                                             Threads::Threads)
target_include_directories(bench_compress PRIVATE ${PROJECT_SOURCE_DIR}/tests/gpu)
target_compile_definitions(bench_compress PRIVATE
  VBR_SILESIA_DIR="${VBR_SILESIA_DIR}"
  VBR_WEB_DIR="${VBR_WEB_DIR}")
add_dependencies(bench_compress vbr_decode_shaders)
target_compile_options(bench_compress PRIVATE -Wall -Wextra)

# Smoke test of the tool itself: synthetic inputs only (incl. a packed-JSON stream; the escaper
# self-test runs on every invocation), q9, validation on.
add_test(NAME bench_smoke COMMAND bench_compress --quality 9 --no-silesia --no-web --no-match --no-batch --synthetic
                                  --threads 2 --validation)
set_tests_properties(bench_smoke PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
