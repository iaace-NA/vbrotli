# tests/spike — Milestone 7 Phase 0 measurement spikes (not part of ctest).
#   wave_probe   multi-stream (W streams per submission, stage-major) q10 / q11 phase-A GPU time
#                per stage + per-stream device-memory breakdown (Compressor::memory_report)
if(NOT TARGET vbr_compress OR NOT TARGET vbr_zopfli)
  message(WARNING "tests/spike: vbr_compress / vbr_zopfli missing; skipping")
  return()
endif()

add_executable(wave_probe wave_probe.cpp)
target_link_libraries(wave_probe PRIVATE vbr_compress)
add_dependencies(wave_probe compress_shaders)
target_compile_options(wave_probe PRIVATE -Wall -Wextra)
