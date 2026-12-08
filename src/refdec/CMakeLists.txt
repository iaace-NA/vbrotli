# CPU reference decoder for RFC 7932 Brotli (Milestone 1, phase A).
add_library(vbr_refdec STATIC brotli_refdec.cpp)
target_include_directories(vbr_refdec PUBLIC ${PROJECT_SOURCE_DIR}/src/refdec)
target_link_libraries(vbr_refdec PUBLIC vbr_common)
target_compile_options(vbr_refdec PRIVATE -Wall -Wextra)