add_library(vbr_common STATIC rfc7932_tables.cpp rfc7932_consts.cpp)
target_include_directories(vbr_common PUBLIC ${PROJECT_SOURCE_DIR}/src/common)
target_link_libraries(vbr_common PUBLIC vbr_brotli)
target_compile_options(vbr_common PRIVATE -Wall -Wextra)
