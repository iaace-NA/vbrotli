# Differential oracle around Google libbrotli (see PLAN.md §0).
find_package(Threads REQUIRED)

add_library(vbr_oracle STATIC brotli_oracle.cpp)
target_include_directories(vbr_oracle PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vbr_oracle PUBLIC vbr_brotli)

add_executable(test_oracle_unit test_oracle_unit.cpp)
target_link_libraries(test_oracle_unit PRIVATE vbr_oracle Threads::Threads)

add_executable(test_oracle_silesia test_oracle_silesia.cpp)
target_link_libraries(test_oracle_silesia PRIVATE vbr_oracle Threads::Threads)
target_compile_definitions(test_oracle_silesia PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")

if(NOT MSVC)
  foreach(tgt vbr_oracle test_oracle_unit test_oracle_silesia)
    target_compile_options(${tgt} PRIVATE -Wall -Wextra)
  endforeach()
endif()

add_test(NAME oracle_unit COMMAND test_oracle_unit)
add_test(NAME oracle_silesia COMMAND test_oracle_silesia)
set_tests_properties(oracle_silesia PROPERTIES
  SKIP_RETURN_CODE 77
  TIMEOUT 3600
  LABELS slow)
