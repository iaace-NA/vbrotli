add_executable(test_static_tables test_static_tables.cpp)
target_link_libraries(test_static_tables PRIVATE vbr_common)
target_compile_options(test_static_tables PRIVATE -Wall -Wextra)
add_test(NAME static_tables COMMAND test_static_tables)

# The GPU test needs the host runtime (src/host), which is implemented in
# parallel; only build it once the vbr_host target exists.
if(TARGET vbr_host)
  add_library(gpu_tables STATIC gpu_tables.cpp)
  target_link_libraries(gpu_tables PUBLIC vbr_host vbr_common)
  target_compile_options(gpu_tables PRIVATE -Wall -Wextra)

  add_executable(test_gpu_transforms test_gpu_transforms.cpp)
  target_link_libraries(test_gpu_transforms PRIVATE vbr_common gpu_tables)
  # vbr_shaders is a UTILITY target (add_custom_target): it cannot be linked,
  # but the test depends on its generated outputs, so order it explicitly.
  add_dependencies(test_gpu_transforms vbr_shaders)
  target_compile_options(test_gpu_transforms PRIVATE -Wall -Wextra)

  add_test(NAME gpu_transforms COMMAND test_gpu_transforms)
  set_tests_properties(gpu_transforms PROPERTIES SKIP_RETURN_CODE 77)
endif()
