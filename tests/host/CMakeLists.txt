# vbrotli host smoke test. Compiles its own shader with glslc (no reliance on other CMake files).
add_executable(test_host_smoke test_host_smoke.cpp)

target_link_libraries(test_host_smoke PRIVATE vbr_host)

target_compile_options(test_host_smoke PRIVATE -Wall -Wextra)

# --- add_one.comp -> ${VBR_SHADER_OUT_DIR}/add_one.spv ------------------------------------------
set(VBR_HOST_ADD_ONE_SPV "${VBR_SHADER_OUT_DIR}/add_one.spv")
add_custom_command(
  OUTPUT "${VBR_HOST_ADD_ONE_SPV}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${VBR_SHADER_OUT_DIR}"
  COMMAND "${GLSLC}" --target-env=vulkan1.3 -O -o "${VBR_HOST_ADD_ONE_SPV}"
          "${CMAKE_CURRENT_SOURCE_DIR}/shaders/add_one.comp"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/add_one.comp"
  COMMENT "Compiling tests/host/shaders/add_one.comp (GLSL 460 -> SPIR-V, vulkan1.3)")
add_custom_target(vbr_host_smoke_shaders DEPENDS "${VBR_HOST_ADD_ONE_SPV}")
add_dependencies(test_host_smoke vbr_host_smoke_shaders)

add_test(NAME host_smoke COMMAND test_host_smoke)
set_tests_properties(host_smoke PROPERTIES SKIP_RETURN_CODE 77)