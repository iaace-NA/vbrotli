# vbr_add_shaders(TARGET <name> SOURCES <files...>)
#
# Compiles each .comp source with glslc into ${VBR_SHADER_OUT_DIR}/<basename>.spv
# (one add_custom_command per source, -MD -MF depfile for header tracking), then
# defines <name> as an ALL target depending on all SPIR-V outputs.

function(vbr_add_shaders)
  cmake_parse_arguments(VBR_SHADERS "" "TARGET" "SOURCES" ${ARGN})

  if(VBR_SHADERS_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "vbr_add_shaders: unknown arguments: ${VBR_SHADERS_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT VBR_SHADERS_TARGET OR NOT VBR_SHADERS_SOURCES)
    message(FATAL_ERROR "vbr_add_shaders: TARGET and SOURCES are required")
  endif()

  file(MAKE_DIRECTORY "${VBR_SHADER_OUT_DIR}")

  set(_spvs)
  foreach(_src IN LISTS VBR_SHADERS_SOURCES)
    get_filename_component(_abs_src "${_src}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_filename_component(_name "${_abs_src}" NAME_WE)
    set(_spv "${VBR_SHADER_OUT_DIR}/${_name}.spv")
    set(_dep "${_spv}.d")
    add_custom_command(
      OUTPUT "${_spv}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${VBR_SHADER_OUT_DIR}"
      COMMAND "${GLSLC}" --target-env=vulkan1.3 -O
              -I "${PROJECT_SOURCE_DIR}/src/shaders/common"
              -I "${PROJECT_SOURCE_DIR}/src/common"
              -MD -MF "${_dep}"
              -o "${_spv}" "${_abs_src}"
      DEPENDS "${_abs_src}"
      DEPFILE "${_dep}"
      COMMENT "glslc ${_name} -> ${_spv}")
    list(APPEND _spvs "${_spv}")
  endforeach()

  add_custom_target(${VBR_SHADERS_TARGET} ALL DEPENDS ${_spvs})
endfunction()
