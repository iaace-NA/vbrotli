# tests/zopfli — PLAN.md §5 stage 3, q10/q11 GPU optimal parse ("Zopfli" shortest path,
# single-file tiled mode), built ahead of Milestone 4 and self-contained:
#   vbr_zopfli   static lib: vbr::ZopfliParser (host side of zopfli_*.comp)
#   zopfli_ref   static lib: CPU reference, greedy baseline, expansion, bit estimate
#   test_zopfli  GPU == CPU per stage, expansion, CmdEncoder acceptance, Silesia bits, benchmark
foreach(_dep vbr_host vbr_materialize vbr_matchfind vbr_dictmatch vbr_cmdenc cmdenc_ref)
  if(NOT TARGET ${_dep})
    message(WARNING "tests/zopfli: ${_dep} missing; skipping")
    return()
  endif()
endforeach()

set(_cmp ${PROJECT_SOURCE_DIR}/src/shaders/compress)
vbr_add_shaders(TARGET zopfli_shaders SOURCES
  ${_cmp}/zopfli_dp.comp
  ${_cmp}/zopfli_dp_i64.comp
  ${_cmp}/zopfli_seam.comp
  ${_cmp}/zopfli_final.comp
  ${_cmp}/zopfli_tokpos.comp
  ${_cmp}/zopfli_emit.comp
  ${_cmp}/zopfli_litcopy.comp
  ${_cmp}/zopfli_costs.comp)

# Diagnostic / ablation variants (vbr::ZopfliVariant; Milestone 7 Phase B). The production SPIR-V
# above is untouched: the variants only add -D definitions the sources guard with #ifndef / #ifdef.
#   geometry _t<T>_w<W> (W <= T, T + W <= 2176): zopfli_dp / seam / final / emit / litcopy + zp_tokhist
#   zopfli_dp_nc<N>: NCACHE = N edges per lane cached across phases A..C (default 2; 128 lanes
#     per node, so a node's first 128 * N edges)
#   zopfli_dp_dbg / _nc<N>_dbg: edge counters (vbr::ZopfliDpCounter)
#   zopfli_dp_lit + zp_ctxlit / zp_ctxcost: per-position (context-aware) literal cost oracle
# Every zopfli_dp<suffix> variant also exists as zopfli_dp_i64<suffix> (64-bit shared atomics;
# ZopfliParser picks it like the production zopfli_dp_i64.spv).
set(_zp_variant_spvs)
foreach(_geo "1024;128" "2048;64" "2048;32" "1920;256" "1792;384" "1536;640" "1024;1024")
  list(GET _geo 0 _t)
  list(GET _geo 1 _w)
  math(EXPR _d "${_t} + ${_w}")
  set(_defs -DVBR_ZP_TILE=${_t}u -DVBR_ZP_WARM=${_w}u -DVBR_ZP_DOMAIN=${_d}u)
  foreach(_s zopfli_dp zopfli_dp_i64 zopfli_seam zopfli_final zopfli_emit zopfli_litcopy zp_tokhist)
    vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_s}.comp
                           NAME ${_s}_t${_t}_w${_w} DEFINES ${_defs})
  endforeach()
endforeach()
foreach(_dp zopfli_dp zopfli_dp_i64)
  foreach(_nc 1 3 4 6 8)
    vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                           NAME ${_dp}_nc${_nc} DEFINES -DNCACHE=${_nc}u)
  endforeach()
  vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                         NAME ${_dp}_dbg DEFINES -DVBR_ZP_DBG)
  vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                         NAME ${_dp}_nc6_dbg DEFINES -DNCACHE=6u -DVBR_ZP_DBG)
  # literal-cost oracle (Compressor::Options::zopfli_litctx): per-position literal costs in the DP
  vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                         NAME ${_dp}_lit DEFINES -DVBR_ZP_LITPOS)
  # M7 Phase D Track 1 (ZopfliVariant::fast mask f: 1 NOSHORT, 2 NODIST, 4 SGPROBE, 8 UNI;
  # compiled: 1..7, 8, 9) and the
  # per-phase clock profile (ZopfliVariant::prof, -DVBR_ZP_PROF), of the production kernel too
  foreach(_f 0 1 2 3 4 5 6 7 8 9)
    set(_defs)
    math(EXPR _b "${_f} & 1")
    if(_b)
      list(APPEND _defs -DVBR_ZP_NOSHORT)
    endif()
    math(EXPR _b "${_f} & 2")
    if(_b)
      list(APPEND _defs -DVBR_ZP_NODIST)
    endif()
    math(EXPR _b "${_f} & 4")
    if(_b)
      list(APPEND _defs -DVBR_ZP_SGPROBE)
    endif()
    math(EXPR _b "${_f} & 8")
    if(_b)
      list(APPEND _defs -DVBR_ZP_UNI)
    endif()
    if(NOT _f EQUAL 0)
      # f9 (NOSHORT + UNI) is the default DP kernel (Compressor::Options::zopfli_dp_fast auto),
      # f8 its short_mask != 0 fallback: production shaders, installed / embedded.
      set(_reg)
      if(_f EQUAL 8 OR _f EQUAL 9)
        set(_reg REGISTER)
      endif()
      vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                             NAME ${_dp}_f${_f} ${_reg} DEFINES ${_defs})
      set(_pn ${_dp}_f${_f}_prof)
    else()
      set(_pn ${_dp}_prof)
    endif()
    vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                           NAME ${_pn} DEFINES ${_defs} -DVBR_ZP_PROF)
    vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_dp}.comp
                           NAME ${_pn}c DEFINES ${_defs} -DVBR_ZP_PROF -DVBR_ZP_PROF_CYC)
  endforeach()
endforeach()
# M7 Phase D track 2: tile-per-subgroup DP prototype zopfli_dp_tt_l<L> (L lanes per tile, 32 / L
# tiles per 32-thread workgroup), default geometry and the geometries above (W <= 2176 - T); big
# tiles _t<T>_w128 (T = 4096 / 8192 / 16384, only possible without zopfli_dp's shared-memory
# tile) with their seam / final / emit / litcopy / zp_tokhist.
foreach(_geo "2048;128" "4096;128" "8192;128" "16384;128")
  list(GET _geo 0 _t)
  list(GET _geo 1 _w)
  math(EXPR _d "${_t} + ${_w}")
  set(_defs -DVBR_ZP_TILE=${_t}u -DVBR_ZP_WARM=${_w}u -DVBR_ZP_DOMAIN=${_d}u)
  set(_gs "_t${_t}_w${_w}")
  if(_t EQUAL 2048)
    set(_gs "")
  else()
    foreach(_s zopfli_seam zopfli_final zopfli_emit zopfli_litcopy zp_tokhist)
      vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_s}.comp
                             NAME ${_s}${_gs} DEFINES ${_defs})
    endforeach()
  endif()
  foreach(_l 1 4 8)
    math(EXPR _tpw "32 / ${_l}")
    # zopfli_dp_tt_l8 (default geometry) is the DP kernel of the automatic tiles-in-flight
    # selector (Compressor::Options::zopfli_tt auto): a production shader, installed / embedded.
    set(_reg)
    if(_t EQUAL 2048 AND _l EQUAL 8)
      set(_reg REGISTER)
    endif()
    vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/zopfli_dp_tt.comp
                           NAME zopfli_dp_tt_l${_l}${_gs} ${_reg}
                           DEFINES ${_defs} -DTT_LPT=${_l} -DTT_TPW=${_tpw})
    if(_l EQUAL 8)
      # M7 Phase D stage C (opt-in, not bit-exact): long-match interior skipping (ZopfliVariant::skip)
      vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/zopfli_dp_tt.comp
                             NAME zopfli_dp_tt_l${_l}_sk${_gs}
                             DEFINES ${_defs} -DTT_LPT=${_l} -DTT_TPW=${_tpw} -DTT_SKIP=1)
      # ... and cost-only relaxations (ZopfliVariant::nokey), alone and with the skipping
      vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/zopfli_dp_tt.comp
                             NAME zopfli_dp_tt_l${_l}_nk${_gs}
                             DEFINES ${_defs} -DTT_LPT=${_l} -DTT_TPW=${_tpw} -DTT_NOKEY=1)
      vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/zopfli_dp_tt.comp
                             NAME zopfli_dp_tt_l${_l}_sk_nk${_gs}
                             DEFINES ${_defs} -DTT_LPT=${_l} -DTT_TPW=${_tpw} -DTT_SKIP=1 -DTT_NOKEY=1)
    endif()
  endforeach()
endforeach()
foreach(_s zp_ctxlit zp_ctxcost)
  vbr_add_shader_variant(OUT_LIST _zp_variant_spvs SOURCE ${_cmp}/${_s}.comp NAME ${_s} DEFINES)
endforeach()
add_custom_target(zopfli_variant_shaders ALL DEPENDS ${_zp_variant_spvs})
set_property(GLOBAL APPEND PROPERTY VBR_SHADER_TARGETS zopfli_variant_shaders)

add_library(vbr_zopfli STATIC zopfli_parser.cpp)
target_include_directories(vbr_zopfli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vbr_zopfli PUBLIC vbr_materialize vbr_host vbr_common)
add_dependencies(vbr_zopfli zopfli_shaders zopfli_variant_shaders)
target_compile_options(vbr_zopfli PRIVATE -Wall -Wextra)

add_library(zopfli_ref STATIC zopfli_ref.cpp)
target_include_directories(zopfli_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(zopfli_ref PUBLIC vbr_common vbr_brotli)
target_compile_options(zopfli_ref PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
add_executable(test_zopfli test_zopfli.cpp)
target_link_libraries(test_zopfli PRIVATE vbr_zopfli zopfli_ref vbr_matchfind vbr_dictmatch
                      vbr_cmdenc cmdenc_ref Threads::Threads)
target_include_directories(test_zopfli PRIVATE ${PROJECT_SOURCE_DIR}/tests/materialize)
target_compile_definitions(test_zopfli PRIVATE VBR_SILESIA_DIR="${VBR_SILESIA_DIR}")
target_compile_options(test_zopfli PRIVATE -Wall -Wextra)
# Default ctest run: synthetic cases + Silesia capped at 4 MiB per file, 16 MiB benchmark.
add_test(NAME zopfli COMMAND test_zopfli --silesia-cap 4194304 --bench 16 --iters 2)
set_tests_properties(zopfli PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
