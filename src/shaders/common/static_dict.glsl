// RFC 7932 static-dictionary transforms for compute shaders.
//
// The including shader must enable, BEFORE including this file:
//   #extension GL_EXT_buffer_reference : require
//   #extension GL_EXT_shader_8bit_storage : require
//   #extension GL_EXT_shader_explicit_arithmetic_types : require
//
// The buffer_reference blocks below mirror the std430 layouts declared in
// vbr_shared.h.
//
// NOTE: shaderc's SPIR-V optimizer miscompiles several distinct
// buffer_reference values passed as function parameters, so vbr_transform_word
// takes the read-only buffers as 64-bit addresses and constructs the
// references inside (the output buffer is passed as a reference).

#ifndef VBR_STATIC_DICT_GLSL
#define VBR_STATIC_DICT_GLSL

#include "vbr_shared.h"

layout(buffer_reference) buffer VbrBytesBuf {
  uint8_t bytes[];
};

layout(buffer_reference) buffer VbrDictLUTBuf {
  DictLUT lut;
};

layout(buffer_reference) buffer VbrTransformBuf {
  TransformEntry entries[];
};

// Mirrors brotli's BrotliTransformDictionaryWord() + ToUpperCase()
// (build/_deps/brotli-src/c/common/transform.c) byte-exactly; RFC 7932 §8.
//
// word_off = lut.offsets_by_length[word_len] + word_idx * word_len.
// Returns the number of bytes produced, written to out[out_off ... out_off+n).
//
// The transform runs in a local zero-filled scratch array, in the same order
// as the C code: prefix, word copy, uppercase over the already-written output
// bytes, suffix. In C, uppercase can touch bytes of the caller's dst past the
// word end (a trailing multi-byte rune); those bytes are always overwritten by
// the suffix or lie beyond the returned length, and every byte C *reads* is
// within the word, so the zero-filled scratch is byte-identical.
int vbr_transform_word(uint64_t dict_addr, uint64_t lut_addr, uint64_t transforms_addr,
                       uint64_t affixes_addr, VbrBytesBuf out_buf, uint out_off,
                       uint word_len, uint word_idx, uint transform_id) {
  VbrBytesBuf dict = VbrBytesBuf(dict_addr);
  VbrDictLUTBuf lutref = VbrDictLUTBuf(lut_addr);
  VbrTransformBuf transforms = VbrTransformBuf(transforms_addr);
  VbrBytesBuf affixes = VbrBytesBuf(affixes_addr);

  TransformEntry te = transforms.entries[transform_id];

  uint8_t tmp[VBR_TRANSFORM_OUT_STRIDE];
  for (int i = 0; i < VBR_TRANSFORM_OUT_STRIDE; i++) tmp[i] = uint8_t(0);

  int idx = 0;

  // Prefix.
  for (uint k = 0; k < uint(te.prefix_len); k++) {
    tmp[idx++] = affixes.bytes[uint(te.prefix_off) + k];
  }

  int len = int(word_len);
  int wpos = int(lutref.lut.offsets_by_length[word_len]) + int(word_idx) * int(word_len);
  uint op = uint(te.op);
  if (op >= 1u && op <= 9u) {
    // OMIT_LAST_N: signed length can go <= 0 -> the copy loop runs zero times.
    len -= int(op);
  } else if (op >= 12u && op <= 20u) {
    // OMIT_FIRST_N: advance the word pointer, then the same signed-length rule.
    int skip = int(op) - 11;
    wpos += skip;
    len -= skip;
  }
  for (int i = 0; i < len; i++) tmp[idx++] = dict.bytes[wpos + i];

  if (op == 10u) {
    // UPPERCASE_FIRST: operates on the already-written output bytes, like C.
    int p = idx - len;
    uint c = uint(tmp[p]);
    if (c < 0xC0u) {
      if (c >= 0x61u && c <= 0x7Au) tmp[p] = uint8_t(c ^ 32u);  // 'a'..'z'
    } else if (c < 0xE0u) {
      tmp[p + 1] = uint8_t(uint(tmp[p + 1]) ^ 32u);
    } else {
      tmp[p + 2] = uint8_t(uint(tmp[p + 2]) ^ 5u);
    }
  } else if (op == 11u) {
    // UPPERCASE_ALL. SHIFT_FIRST/SHIFT_ALL (21/22) are rejected at table build.
    int p = idx - len;
    while (len > 0) {
      uint c = uint(tmp[p]);
      int step;
      if (c < 0xC0u) {
        if (c >= 0x61u && c <= 0x7Au) tmp[p] = uint8_t(c ^ 32u);
        step = 1;
      } else if (c < 0xE0u) {
        tmp[p + 1] = uint8_t(uint(tmp[p + 1]) ^ 32u);
        step = 2;
      } else {
        tmp[p + 2] = uint8_t(uint(tmp[p + 2]) ^ 5u);
        step = 3;
      }
      p += step;
      len -= step;
    }
  }

  // Suffix.
  for (uint k = 0; k < uint(te.suffix_len); k++) {
    tmp[idx++] = affixes.bytes[uint(te.suffix_off) + k];
  }

  for (int i = 0; i < idx; i++) out_buf.bytes[out_off + uint(i)] = tmp[i];
  return idx;
}

#endif  // VBR_STATIC_DICT_GLSL
