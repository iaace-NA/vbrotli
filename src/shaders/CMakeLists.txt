vbr_add_shaders(TARGET vbr_shaders SOURCES test/dict_transform_verify.comp)

# Milestone 1: RFC 7932 batch decoder (one subgroup per stream; includes src/refdec layouts).
vbr_add_shaders(TARGET vbr_decode_shaders SOURCES decompress/parse_subgroup.comp)
