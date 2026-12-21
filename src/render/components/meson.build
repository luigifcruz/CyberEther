src_lst += files([
    'annotations.cc',
    'axis.cc',
    'font.cc',
    'text.cc',
    'shapes.cc',
    'image.cc',
    'voice_wave.cc',
    'map_context.cc',
    'map_layer.cc',
])

if cfg_lst.get('JETSTREAM_LOADER_ZLIB_AVAILABLE', false)
    src_lst += files([
        'geomap.cc',
        'geomap_base.cc',
        'geomap_tiles.cc',
    ])
endif
