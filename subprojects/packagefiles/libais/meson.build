project('libais', 'cpp')

libais_src = files(
    'src/libais/ais.cpp',
    'src/libais/ais_bitset.cpp',
    'src/libais/ais1_2_3.cpp',
    'src/libais/ais5.cpp',
    'src/libais/ais18.cpp',
    'src/libais/ais19.cpp',
    'src/libais/ais24.cpp',
)

libais_lib = static_library(
    'ais',
    libais_src,
    include_directories: include_directories('src/libais'),
)

libais_dep = declare_dependency(
    include_directories: include_directories('src/libais', is_system: true),
    link_with: libais_lib,
)
