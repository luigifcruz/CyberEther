shader_pkg_lst += [{
    'name': 'signal_view',
    'includes': files('../common/coverage.glsl'),
    'shaders': [
        files(['signal.vert.glsl', 'signal.frag.glsl']),
        files(['fill.vert.glsl', 'fill.frag.glsl']),
        files(['waterfall.vert.glsl', 'waterfall.frag.glsl']),
        files(['mesh.vert.glsl', 'mesh.frag.glsl']),
        files(['frame.vert.glsl', 'frame.frag.glsl']),
        files(['trace.vert.glsl', 'trace.frag.glsl']),
        files(['skirt.vert.glsl', 'skirt.frag.glsl']),
        files(['density.vert.glsl', 'density.frag.glsl']),
    ],
    'kernels': [
        files(['waterfall_filter.comp']),
        files(['density_accumulate.comp']),
    ],
}]
