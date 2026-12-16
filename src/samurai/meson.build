if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false) or cfg_lst.get('JETSTREAM_BACKEND_VULKAN_AVAILABLE', false) or cfg_lst.get('JETSTREAM_BACKEND_METAL_AVAILABLE', false)
    cfg_lst.set('JETSTREAM_SAMURAI_AVAILABLE', true)

    subdir('msl')
    subdir('ptx')
    subdir('spirv')

    src_lst += files([
        'samurai.cc',
        'backend.cc',
        'sexpr.cc',
        'semantics.cc',
        'frontend.cc',
        'fusion.cc',
        'legalize.cc',
        'optimizer.cc',
    ])
endif
