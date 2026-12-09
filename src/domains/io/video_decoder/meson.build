if not jst_is_browser and not jst_is_ios and not jst_is_android
    cfg_lst.set('JETSTREAM_MODULE_VIDEO_DECODER_AVAILABLE', true)
    cfg_lst.set('JETSTREAM_MODULE_VIDEO_DECODER_CPU_AVAILABLE', true)

    src_lst += files([
        'block_impl.cc',
        'module_impl.cc',
        'module_impl_native_cpu.cc',
        'tools/library.cc',
        'tools/session.cc',
    ])

    sum_lst += {'Video Decoder': ['CPU']}

    module_test_lst += files(['module_tests.cc', 'block_tests.cc'])
endif
