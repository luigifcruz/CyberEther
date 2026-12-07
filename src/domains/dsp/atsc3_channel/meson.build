if cfg_lst.get('JETSTREAM_LOADER_LIBXML2_AVAILABLE', false) and not jst_is_browser and not jst_is_ios and \
        not jst_is_android
    src_lst += files([
        'block_impl.cc',
    ])

    module_test_lst += files(['block_tests.cc'])
endif
