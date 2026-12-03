src_lst += files('runtime.cc')

subdir('native')

if cfg_lst.get('JETSTREAM_SAMURAI_AVAILABLE', false)
    subdir('samurai')
endif

subdir('python')
