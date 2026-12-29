subdir('backend')
subdir('memory')
subdir('tools')
subdir('viewport')
subdir('render')
subdir('samurai')
subdir('domains')
subdir('platform')
subdir('agent')
subdir('compositor')
subdir('superluminal')
subdir('runtime')

if cfg_lst.get('JETSTREAM_LOADER_OPENSSL_AVAILABLE', false) and \
   cfg_lst.get('JETSTREAM_PLATFORM_HTTP_AVAILABLE', false) and \
   not jst_is_browser and not jst_is_ios
    cfg_lst.set('JETSTREAM_OAUTH_AVAILABLE', true)
endif

if jst_is_browser
    src_lst += files('run_browser.cc')
endif

if jst_is_linux or \
   jst_is_macos or \
   jst_is_windows
    src_lst += files('run_native.cc')
endif

src_lst += files([
    'flowgraph.cc',
    'flowgraph_metadata.cc',
    'flowgraph_environment.cc',
    'flowgraph_view.cc',
    'settings.cc',
    'parser_map.cc',
    'parser_decode.cc',
    'parser_encode.cc',
    'parser_yaml.cc',
    'tensor_link.cc',
    'instance.cc',
    'instance_remote.cc',
    'instance_remote_audio_mixer.cc',
    'instance_remote_supervisor.cc',
    'logger.cc',
    'module.cc',
    'module_impl.cc',
    'module_context.cc',
    'module_interface.cc',
    'module_surface.cc',
    'block.cc',
    'block_impl.cc',
    'block_context.cc',
    'block_interface.cc',
    'registry.cc',
    'home.cc',
    'home_gallery_remote.cc',
    'plugin_gallery.cc',
    'plugin.cc',
    'benchmark.cc',
    'testing.cc',
    'updater.cc',
    'compositor.cc',
    'compositor_impl.cc',
    'scheduler.cc',
    'scheduler_context.cc',
    'scheduler_synchronous.cc',
])
