src_lst += files([
    'chatgpt.cc',
    'connectors.cc',
    'connectors_auth.cc',
    'connectors_client.cc',
    'endpoint.cc',
    'executor.cc',
    'flowgraphs.cc',
    'mcp.cc',
    'oauth.cc',
    'providers.cc',
    'runtime.cc',
    'schedule.cc',
    'tiles.cc',
])

if cfg_lst.get('JETSTREAM_LOADER_OPENSSL_AVAILABLE', false) and \
   cfg_lst.get('JETSTREAM_PLATFORM_HTTP_AVAILABLE', false) and \
   not jst_is_browser and not jst_is_ios
    cfg_lst.set('JETSTREAM_AGENT_OAUTH_AVAILABLE', true)
endif
