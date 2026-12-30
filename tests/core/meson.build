core_test_dependencies = [libjetstream_dep, catch2_dep]
core_test_includes = include_directories('../support')
core_test_main = '../support/catch_main.cc'

core_test_domains = {
    'application': ['application/instance_backend.cc'],
    'compositor': ['compositor/compositor.cc'],
    'extensions': [
        'extensions/plugins.cc',
        'extensions/benchmark.cc',
    ],
    'flowgraph': [
        'flowgraph/api.cc',
        'flowgraph/config_edits.cc',
        'flowgraph/notifications.cc',
        'flowgraph/execution.cc',
        'flowgraph/mutation.cc',
        'flowgraph/state.cc',
    ],
    'home': ['home/gallery.cc'],
    'lifecycle': ['lifecycle/block_module.cc'],
    'memory': [
        'memory/axis.cc',
        'memory/token.cc',
        'memory/snapshot.cc',
        'memory/buffer.cc',
        'memory/tensor.cc',
    ],
    'platform': [
        'platform/deadline_waiter.cc',
        'platform/paths.cc',
        'platform/pseudo_terminal.cc',
        'platform/secrets.cc',
        'platform/storage.cc',
        'platform/thread.cc',
    ],
    'registry': ['registry/registry.cc'],
    'render': [
        'render/annotations.cc',
        'render/axis_ticks.cc',
        'render/colormap.cc',
        'render/components.cc',
        'render/browser_wheel.cc',
        'render/input_state.cc',
        'render/scroll_momentum.cc',
        'render/touch_gesture.cc',
        'render/wayland_scroll.cc',
        'render/present_list.cc',
        'render/transfers.cc',
        'render/surface_edits.cc',
        'render/geomap_labels.cc',
        'render/map_layers.cc',
        'render/shapes.cc',
    ],
    'sakura': [
        'sakura/chat.cc',
        'sakura/chat_composer.cc',
        'sakura/interface_controls.cc',
        'sakura/scissor.cc',
        'sakura/key_value.cc',
        'sakura/flowgraph_editor_views.cc',
        'sakura/flowgraph_node_view.cc',
        'sakura/flowgraph_pane.cc',
        'sakura/metric_progress_bar.cc',
        'sakura/metric_stream.cc',
        'sakura/node_metadata.cc',
        'sakura/outline.cc',
        'sakura/component.cc',
        'sakura/card.cc',
        'sakura/controls.cc',
        'sakura/pill_input.cc',
        'sakura/tip_banner.cc',
        'sakura/voice.cc',
        'sakura/dock.cc',
        'sakura/geometry.cc',
        'sakura/idle_input.cc',
        'sakura/input.cc',
        'sakura/input_ownership.cc',
        'sakura/modal_input.cc',
        'sakura/config_identity.cc',
        'sakura/popup_lifetime.cc',
        'sakura/layout.cc',
        'sakura/node_editor.cc',
        'sakura/node_fields.cc',
        'sakura/retention.cc',
        'sakura/retention_shell.cc',
        'sakura/search.cc',
        'sakura/settings_components.cc',
        'sakura/flowgraph_card.cc',
        'sakura/pill_tabs.cc',
        'sakura/shell.cc',
        'sakura/table.cc',
        'sakura/tree.cc',
        'sakura/terminal.cc',
        'sakura/views.cc',
        'sakura/view_components.cc',
        'sakura/sizing.cc',
        'sakura/surface_view.cc',
        'sakura/input_bridge.cc',
        'sakura/superluminal.cc',
        'sakura/syntax_highlighter.cc',
        'sakura/text_grid.cc',
        'sakura/text_markdown.cc',
        'sakura/text_metrics.cc',
        'sakura/wheel_motion.cc',
        'sakura/window_metrics.cc',
    ],
    'runtime': [
        'runtime/scheduler.cc',
        'runtime/native.cc',
        'runtime/python.cc',
    ],
    'serialization': [
        'serialization/interface_format.cc',
        'serialization/conversions.cc',
        'serialization/serdes.cc',
        'serialization/hash.cc',
        'serialization/json.cc',
        'serialization/yaml.cc',
    ],
    'settings': ['settings/settings.cc'],
    'surface': ['surface/surface.cc'],
    'tools': [
        'tools/annotations.cc',
        'tools/circular_buffer.cc',
        'tools/http.cc',
        'tools/throughput.cc',
    ],
}

# Internal compositor and Sakura components are not exported from the Windows shared library.
if not jst_is_windows
    core_test_domains += {
        'compositor': core_test_domains['compositor'] + [
            'compositor/crash_report.cc',
            'compositor/feedback.cc',
            'compositor/docs.cc',
            'compositor/file_picker.cc',
            'compositor/gallery.cc',
            'compositor/layout.cc',
            'compositor/surfaces.cc',
            'compositor/metrics.cc',
            'compositor/onboarding.cc',
            'compositor/picker.cc',
            'compositor/plugins.cc',
            'compositor/settings_tab.cc',
            'compositor/tiles.cc',
            'compositor/clipboard.cc',
            'compositor/config_edits.cc',
            'compositor/dispatch.cc',
            'compositor/history.cc',
            'compositor/start_tab.cc',
            'compositor/live_markdown.cc',
            'compositor/terminal.cc',
            'compositor/agent_bridge.cc',
            'compositor/agent_connectors.cc',
            'compositor/agent_providers.cc',
            'compositor/agent_responsiveness.cc',
            'compositor/agent_schedule.cc',
        ],
    }
endif

if cfg_lst.get('JETSTREAM_BACKEND_VULKAN_AVAILABLE', false)
    core_test_domains += {
        'application': core_test_domains['application'] + ['application/vulkan.cc'],
        'memory': core_test_domains['memory'] + ['memory/vulkan.cc'],
    }
endif

if cfg_lst.get('JETSTREAM_MEMORY_FD_AVAILABLE', false)
    memory_shared_tests = ['memory/shared.cc']
    if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false) and cfg_lst.get('JETSTREAM_BACKEND_VULKAN_AVAILABLE', false)
        memory_shared_tests += ['memory/cuda_vulkan.cc']
    endif
    core_test_domains += {
        'memory': core_test_domains['memory'] + memory_shared_tests,
    }
endif

if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false) and (not jst_is_windows or jst_is_static)
    core_test_domains += {
        'runtime': core_test_domains['runtime'] + ['runtime/cuda.cc'],
    }
endif

if cfg_lst.get('JETSTREAM_SAMURAI_AVAILABLE', false)
    samurai_tests = ['samurai/compiler.cc']
    if not jst_is_windows or jst_is_static
        samurai_tests += ['samurai/fusion.cc']
    endif
    core_test_domains += {'samurai': samurai_tests}
endif

core_test_targets = []
if jst_is_windows
    core_test_domains += {
        'render': core_test_domains['render'] + ['../../src/viewport/tools/touch_gesture.cc'],
    }
endif
if jst_is_linux and not jst_is_static and cfg_lst.get('JETSTREAM_LOADER_GLFW_AVAILABLE', false)
    wayland_pointer_server_protocol = [
        custom_target('wayland-server',
            input: wayland_xml, output: 'wayland-protocol-server.h',
            command: [pointer_scanner, 'server-header', '@INPUT@', '@OUTPUT@']),
        custom_target('pointer-gestures-server',
            input: pointer_xml, output: 'pointer-gestures-server.h',
            command: [pointer_scanner, 'server-header', '@INPUT@', '@OUTPUT@']),
    ]
    wayland_pointer_tests = executable(
        'jetstream-core-wayland-pointer-tests',
        ['render/wayland_pointer.cc', wayland_pointer_server_protocol] + wayland_pointer_protocols,
        dependencies: dep_lst + [libjetstream_dep, catch2_dep, wayland_client, dependency('wayland-server', version: '>=1.20')],
        include_directories: inc_lst,
        override_options: test_override_options,
    )
    core_test_targets += [wayland_pointer_tests]
    test('core-wayland-pointer', wayland_pointer_tests,
         suite: 'core', is_parallel: false, timeout: 60)
endif
if jst_is_windows and cfg_lst.get('JETSTREAM_LOADER_GLFW_AVAILABLE', false)
    windows_titlebar_tests = executable(
        'jetstream-core-windows-titlebar-tests',
        ['render/windows_titlebar.cc', '../../src/viewport/glfw/tools/windows_titlebar.cc'],
        dependencies: dep_lst + [catch2_dep],
        include_directories: inc_lst,
        override_options: test_override_options,
    )
    core_test_targets += [windows_titlebar_tests]
    test('core-windows-titlebar', windows_titlebar_tests,
         suite: 'core', is_parallel: false, timeout: 60)
endif
if jst_is_windows and not jst_is_static and cfg_lst.get('JETSTREAM_LOADER_GLFW_AVAILABLE', false)
    windows_pointer_tests = executable(
        'jetstream-core-windows-pointer-tests',
        ['render/windows_pointer.cc', '../../src/viewport/glfw/tools/windows_titlebar.cc',
         '../../src/viewport/glfw/tools/glfw_input.cc', '../../src/viewport/tools/touch_gesture.cc'],
        dependencies: dep_lst + [libjetstream_dep, catch2_dep],
        include_directories: inc_lst,
        override_options: test_override_options,
    )
    core_test_targets += [windows_pointer_tests]
    test('core-windows-pointer', windows_pointer_tests,
         suite: 'core', is_parallel: false, timeout: 60)
endif
if cfg_lst.get('JETSTREAM_PLATFORM_CRASH_AVAILABLE', false)
    crash_module = shared_library(
        'jetstream-crash-test-module',
        'platform/crash_module.cc',
        install: false,
        override_options: test_override_options,
    )
    crash_dependencies = core_test_dependencies
    if jst_is_windows
        crash_dependencies += [cpp.find_library('dbghelp')]
    elif jst_is_linux
        crash_dependencies += [cpp.find_library('dl', required: false)]
    endif
    crash_tests = executable(
        'jetstream-core-crash-tests',
        'platform/crash.cc',
        dependencies: crash_dependencies,
        include_directories: core_test_includes,
        cpp_args: ['-DJETSTREAM_TEST_CRASH_MODULE="' + crash_module.full_path().replace('\\', '/') + '"'],
        override_options: test_override_options,
    )
    core_test_targets += [crash_module, crash_tests]
    test('core-crash', crash_tests,
         depends: crash_module, suite: 'core', is_parallel: false, timeout: 120)
endif
if jst_is_macos and cfg_lst.get('JETSTREAM_LOADER_GLFW_AVAILABLE', false)
    cocoa_titlebar_tests = executable(
        'jetstream-core-cocoa-titlebar-tests',
        'render/cocoa_titlebar.mm',
        dependencies: dep_lst + [catch2_dep],
        include_directories: inc_lst + [core_test_includes],
        override_options: test_override_options,
    )
    core_test_targets += [cocoa_titlebar_tests]
    test('core-cocoa-titlebar', cocoa_titlebar_tests,
         suite: 'core', is_parallel: false, timeout: 60)
    cocoa_pointer_tests = executable(
        'jetstream-core-cocoa-pointer-tests',
        'render/cocoa_pointer.mm',
        dependencies: dep_lst + [catch2_dep],
        link_with: libjetstream,
        include_directories: inc_lst + [core_test_includes],
        override_options: test_override_options,
    )
    core_test_targets += [cocoa_pointer_tests]
    test('core-cocoa-pointer', cocoa_pointer_tests,
         suite: 'core', is_parallel: false, timeout: 60)
endif
if cfg_lst.get('JETSTREAM_RENDER_METAL_AVAILABLE', false)
    metal_program_cache_sources = ['render/metal_program_cache.cc']
    if not jst_is_browser and not jst_is_static
        metal_program_cache_sources += ['../../src/render/devices/metal/program.cc']
    endif
    core_test_domains += {
        'metal-program-cache': metal_program_cache_sources,
    }
endif
if cfg_lst.get('JETSTREAM_LOADER_ZLIB_AVAILABLE', false) and not jst_is_windows and not jst_is_browser
    # GeoMapTiles is internal (not DLL-exported); these tests synchronously
    # wait for its native worker threads without requiring a GPU or network.
    core_test_domains += {
        'render': core_test_domains['render'] + ['render/geomap_tiles.cc'],
    }
endif
if not jst_is_browser
    core_test_domains += {
        'platform': core_test_domains['platform'] + ['platform/socket.cc', 'platform/url_scheme.cc'],
    }
endif
if cfg_lst.get('JETSTREAM_RENDER_METAL_AVAILABLE', false)
    core_test_domains += {
        'render': core_test_domains['render'] + ['render/metal_capture.cc'],
    }
endif
if cfg_lst.get('JETSTREAM_INSTANCE_REMOTE_AVAILABLE', false) and not jst_is_windows
    core_test_domains += {
        'application': core_test_domains['application'] + ['application/remote_stream.cc'],
    }
endif

plugin_fixture_args = []
plugin_fixture_targets = []
if not jst_is_static and not jst_is_browser
    plugin_fixture_modules = {
        'PLUGIN_MODULE': ['fixture', 'fixture_probe'],
        'PLUGIN_INSTALLED_MODULE': ['installed', 'installed_probe'],
        'PLUGIN_UNPREFIXED_MODULE': ['loose', 'probe'],
    }
    foreach define, fixture : plugin_fixture_modules
        plugin_fixture = shared_module(
            'jetstream-plugin-' + fixture[0] + '-fixture',
            'extensions/plugin_fixture.cc',
            dependencies: libjetstream_dep,
            cpp_args: [
                '-DJETSTREAM_TEST_PLUGIN_ID="' + fixture[0] + '"',
                '-DJETSTREAM_TEST_PLUGIN_BLOCK="' + fixture[1] + '"',
            ],
            install: false,
            override_options: test_override_options,
        )
        plugin_fixture_args += [
            '-DJETSTREAM_TEST_' + define + '="' + plugin_fixture.full_path().replace('\\', '/') + '"',
        ]
        plugin_fixture_targets += [plugin_fixture]
    endforeach
    core_test_targets += plugin_fixture_targets
endif

foreach domain, sources : core_test_domains
    # The sakura suite drives Sakura internals, which are not exported from
    # the shared library on Windows.
    if domain == 'sakura' and jst_is_windows
        continue
    endif
    domain_args = []
    if domain == 'runtime'
        domain_args = [
            '-DJETSTREAM_PYTHON_TEST_WHEEL="' + (meson.current_source_dir() /
                'runtime/fixtures/cyberether_cache_fixture-1.0-py3-none-any.whl') + '"',
        ]
    elif domain == 'extensions'
        domain_args = plugin_fixture_args
    endif
    domain_tests = executable(
        'jetstream-core-' + domain + '-tests',
        [core_test_main] + sources,
        dependencies: core_test_dependencies,
        include_directories: core_test_includes,
        link_args: test_link_args,
        link_depends: browser_exe_link_depends,
        build_by_default: test_build_by_default,
        cpp_args: domain_args,
        override_options: test_override_options,
    )
    core_test_targets += [domain_tests]
    # Sakura's 1,500+ cases exceed a single test's watchdog on slower runners.
    # Catch2 partitions the same executable so every case still runs exactly
    # once, with stable ordering and the same watchdog for each group.
    shard_count = domain == 'sakura' ? 8 : 1
    foreach shard : range(shard_count)
        test_name = 'core-' + domain
        test_args = []
        if shard_count > 1
            test_name += '-' + shard.to_string()
            test_args = ['--order', 'lex', '--shard-count', shard_count.to_string(),
                         '--shard-index', shard.to_string()]
        endif
        if jst_is_browser
            test(test_name, node,
                 args: [files('../browser/run.cjs'), domain_tests.full_path(), '--'] + test_args,
                 depends: domain_tests,
                 suite: ['core', 'wasm'], is_parallel: false, timeout: 180)
        else
            test(test_name, domain_tests, args: test_args,
                 depends: domain == 'extensions' ? plugin_fixture_targets : [],
                 suite: 'core', is_parallel: false, timeout: 180)
        endif
    endforeach
endforeach

if not jst_is_windows
    mail_hidden_producer = static_library(
        'jetstream-core-mail-hidden-producer',
        'compositor/mail_hidden_producer.cc',
        dependencies: libjetstream_dep,
        gnu_symbol_visibility: 'hidden',
        build_by_default: test_build_by_default,
        override_options: test_override_options,
    )
    mail_tests = executable(
        'jetstream-core-mail-tests',
        [core_test_main, 'compositor/mail.cc'],
        dependencies: core_test_dependencies,
        include_directories: core_test_includes,
        link_with: mail_hidden_producer,
        link_args: test_link_args,
        link_depends: browser_exe_link_depends,
        build_by_default: test_build_by_default,
        override_options: test_override_options,
    )
    core_test_targets += [mail_hidden_producer, mail_tests]
    if jst_is_browser
        test('core-mail', node,
             args: [files('../browser/run.cjs'), mail_tests.full_path(), '--'],
             depends: mail_tests,
             suite: ['core', 'wasm'], is_parallel: false, timeout: 180)
    else
        test('core-mail', mail_tests, suite: 'core', is_parallel: false, timeout: 180)
    endif
endif

# TODO: Re-enable after CLI output capture supports separate Windows static CRTs.
if not jst_is_ios and not jst_is_android and not jst_is_windows
    core_integration_tests = executable(
        'jetstream-core-integration-tests',
        'integration/cli.cc',
        dependencies: core_test_dependencies,
        include_directories: core_test_includes,
        link_args: test_link_args,
        link_depends: browser_exe_link_depends,
        build_by_default: test_build_by_default,
        override_options: test_override_options,
    )
    core_test_targets += [core_integration_tests]
    if jst_is_browser
        test('core-integration', node,
             args: [files('../browser/run.cjs'), core_integration_tests.full_path(), '--timeout', '45000'],
             depends: core_integration_tests,
             suite: ['core', 'wasm'], is_parallel: false, timeout: 60)
    else
        test('core-integration', core_integration_tests,
             suite: 'core', is_parallel: false, timeout: 60)
    endif
endif

alias_target('jetstream-core-tests', core_test_targets)
