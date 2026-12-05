project(
    'CyberEther',
    ['cpp'],
    version: '2.1.0',  # [VERSION HOOK]
    meson_version: '>=1.11.0',
    default_options: [
        'cpp_std=c++20',
        'buildtype=release',
        'b_ndebug=if-release',
        'warning_level=3',
    ]
)

#
# Global Variables
#

jst_build_optimize = get_option('optimization')
jst_build_debug = get_option('debug')
jst_is_static = get_option('default_library') == 'static'
jst_is_release = not jst_build_debug
jst_is_crossbuild = meson.is_cross_build()

jst_is_linux   = target_machine.system().startswith('linux') or \
                 target_machine.system().startswith('freebsd')
jst_is_macos   = target_machine.system().startswith('darwin')
jst_is_ios     = target_machine.system().startswith('ios')
jst_is_android = target_machine.system().startswith('android')
jst_is_browser = target_machine.system().startswith('emscripten')
jst_is_windows = target_machine.system().startswith('windows')
jst_is_wheel   = get_option('wheel')

if not jst_is_linux   and \
   not jst_is_macos   and \
   not jst_is_ios     and \
   not jst_is_android and \
   not jst_is_browser and \
   not jst_is_windows
    error('Cannot determine target system. If your system is supported, file a bug report.')
endif

#
# Quirks
#

if jst_is_browser
    threads_dep = declare_dependency(compile_args: ['-pthread'], link_args: ['-pthread'])
    meson.override_dependency('threads', threads_dep)
    add_project_link_arguments('-Wl,-mllvm,-wasm-enable-eh', language: 'cpp')
endif

browser_exe_link_args = []
browser_exe_link_depends = []
if jst_is_browser
    browser_exe_link_depends = files(
        'src/platform/emscripten_sync_library.js',
        'src/platform/emscripten_lifecycle_library.js',
        'src/platform/emscripten_lifecycle_pre.js',
        'src/platform/emscripten_lifecycle_wrapper.js',
    )
    browser_exe_link_args = meson.get_external_property('main_module_link_args') + [
        '--js-library', meson.current_source_dir() / 'src/platform/emscripten_sync_library.js',
        '--js-library', meson.current_source_dir() / 'src/platform/emscripten_lifecycle_library.js',
        '--pre-js', meson.current_source_dir() / 'src/platform/emscripten_lifecycle_pre.js',
        '--extern-pre-js', meson.current_source_dir() / 'src/platform/emscripten_lifecycle_wrapper.js',
        '-sEXPORT_NAME=CyberEtherRuntime',
        '-Wl,--whole-archive',
    ]
endif

if jst_is_windows
    add_project_arguments(
        '/Zc:preprocessor',
        '/bigobj',
        '/wd4251',
        '/D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING',
        language: 'cpp',
    )
    if not get_option('debug')
        add_project_arguments('/Z7', language: 'cpp')
        add_project_link_arguments('/DEBUG:FULL', '/OPT:REF', '/OPT:ICF', language: 'cpp')
    endif
endif

if jst_is_macos and not get_option('debug')
    add_project_arguments('-g', language: ['cpp', 'objcpp'])
endif

if target_machine.system().startswith('linux')
    add_project_arguments('-fno-omit-frame-pointer', language: 'cpp')
endif

cpp = meson.get_compiler('cpp')
if cpp.has_argument('-Wno-missing-field-initializers')
    # Config aggregates intentionally rely on defaults for unspecified fields.
    add_project_arguments('-Wno-missing-field-initializers', language: 'cpp')
endif

if get_option('native')
    if not jst_is_windows
        add_project_arguments('-march=native', language: 'cpp')
    endif
endif

#
# Load Python
#

pymod = import('python')
py = pymod.find_installation(required: false)

#
# Handle Options
#

cfg_lst = configuration_data()
src_lst = []
module_test_lst = []
dep_lst = [
    dependency('threads'),
]
if jst_is_linux
    # Snapshot<T> needs atomic runtime support independently of remote/GLib.
    dep_lst += dependency('atomic')
endif
whole_dep_lst = []
lib_link_args = []
inc_lst = [
    include_directories('include'),
    include_directories('src'),
    include_directories('include/jetstream/backend/devices/metal'),
]

#
# Handle Configuration Data
#

cfg_lst.set('version', meson.project_version())
version_parts = meson.project_version().split('.')
cfg_lst.set('version_major', version_parts[0])
cfg_lst.set('version_minor', version_parts[1])
cfg_lst.set('version_patch', version_parts[2])
cfg_lst.set('buildtype', get_option('buildtype'))
cfg_lst.set('optimization', get_option('optimization'))
cfg_lst.set('debug', get_option('debug') ? 'true' : 'false')
cfg_lst.set('native', get_option('native') ? 'true' : 'false')

cfg_lst.set('JST_IS_STATIC', jst_is_static)
cfg_lst.set('JST_IS_SHARED', not jst_is_static)

cfg_lst.set('JST_DEBUG_MODE', not jst_is_release)
cfg_lst.set('JST_RELEASE_MODE', jst_is_release)

cfg_lst.set('JST_OS_LINUX', jst_is_linux)
cfg_lst.set('JST_OS_MAC', jst_is_macos)
cfg_lst.set('JST_OS_IOS', jst_is_ios)
cfg_lst.set('JST_OS_ANDROID', jst_is_android)
cfg_lst.set('JST_OS_BROWSER', jst_is_browser)
cfg_lst.set('JST_OS_WINDOWS', jst_is_windows)

#
# Call Subdirectories
#

subdir('meson')
subdir('resources')
subdir('src')

#
# Build Identity
#

jst_build_system = 'unknown'
if jst_is_macos
    jst_build_system = 'macos'
elif jst_is_linux
    jst_build_system = target_machine.system().startswith('freebsd') ? 'freebsd' : 'linux'
elif jst_is_windows
    jst_build_system = 'windows'
elif jst_is_browser
    jst_build_system = 'browser'
elif jst_is_ios
    jst_build_system = 'ios'
elif jst_is_android
    jst_build_system = 'android'
endif

jst_build_arch = target_machine.cpu_family()
if jst_build_arch == 'aarch64' and (jst_is_macos or jst_is_ios)
    jst_build_arch = 'arm64'
endif

jst_build_backends = []
foreach backend : ['cpu', 'cuda', 'vulkan', 'metal', 'webgpu']
    if cfg_lst.get('JETSTREAM_BACKEND_' + backend.to_upper() + '_AVAILABLE', false)
        jst_build_backends += backend
    endif
endforeach

jst_build_id = jst_build_system + '-' + jst_build_arch
if 'cuda' in jst_build_backends
    jst_build_id += '-cuda'
endif

cfg_lst.set('build_id', jst_build_id)

jst_build_variables = {
    'build_id': jst_build_id,
    'backends': ','.join(jst_build_backends),
}

#
# Library
#

if jst_is_browser or jst_is_static
    libjetstream = static_library(
        'jetstream',
        src_lst,
        include_directories: inc_lst,
        dependencies: dep_lst + whole_dep_lst,
        install: true
    )

    libjetstream_dep = declare_dependency(
        include_directories: inc_lst,
        dependencies: dep_lst,
        link_whole: libjetstream,
        version: meson.project_version(),
        variables: jst_build_variables,
    )
else
    libjetstream = shared_library(
        'jetstream',
        src_lst,
        cpp_args: ['-DJST_IS_LIBRARY'],
        include_directories: inc_lst,
        dependencies: dep_lst + whole_dep_lst,
        link_args: lib_link_args,
        install: true
    )

    libjetstream_dep = declare_dependency(
        include_directories: inc_lst,
        dependencies: dep_lst,
        link_with: libjetstream,
        version: meson.project_version(),
        variables: jst_build_variables,
    )
endif

#
# Python Bindings
#

if get_option('python')
    subdir('python')
endif

#
# Install Library
#

subdir('include')

if not jst_is_static
    pkg = import('pkgconfig')
    pkg.generate(
        libjetstream,
        name: 'jetstream',
        description: 'CyberEther',
        version: meson.project_version(),
        variables: jst_build_variables,
        uninstalled_variables: jst_build_variables,
    )
endif

#
# Executable
#

if not jst_is_wheel and \
   not jst_is_ios and \
   not jst_is_android
    cyberether_src_lst = ['main.cc']

    if jst_is_windows
        windows = import('windows')
        cyberether_rc_conf = configuration_data()
        cyberether_rc_conf.set('CYBERETHER_ICON', meson.current_source_dir() / 'apps/windows/cyberether.ico')
        cyberether_rc = configure_file(
            input: 'apps/windows/cyberether.rc.in',
            output: 'cyberether.rc',
            configuration: cyberether_rc_conf,
        )

        cyberether_src_lst += windows.compile_resources(cyberether_rc)
    endif

    cyberether_exe = executable(
        'cyberether',
        cyberether_src_lst,
        include_directories: inc_lst,
        dependencies: libjetstream_dep,
        link_args: browser_exe_link_args,
        link_depends: browser_exe_link_depends,
        win_subsystem: 'windows',
        install: true,
    )
endif

#
# Optional
#

if get_option('tests') and \
   not jst_is_ios and \
   not jst_is_android
    subdir('tests')
endif

if get_option('examples') and not jst_is_browser
    subdir('examples')
endif

#
# Print Summary
#

summary({
    'cpp_std': get_option('cpp_std'),
    'prefix': get_option('prefix'),
    'buildtype': get_option('buildtype'),
    'crossbuild': jst_is_crossbuild,
    'superluminal': cfg_lst.get('JETSTREAM_SUPERLUMINAL_AVAILABLE', false),
    'samurai': cfg_lst.get('JETSTREAM_SAMURAI_AVAILABLE', false),
    'python bindings': cfg_lst.get('JETSTREAM_SUPERLUMINAL_PYTHON_AVAILABLE', false),
}, section: 'General', bool_yn: true)
