deps = []
all_deps_found = not jst_is_browser

if all_deps_found
    deps += subproject(
        'libxml2',
        required: true,
        default_options: [
            'default_library=static',
            'minimum=true',
            'valid=enabled',
            'threads=enabled',
        ],
    ).get_variable('xml_dep')

    foreach x_dep : deps
        all_deps_found = all_deps_found and x_dep.found()
    endforeach
endif

if all_deps_found
    cfg_lst.set('JETSTREAM_LOADER_LIBXML2_AVAILABLE', true)
    dep_lst += deps

    if jst_is_linux and not jst_is_static
        lib_link_args += '-Wl,--exclude-libs,libxml2.a'
    endif

    if jst_is_macos and not jst_is_static
        foreach symbols : ['_xml*', '___xml*']
            lib_link_args += '-Wl,-unexported_symbol,' + symbols
        endforeach
    endif
endif

ldr_lst += {'libxml2': all_deps_found}
