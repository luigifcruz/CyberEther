src_lst += files([
    'attributes.cc',
    'axis.cc',
    'buffer_cpu.cc',
    'buffer_metal.cc',
    'buffer.cc',
    'tensor.cc',
    'token.cc',
    'types.cc',
])

if target_machine.system().startswith('linux') and \
   cpp.has_function('memfd_create', prefix: '#include <sys/mman.h>') and \
   cpp.has_header('linux/kcmp.h') and \
   cpp.has_header_symbol('sys/syscall.h', 'SYS_kcmp')
    cfg_lst.set('JETSTREAM_MEMORY_FD_AVAILABLE', true)
endif

if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false)
    src_lst += files([
        'buffer_cuda.cc',
    ])
endif

if cfg_lst.get('JETSTREAM_BACKEND_VULKAN_AVAILABLE', false)
    src_lst += files([
        'buffer_vulkan.cc',
    ])
endif
