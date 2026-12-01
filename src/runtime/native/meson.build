subdir('cpu')
subdir('samurai')

if cfg_lst.get('JETSTREAM_BACKEND_CUDA_AVAILABLE', false)
    subdir('cuda')
endif

if cfg_lst.get('JETSTREAM_BACKEND_VULKAN_AVAILABLE', false)
    subdir('vulkan')
endif
