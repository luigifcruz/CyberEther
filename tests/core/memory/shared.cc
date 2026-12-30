#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <linux/kcmp.h>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "jetstream/memory/tensor.hh"

namespace Jetstream::MemoryTest {

bool SupportsKcmpOnDescriptor(const I32 fd) {
    const pid_t pid = getpid();
    if (syscall(SYS_kcmp, pid, pid, KCMP_FILE, fd, fd) == 0) {
        return true;
    }

    return errno != ENOSYS && errno != EPERM && errno != EACCES;
}

}  // namespace Jetstream::MemoryTest

namespace {

using namespace Jetstream;

template<typename T, typename = void>
struct CanCallUntypedCreateShared : std::false_type {};

template<typename T>
struct CanCallUntypedCreateShared<
    T,
    std::void_t<decltype(std::declval<T&>().createShared(DeviceType::CPU,
                                                         DataType::U8,
                                                         Shape{1}))>> : std::true_type {};

static_assert(sizeof(Buffer::Config) == sizeof(Residency));
static_assert(alignof(Buffer::Config) == alignof(Residency));
static_assert(!CanCallUntypedCreateShared<TypedTensor<U64>>::value);

TEST_CASE("Shared CPU tensors retain storage independently of descriptor and owner lifetime", "[core][memory][shared]") {
    const Shape shape{2, 3, 5};
    Tensor imported;
    Tensor unrelated;
    I32 fd = -1;
    {
        Tensor owner;
        REQUIRE(owner.createShared(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
        REQUIRE(unrelated.createShared(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
        REQUIRE_FALSE(owner.sharesStorage(unrelated));
        REQUIRE(owner.buffer().exportFd(fd) == Result::SUCCESS);
        REQUIRE(fd >= 0);
        REQUIRE(fcntl(fd, F_GETFD) == FD_CLOEXEC);
        REQUIRE(ftruncate(fd, 1) == -1);

        const std::string procFdPath = "/proc/self/fd/" + std::to_string(fd);
        const I32 readOnlyFd = open(procFdPath.c_str(), O_RDONLY | O_CLOEXEC);
        REQUIRE(readOnlyFd >= 0);
        Tensor readOnlyImport;
        REQUIRE(readOnlyImport.createShared(DeviceType::CPU, DataType::U32, shape, readOnlyFd) == Result::ERROR);
        REQUIRE(close(readOnlyFd) == 0);

        REQUIRE(imported.createShared(DeviceType::CPU, DataType::U32, {1}, fd) == Result::ERROR);
        REQUIRE(imported.createShared(DeviceType::CPU, DataType::U32, shape, fd) == Result::SUCCESS);
        REQUIRE(close(fd) == 0);
        REQUIRE(imported.data() != owner.data());
        REQUIRE(owner.sharesStorage(imported));
        REQUIRE(imported.sharesStorage(owner));
        REQUIRE_FALSE(imported.sharesStorage(unrelated));

        Tensor borrowedOwner;
        REQUIRE(borrowedOwner.create(owner.data<U32>() + 1, DeviceType::CPU, DataType::U32, {4}) == Result::SUCCESS);
        Tensor borrowedImported;
        REQUIRE(borrowedImported.create(imported.data<U32>() + 2, DeviceType::CPU, DataType::U32, {4}) == Result::SUCCESS);
        REQUIRE(borrowedOwner.sharesStorage(imported));
        REQUIRE(imported.sharesStorage(borrowedOwner));
        REQUIRE(borrowedOwner.sharesStorage(borrowedImported));
        REQUIRE_FALSE(borrowedOwner.sharesStorage(unrelated));

        constexpr U64 kOverlapBytes = 64 * 1024;
        constexpr U64 kShiftBytes = 4096;
        constexpr U64 kCopyBytes = kOverlapBytes - kShiftBytes;
        Tensor overlapOwner;
        REQUIRE(overlapOwner.createShared(DeviceType::CPU, DataType::U8, {kOverlapBytes}) == Result::SUCCESS);
        I32 overlapFd = -1;
        REQUIRE(overlapOwner.buffer().exportFd(overlapFd) == Result::SUCCESS);
        Tensor overlapImported;
        REQUIRE(overlapImported.createShared(DeviceType::CPU, DataType::U8, {kOverlapBytes}, overlapFd) ==
                Result::SUCCESS);
        REQUIRE(close(overlapFd) == 0);

        std::vector<U8> expected(kCopyBytes);
        for (U64 i = 0; i < kOverlapBytes; ++i) {
            overlapOwner.data<U8>()[i] = static_cast<U8>((((i >> 8) * 37) ^ (i * 131 + 17)) & 0xFFu);
        }
        std::copy_n(overlapOwner.data<U8>(), kCopyBytes, expected.begin());
        REQUIRE_FALSE(std::equal(expected.begin(), expected.end(), overlapOwner.data<U8>() + kShiftBytes));

        Tensor shiftedSource;
        Tensor shiftedDestination;
        REQUIRE(shiftedSource.create(overlapOwner.data<U8>(), DeviceType::CPU, DataType::U8, {kCopyBytes}) ==
                Result::SUCCESS);
        REQUIRE(shiftedDestination.create(overlapImported.data<U8>() + kShiftBytes,
                                          DeviceType::CPU,
                                          DataType::U8,
                                          {kCopyBytes}) == Result::SUCCESS);
        REQUIRE(shiftedDestination.copyFrom(shiftedSource) == Result::SUCCESS);
        REQUIRE(std::equal(expected.begin(), expected.end(), overlapOwner.data<U8>() + kShiftBytes));

        owner.data<U32>()[0] = 37;
        REQUIRE(imported.data<U32>()[0] == 37);
        imported.data<U32>()[1] = 41;
        REQUIRE(owner.data<U32>()[1] == 41);
    }
    REQUIRE(imported.data<U32>()[1] == 41);
    REQUIRE(imported.buffer().exportFd(fd) == Result::SUCCESS);
    TypedTensor<U32> typedImported;
    REQUIRE(typedImported.createShared(DeviceType::CPU, shape, fd) == Result::SUCCESS);
    REQUIRE(close(fd) == 0);
    REQUIRE(imported.sharesStorage(typedImported));
    REQUIRE(typedImported.at(0, 0, 1) == 41);
}

TEST_CASE("Shared CPU import retains descriptor when no existing mapping is active", "[core][memory][shared]") {
    const Shape shape{2, 4};
    I32 fd = -1;
    {
        Tensor owner;
        REQUIRE(owner.createShared(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
        owner.data<U32>()[0] = 123;
        owner.data<U32>()[7] = 456;
        REQUIRE(owner.buffer().exportFd(fd) == Result::SUCCESS);
    }

    Tensor coldImported;
    REQUIRE(coldImported.createShared(DeviceType::CPU, DataType::U32, shape, fd) == Result::SUCCESS);
    REQUIRE(close(fd) == 0);
    REQUIRE(coldImported.data<U32>()[0] == 123);
    REQUIRE(coldImported.data<U32>()[7] == 456);

    I32 reexportedFd = -1;
    REQUIRE(coldImported.buffer().exportFd(reexportedFd) == Result::SUCCESS);
    REQUIRE(reexportedFd >= 0);
    REQUIRE(fcntl(reexportedFd, F_GETFD) == FD_CLOEXEC);
    Tensor peer;
    REQUIRE(peer.createShared(DeviceType::CPU, DataType::U32, shape, reexportedFd) == Result::SUCCESS);
    REQUIRE(close(reexportedFd) == 0);
    REQUIRE(coldImported.sharesStorage(peer));
    REQUIRE(peer.data<U32>()[7] == 456);
}

TEST_CASE("Ordinary memory and unrelated descriptors cannot be shared as tensors", "[core][memory][shared]") {
    Buffer uninitialized;
    I32 fd = 0;
    REQUIRE(uninitialized.exportFd(fd) == Result::ERROR);
    REQUIRE(fd == -1);

    Buffer buffer;
    fd = 0;
    REQUIRE(buffer.create(DeviceType::CPU, 1) == Result::SUCCESS);
    REQUIRE(buffer.exportFd(fd) == Result::SKIP);
    REQUIRE(fd == -1);
    REQUIRE(buffer.createShared(DeviceType::CPU, 4) == Result::ERROR);
    REQUIRE(buffer.sizeBytes() == 1);
    REQUIRE(buffer.destroy() == Result::SUCCESS);

    REQUIRE(buffer.createShared(DeviceType::None, 4) == Result::ERROR);
    REQUIRE(buffer.createShared(DeviceType::CPU, 0) == Result::ERROR);
    REQUIRE(buffer.createShared(DeviceType::CPU, 4, -2) == Result::ERROR);
    REQUIRE_FALSE(buffer.valid());

    fd = open("/dev/null", O_RDWR | O_CLOEXEC);
    REQUIRE(fd >= 0);
    REQUIRE(buffer.createShared(DeviceType::CPU, 1, fd) == Result::ERROR);
    REQUIRE(close(fd) == 0);
    REQUIRE_FALSE(buffer.valid());

    const I32 unsealedFd = memfd_create("jetstream-unsealed", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    REQUIRE(unsealedFd >= 0);
    REQUIRE(ftruncate(unsealedFd, 16) == 0);
    REQUIRE(buffer.createShared(DeviceType::CPU, 16, unsealedFd) == Result::ERROR);
    REQUIRE(close(unsealedFd) == 0);
    REQUIRE_FALSE(buffer.valid());
}

TEST_CASE("Shared CUDA tensors retain storage independently of Vulkan and owner lifetime",
          "[core][memory][shared][cuda]") {
    const Shape shape{4, 16};
    constexpr U32 kInitial = 0x13579BDFu;
    constexpr U32 kUpdated = 0x2468ACE0u;

    {
        Buffer probe;
        try {
            if (probe.create(DeviceType::CUDA, 4, {.residency = Residency::Shared}) != Result::SUCCESS) {
                SKIP("CUDA backend is unavailable on this host.");
            }
        } catch (Result) {
            SKIP("CUDA backend is unavailable on this host.");
        }
    }

    Tensor owner;
    const Result createStatus = owner.createShared(DeviceType::CUDA, DataType::U32, shape);
    if (createStatus == Result::SKIP) {
        SKIP("CUDA device does not support POSIX descriptor sharing.");
    }
    REQUIRE(createStatus == Result::SUCCESS);

    Tensor unrelated;
    REQUIRE(unrelated.createShared(DeviceType::CUDA, DataType::U32, shape) == Result::SUCCESS);

    Tensor cpuStaging;
    REQUIRE(cpuStaging.create(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
    for (U64 i = 0; i < cpuStaging.size(); ++i) {
        cpuStaging.data<U32>()[i] = kInitial + static_cast<U32>(i);
    }

    Tensor cudaStaging;
    REQUIRE(cudaStaging.create(DeviceType::CUDA, DataType::U32, shape, {.residency = Residency::Shared}) ==
            Result::SUCCESS);
    REQUIRE(cudaStaging.copyFrom(cpuStaging) == Result::SUCCESS);
    REQUIRE(owner.copyFrom(cudaStaging) == Result::SUCCESS);

    Tensor imported;
    {
        I32 fd = -1;
        REQUIRE(owner.buffer().exportFd(fd) == Result::SUCCESS);
        REQUIRE(fd >= 0);
        REQUIRE(fcntl(fd, F_GETFD) == FD_CLOEXEC);
        if (!MemoryTest::SupportsKcmpOnDescriptor(fd)) {
            REQUIRE(close(fd) == 0);
            SKIP("Linux kcmp(2) is unavailable in this environment.");
        }
        REQUIRE(imported.createShared(DeviceType::CUDA, DataType::U32, shape, fd) == Result::SUCCESS);
        REQUIRE(close(fd) == 0);
        REQUIRE(imported.data() != owner.data());
        REQUIRE(owner.sharesStorage(imported));
        REQUIRE(imported.sharesStorage(owner));
        REQUIRE_FALSE(owner.sharesStorage(unrelated));
        REQUIRE_FALSE(imported.sharesStorage(unrelated));
        REQUIRE(imported.copyFrom(owner) == Result::SUCCESS);
        REQUIRE(imported.buffer().copyFrom(owner.buffer()) == Result::SUCCESS);
        owner = Tensor();
    }

    Tensor readback;
    REQUIRE(readback.create(DeviceType::CUDA, DataType::U32, shape, {.residency = Residency::Shared}) ==
            Result::SUCCESS);
    REQUIRE(readback.copyFrom(imported) == Result::SUCCESS);
    Tensor cpuReadback;
    REQUIRE(cpuReadback.create(DeviceType::CPU, readback) == Result::SUCCESS);
    for (U64 i = 0; i < cpuReadback.size(); ++i) {
        REQUIRE(cpuReadback.data<U32>()[i] == kInitial + static_cast<U32>(i));
    }

    for (U64 i = 0; i < cpuStaging.size(); ++i) {
        cpuStaging.data<U32>()[i] = kUpdated + static_cast<U32>(i);
    }
    REQUIRE(cudaStaging.copyFrom(cpuStaging) == Result::SUCCESS);
    REQUIRE(imported.copyFrom(cudaStaging) == Result::SUCCESS);

    I32 coldFd = -1;
    REQUIRE(imported.buffer().exportFd(coldFd) == Result::SUCCESS);
    REQUIRE(coldFd >= 0);
    REQUIRE(fcntl(coldFd, F_GETFD) == FD_CLOEXEC);
    imported = Tensor();

    Tensor coldImported;
    REQUIRE(coldImported.createShared(DeviceType::CUDA, DataType::U32, shape, coldFd) == Result::SUCCESS);
    REQUIRE(close(coldFd) == 0);
    REQUIRE(readback.copyFrom(coldImported) == Result::SUCCESS);
    for (U64 i = 0; i < cpuReadback.size(); ++i) {
        REQUIRE(cpuReadback.data<U32>()[i] == kUpdated + static_cast<U32>(i));
    }

    I32 reexportedFd = -1;
    REQUIRE(coldImported.buffer().exportFd(reexportedFd) == Result::SUCCESS);
    REQUIRE(reexportedFd >= 0);
    REQUIRE(fcntl(reexportedFd, F_GETFD) == FD_CLOEXEC);
    Tensor reimported;
    REQUIRE(reimported.createShared(DeviceType::CUDA, DataType::U32, shape, reexportedFd) == Result::SUCCESS);
    REQUIRE(close(reexportedFd) == 0);
    REQUIRE(coldImported.sharesStorage(reimported));
    REQUIRE(reimported.buffer().copyFrom(coldImported.buffer()) == Result::SUCCESS);

    Tensor plainCpu;
    REQUIRE(plainCpu.create(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
    Tensor plainCudaMirror;
    if (plainCudaMirror.create(DeviceType::CUDA, plainCpu) == Result::SUCCESS) {
        Tensor sharedCpuOwner;
        REQUIRE(sharedCpuOwner.createShared(DeviceType::CPU, DataType::U32, shape) == Result::SUCCESS);
        I32 cpuFd = -1;
        REQUIRE(sharedCpuOwner.buffer().exportFd(cpuFd) == Result::SUCCESS);
        Tensor sharedCpuImported;
        REQUIRE(sharedCpuImported.createShared(DeviceType::CPU, DataType::U32, shape, cpuFd) == Result::SUCCESS);
        REQUIRE(close(cpuFd) == 0);

        Tensor cudaCpuOwner;
        Tensor cudaCpuImported;
        REQUIRE(cudaCpuOwner.create(DeviceType::CUDA, sharedCpuOwner) == Result::SUCCESS);
        REQUIRE(cudaCpuImported.create(DeviceType::CUDA, sharedCpuImported) == Result::SUCCESS);
        REQUIRE(cudaCpuOwner.sharesStorage(cudaCpuImported));
        REQUIRE(cudaCpuImported.copyFrom(cudaCpuOwner) == Result::SUCCESS);
        REQUIRE(cudaCpuImported.buffer().copyFrom(cudaCpuOwner.buffer()) == Result::SUCCESS);

        Tensor chainedCpuMirror;
        REQUIRE(chainedCpuMirror.create(DeviceType::CPU, cudaCpuImported) == Result::SUCCESS);
        REQUIRE(cudaCpuOwner.sharesStorage(chainedCpuMirror));
        REQUIRE(cudaCpuOwner.copyFrom(chainedCpuMirror) == Result::SUCCESS);
        REQUIRE(chainedCpuMirror.copyFrom(cudaCpuOwner) == Result::SUCCESS);
    }

    const I32 invalidFd = open("/dev/null", O_RDWR | O_CLOEXEC);
    REQUIRE(invalidFd >= 0);
    Buffer invalidBuffer;
    REQUIRE(invalidBuffer.createShared(DeviceType::CUDA, 64, invalidFd) == Result::ERROR);
    REQUIRE(close(invalidFd) == 0);
    REQUIRE_FALSE(invalidBuffer.valid());
}

}  // namespace
