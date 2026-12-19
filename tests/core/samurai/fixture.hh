#ifndef JETSTREAM_TESTS_CORE_SAMURAI_FIXTURE_HH
#define JETSTREAM_TESTS_CORE_SAMURAI_FIXTURE_HH

#include <vector>

#include <jetstream/types.hh>

#include "samurai/spirv/constants.hh"

namespace SamuraiTest {

using namespace Jetstream;

namespace spv = detail::samurai::Spirv::spv;

inline constexpr const char* kDp4aKernel = R"samurai(
(kernel signed_dot
  (workgroup 1 1 1)
  (params
    (a (Buf U32))
    (b (Buf U32))
    (acc (Buf I32))
    (out (MutBuf I32)))
  (let ((i gid.x))
    (store out i (dp4a (load a i) (load b i) (load acc i)))))
)samurai";

inline U64 CountSpirvOpcode(const std::vector<U32>& words, const U16 opcode) {
    U64 total = 0;
    for (U64 i = spv::HeaderWordCount; i < words.size();) {
        const U32 count = words[i] >> spv::WordCountShift;
        if (count == 0 || i + count > words.size()) {
            return total;
        }
        if ((words[i] & spv::OpCodeMask) == opcode) {
            ++total;
        }
        i += count;
    }

    return total;
}

}  // namespace SamuraiTest

#endif  // JETSTREAM_TESTS_CORE_SAMURAI_FIXTURE_HH
