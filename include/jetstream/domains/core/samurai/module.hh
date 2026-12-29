#ifndef JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_HH
#define JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_HH

#include <string>
#include <vector>

#include "jetstream/module.hh"

namespace Jetstream::Modules {

struct Samurai : public Module::Config {
    struct TensorSpec {
        std::string shape = "[1]";
        std::string axes = "";
        std::string dtype = "F32";

        bool operator==(const TensorSpec&) const = default;

        JST_SERDES(shape, axes, dtype);
    };

    std::string source = "editor";
    std::string code = R"samurai((kernel main
  (workgroup 256 1 1)
  (spec (IN0_N U64) (OUT0_N U64) (T Type))
  (params
    (input  (Buf T))
    (output (MutBuf T)))
  (let ((idx gid.x))
    (when (and (< idx IN0_N) (< idx OUT0_N))
      (store output idx (load input idx))))))samurai";
    std::string file;
    U64 inputCount = 1;
    U64 outputCount = 1;
    std::vector<TensorSpec> outputTensorSpecs;
    U64 workItemCount = 0;

    JST_MODULE_TYPE(samurai);
    JST_MODULE_PARAMS(source, code, file, inputCount, outputCount,
                      outputTensorSpecs, workItemCount);
};

}  // namespace Jetstream::Modules

#endif  // JETSTREAM_DOMAINS_CORE_SAMURAI_MODULE_HH
