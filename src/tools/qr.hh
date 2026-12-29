#ifndef JETSTREAM_TOOLS_QR_HH
#define JETSTREAM_TOOLS_QR_HH

#include "jetstream/types.hh"

#include <string>
#include <string_view>
#include <vector>

namespace Jetstream {

struct JETSTREAM_API Qr {
    struct Terminal {
        std::string_view title;
        std::string_view hint;
        I32 border = 4;
        bool ansi = false;
    };

    void encode(const std::string& value);
    std::string format(const Terminal& terminal) const;
    void print(const Terminal& terminal) const;

    std::vector<U8> data;
    I32 width = 0;

 private:
    std::string text;
};

}  // namespace Jetstream

#endif  // JETSTREAM_TOOLS_QR_HH
