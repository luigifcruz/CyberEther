#ifndef JETSTREAM_VIEWPORT_GLFW_BROWSER_WHEEL_HH
#define JETSTREAM_VIEWPORT_GLFW_BROWSER_WHEEL_HH

#include <memory>

#include "jetstream/types.hh"

namespace Jetstream::Viewport {

class BrowserWheel {
 public:
    BrowserWheel();
    ~BrowserWheel();

    BrowserWheel(const BrowserWheel&) = delete;
    BrowserWheel& operator=(const BrowserWheel&) = delete;

    bool take(Extent2D<F32>& delta);

 private:
    struct State;

    std::unique_ptr<State> state;
};

}  // namespace Jetstream::Viewport

#endif
