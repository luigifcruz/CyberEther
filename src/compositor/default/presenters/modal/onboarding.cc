#include "onboarding.hh"

namespace Jetstream {

OnboardingModalPresenter::OnboardingModalPresenter(const PresenterContext& context) : context(context) {}

OnboardingView::Config OnboardingModalPresenter::build() const {
    const auto enqueue = context.callbacks.enqueueMail;
    const auto onDismiss = [enqueue]() {
        enqueue(MailDismissOnboarding{});
    };

    if (context.state.modal.onboardingPage == OnboardingPage::Welcome) {
        return OnboardingView::Config{
            .icon = ICON_LC_ROCKET,
            .title = "Welcome to CyberEther",
            .subtitle = "The best workspace for building accelerated signal processing pipelines.",
            .action = "Get Started",
            .version = Release,
            .features = Basics(),
            .sections = {{"Getting Started", "gallery_green", Basics()}},
            .onDismiss = onDismiss,
        };
    }

    return OnboardingView::Config{
        .icon = ICON_LC_SPARKLES,
        .title = "What's New",
        .subtitle = "See what changed in the latest release of CyberEther.",
        .action = "Continue",
        .version = Release,
        .features = Highlights(),
        .sections = Sections(),
        .onDismiss = onDismiss,
    };
}

std::vector<OnboardingView::Feature> OnboardingModalPresenter::Basics() {
    return {
        {ICON_LC_LAYOUT_GRID, "Start from the gallery",
         "Dozens of ready-to-go examples are waiting in the Start tab for you to try, tweak, and learn from.",
         "gallery_purple"},
        {ICON_LC_BOXES, "Build your own",
         "Press New Flowgraph in the Start tab, double-click the canvas to add a block, "
         "then drag from an output to an input to connect it.",
         "gallery_cyan"},
        {ICON_LC_WAND_SPARKLES, "Ask the assistant",
         "Describe the flowgraph you want or ask it anything. It is fully optional and can be enabled in Settings.",
         "gallery_green"},
        {ICON_LC_BOOK_OPEN, "Read the docs",
         "The full documentation is built right in. "
         "Press the help button in the titlebar to open it in its own tab.",
         "gallery_orange"},
    };
}

std::vector<OnboardingView::Feature> OnboardingModalPresenter::Highlights() {
    return {
        {ICON_LC_CAST, "Remote, rebuilt from zero",
         "Remote sharing now matches the viewer's window size, streams audio, and syncs the clipboard. "
         "It also encodes on the GPU when your hardware supports it.",
         "gallery_cyan"},
        {ICON_LC_CPU, "Samurai GPU kernels",
         "An experimental way to run blocks on CUDA and Vulkan, compiled from a single kernel source.",
         "gallery_purple"},
        {ICON_LC_LINK, "Open from links",
         "Links starting with cyberether:// open gallery flowgraphs and plugins right in the app.",
         "gallery_green"},
        {ICON_LC_MONITOR_COG, "Choose your GPU",
         "Pick which graphics card CyberEther uses in Settings, handy on laptops with two GPUs.",
         "gallery_orange"},
    };
}

std::vector<OnboardingView::Section> OnboardingModalPresenter::Sections() {
    return {
        {"New Features", "gallery_green", Highlights()},
        {"Improvements",
         "gallery_cyan",
         {
             {ICON_LC_BUG, "One-click reports",
              "Click the icon on a block with an error to report the problem right away."},
             {ICON_LC_WORKFLOW, "Plugin diagrams",
              "Plugin cards in the gallery now show a flowgraph diagram of what they do."},
             {ICON_LC_SQUARE_DASHED, "Frame boxes",
              "The Frame block can draw labeled boxes sent by the blocks before it."},
             {ICON_LC_ZAP, "Faster CUDA transfers",
              "Buffers on discrete NVIDIA GPUs use pinned memory for quicker copies."},
         }},
    };
}

}  // namespace Jetstream
