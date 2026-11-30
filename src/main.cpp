#include "app.hpp"

#include "core/log.hpp"

#include <SDL3/SDL_main.h>

#include <charconv>
#include <string_view>

namespace {

void printUsage() {
    std::println("Usage: grphx [options]\n"
                 "  --no-validation       disable Vulkan validation layers\n"
                 "  --validation          enable Vulkan validation layers\n"
                 "  --frames <n>          quit after n frames\n"
                 "  --capture <file.png>  save the last frame as a PNG (implies --frames 60 if not set)\n"
                 "  --dev                 start with dev mode open\n"
                 "  --autopilot           the player runs and jumps on its own (testing)");
}

} // namespace

int main(int argc, char** argv) {
    grphx::AppOptions options;
#ifdef NDEBUG
    options.validation = false;
#endif

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--no-validation") {
            options.validation = false;
        } else if (arg == "--validation") {
            options.validation = true;
        } else if (arg == "--frames" && hasValue) {
            const std::string_view value = argv[++i];
            uint64_t frames = 0;
            std::from_chars(value.data(), value.data() + value.size(), frames);
            options.frameLimit = frames;
        } else if (arg == "--dev") {
            options.devModeVisible = true;
        } else if (arg == "--autopilot") {
            options.autopilot = true;
        } else if (arg == "--capture" && hasValue) {
            options.capturePath = argv[++i];
        } else {
            printUsage();
            return arg == "--help" ? 0 : 1;
        }
    }
    if (options.capturePath && !options.frameLimit)
        options.frameLimit = 60;

    return grphx::run(options);
}
