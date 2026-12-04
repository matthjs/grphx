#include "app.hpp"

#include "core/log.hpp"

#include <SDL3/SDL_main.h>

#include <charconv>
#include <exception>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

namespace
{

void printUsage()
{
    std::println(
        "Usage: grphx [options]\n"
        "  --no-validation       disable Vulkan validation layers\n"
        "  --validation          enable Vulkan validation layers\n"
        "  --sync-validation     also validate synchronization (barriers; slow)\n"
        "  --frames <n>          quit after n frames\n"
        "  --capture <file.png>  save the last frame as a PNG (implies --frames 60 if not set)\n"
        "  --frame-log <file.csv> write every frame's timings (CPU steps and GPU)\n"
        "  --dev                 start with dev mode open\n"
        "  --autopilot           the player runs and jumps on its own (testing)\n"
        "  --emote <name>        play this emote once the player stands (testing)\n"
        "  --camera-distance <m> initial camera distance, 0 = first person\n"
        "  --camera-yaw <deg>    initial camera heading\n"
        "  --debug-view <n>      1 normals, 2 distance, 3 shadows, 4 ambient occlusion,\n"
        "                        5 cloud shadows, 6 white furnace, 7 bounce light,\n"
        "                        8 motion vectors\n"
        "  --no-taa              no anti-aliasing\n"
        "  --taa-box             TAA clips history against a box, not the k-DOP\n"
        "  --render-scale <s>    render the scene at s (0.25 to 1) of the window's size\n"
        "  --dlss <mode>         NVIDIA DLSS: dlaa, quality, balanced, performance, ultra\n"
        "  --dlss-preset <p>     DLSS network: recommended, j, k, l, m\n"
        "  --shading <n>         0 soft, 1 toon, 2 Lambert, 3 PBR, 4 retro (90s)\n"
        "  --sun-elevation <deg> initial sun height above the horizon\n"
        "  --fixed-timestep      advance exactly 1/60 s per frame (reproducible captures)\n"
        "  --display <n>         open on display n (1 = first; default: the primary display)\n"
        "  --async-compute       run passes marked async on a second queue, if there is one\n"
        "  --no-async-compute    run every pass on the graphics queue\n"
        "  --no-pass-culling     record passes even if nothing uses their results\n"
        "  --full-barriers       a full barrier before every pass (debugging)\n"
        "  --no-aliasing         give every transient image memory of its own\n"
        "  --start-at-landmark   start next to the tea table\n"
        "  --start-at-mirror     start facing the tea hill mirror\n"
        "  --start-at-testbed    start in front of the material test bed\n"
        "  --start-at-lake       start on the lake shore\n"
        "  --start-at-parkour    start at the meadow's wall-running course\n"
        "  --level <name>        start in this level: meadow, parkour\n"
        "  --no-vsync            render as fast as possible (for measuring)\n"
        "  --character <name>    start as this character (models in assets/, assets/private/)\n"
        "  --borderless          start in borderless fullscreen\n"
        "  --fullscreen          start in exclusive fullscreen");
}

// Position of `value` among `names`, for options that take one of a few words.
std::optional<int> indexOf(std::string_view value, std::initializer_list<std::string_view> names)
{
    int index = 0;
    for (std::string_view const name : names)
    {
        if (name == value)
            return index;
        ++index;
    }
    return std::nullopt;
}

} // namespace

int main(int argc, char **argv)
try
{
    grphx::AppOptions options;
#ifdef NDEBUG
    options.validation = false;
#endif

    auto const argCount = static_cast<size_t>(argc);
    for (size_t idx = 1; idx < argCount; ++idx)
    {
        std::string_view const arg = argv[idx];
        bool const hasValue = idx + 1 < argCount;
        if (arg == "--no-validation")
            options.validation = false;
        else if (arg == "--validation")
            options.validation = true;
        else if (arg == "--sync-validation")
            options.syncValidation = true;
        else if (arg == "--frames" and hasValue)
        {
            std::string_view const value = argv[++idx];
            uint64_t frames = 0;
            std::from_chars(value.data(), value.data() + value.size(), frames);
            options.frameLimit = frames;
        }
        else if (arg == "--dev")
            options.devModeVisible = true;
        else if (arg == "--no-vsync")
            options.vsync = false;
        else if (arg == "--borderless")
            options.windowMode = grphx::WindowMode::Borderless;
        else if (arg == "--fullscreen")
            options.windowMode = grphx::WindowMode::Fullscreen;
        else if (arg == "--start-at-landmark")
            options.startAtLandmark = true;
        else if (arg == "--start-at-mirror")
            options.startAtMirror = true;
        else if (arg == "--start-at-testbed")
            options.startAtTestBed = true;
        else if (arg == "--start-at-lake")
            options.startAtLake = true;
        else if (arg == "--start-at-parkour")
            options.startAtParkour = true;
        else if (arg == "--level" and hasValue)
        {
            std::optional<int> const level = indexOf(argv[++idx], {"meadow", "parkour"});
            if (not level)
            {
                printUsage();
                return 1;
            }
            options.level = static_cast<grphx::Level>(*level);
        }
        else if (arg == "--autopilot")
            options.autopilot = true;
        else if (arg == "--emote" and hasValue)
            options.emote = argv[++idx];
        else if (arg == "--debug-view" and hasValue)
            options.debugView = std::stoi(std::string(argv[++idx]));
        else if (arg == "--shading" and hasValue)
            options.shadingStyle = std::stoi(std::string(argv[++idx]));
        else if (arg == "--display" and hasValue)
            options.display = std::stoi(std::string(argv[++idx]));
        else if (arg == "--async-compute")
            options.asyncCompute = true;
        else if (arg == "--no-async-compute")
            options.asyncCompute = false;
        else if (arg == "--no-pass-culling")
            options.passCulling = false;
        else if (arg == "--full-barriers")
            options.fullBarriers = true;
        else if (arg == "--no-aliasing")
            options.aliasing = false;
        else if (arg == "--no-taa")
            options.taa = false;
        else if (arg == "--taa-box")
            options.taaBoxClipping = true;
        else if (arg == "--render-scale" and hasValue)
            options.renderScale = std::stof(std::string(argv[++idx]));
        else if (arg == "--dlss" and hasValue)
        {
            options.dlssMode =
                indexOf(argv[++idx], {"dlaa", "quality", "balanced", "performance", "ultra"});
            if (not options.dlssMode)
            {
                printUsage();
                return 1;
            }
        }
        else if (arg == "--dlss-preset" and hasValue)
        {
            options.dlssPreset = indexOf(argv[++idx], {"recommended", "j", "k", "l", "m"});
            if (not options.dlssPreset)
            {
                printUsage();
                return 1;
            }
        }
        else if (arg == "--fixed-timestep")
            options.fixedTimestep = true;
        else if (arg == "--sun-elevation" and hasValue)
            options.sunElevation = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-distance" and hasValue)
            options.cameraDistance = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-yaw" and hasValue)
            options.cameraYaw = std::stof(std::string(argv[++idx]));
        else if (arg == "--character" and hasValue)
            options.character = argv[++idx];
        else if (arg == "--capture" and hasValue)
            options.capturePath = argv[++idx];
        else if (arg == "--frame-log" and hasValue)
            options.frameLog = argv[++idx];
        else
        {
            printUsage();
            return arg == "--help" ? 0 : 1;
        }
    }
    if (options.capturePath and not options.frameLimit)
        options.frameLimit = 60;

    return grphx::run(options);
}
catch (std::exception const &error)
{
    try
    {
        grphx::log::error("{}", error.what());
        return 1;
    }
    catch (...)
    {
        return 1; // Even if reporting the error failed, return a failure status.
    }
}
