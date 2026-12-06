#include "app.hpp"

#include "anim/model_check.hpp"
#include "anim/model_report.hpp"
#include "anim/motion_check.hpp"
#include "anim/pose_check.hpp"
#include "core/log.hpp"

#include <SDL3/SDL_main.h>
#include <glm/glm.hpp>

#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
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
        "  --record <folder>     save every frame as a numbered PNG there (for a video; use\n"
        "                        with --frames and --fixed-timestep)\n"
        "  --frame-log <file.csv> write every frame's timings (CPU steps and GPU)\n"
        "  --dev                 start with dev mode open\n"
        "  --autopilot           the player runs and jumps on its own (testing)\n"
        "  --emote <name>        play this emote once the player stands (testing)\n"
        "  --contact-sheet <file.png>  with --emote: save its frames from the front and side as\n"
        "                        one image, then quit\n"
        "  --model-sheet <file.png>  save the character (see --character) standing and its face,\n"
        "                        each from four sides, as one image, then quit\n"
        "  --show-bindings       colour characters by the body regions their garments\n"
        "                        bind to\n"
        "  --sheet-moments <n>   moments of the emote on the contact sheet (default 8)\n"
        "  --sheet-angle <deg>   the contact sheet's second row: degrees from the front towards\n"
        "                        the character's right (default 90, the side; 180 the back)\n"
        "  --sheet-zoom <x>      frame the contact or model sheet closer (2: twice as close)\n"
        "  --sheet-elevation <deg>  look down on the sheet's subject from this height (60: from\n"
        "                        above, for floor poses)\n"
        "  --check-emote <name>  check emotes (\"all\" for every one) for sliding feet, limbs in\n"
        "                        the body or ground, balance, snaps; print a report and quit\n"
        "  --inspect-model <name>  describe a model (a path, or the start of a file name in\n"
        "                        assets/): bones, meshes, materials, textures; quit\n"
        "  --check-model <name>  check models for broken weights and bones, missing expressions,\n"
        "                        stretching skin, hair in the body; print a report and quit\n"
        "  --check-pose <emote>  with --character: pose it at a moment of the emote and measure\n"
        "                        its limbs, skin in the ground or other limbs, and clothing in\n"
        "                        the skin or spread on the ground; print a report and quit\n"
        "  --pose-time <s>       the moment (default: the emote's middle)\n"
        "  --pose-save <file.json>  save the measures, to compare after a change\n"
        "  --pose-compare <file.json>  show each measure's change from the saved one\n"
        "  --camera-distance <m> initial camera distance, 0 = first person\n"
        "  --camera-yaw <deg>    initial camera heading\n"
        "  --camera-pitch <deg>  initial camera pitch (negative looks down)\n"
        "  --camera-pan <x,y>    initial camera pan in metres: right, up (as Alt + mouse)\n"
        "  --debug-view <n>      1 normals, 2 distance, 3 shadows, 4 ambient occlusion,\n"
        "                        5 cloud shadows, 6 white furnace, 7 bounce light,\n"
        "                        8 motion vectors\n"
        "  --no-taa              no anti-aliasing\n"
        "  --taa-box             TAA clips history against a box, not the k-DOP\n"
        "  --render-scale <s>    render the scene at s (0.25 to 1) of the window's size\n"
        "  --dlss <mode>         NVIDIA DLSS: dlaa, quality, balanced, performance, ultra\n"
        "  --dlss-preset <p>     DLSS network: recommended, j, k, l, m\n"
        "  --metalfx <mode>      macOS MetalFX: temporal (Quality), dlaa, balanced,\n"
        "                        performance, spatial\n"
        "  --shading <n>         0 soft, 1 toon, 2 Lambert, 3 PBR, 4 retro (90s)\n"
        "  --sun-elevation <deg> initial sun height above the horizon\n"
        "  --fixed-timestep      advance exactly 1/60 s per frame (reproducible captures)\n"
        "  --no-grass            start without grass, so it hides nothing in recordings\n"
        "  --hidden              render into a hidden window (captures and sheets only)\n"
        "  --simple-animation    crossfades, no foot placement, body reach or stride warping\n"
        "  --garments <mode>     springs (default); bone-cloth and mesh-cloth switch the\n"
        "                        same way but currently use the springs\n"
        "  --upper-size <size>   initial upper soft tissue size (0.5 to 3, default 1)\n"
        "  --lower-size <size>   initial lower soft tissue size (0.5 to 3, default 1)\n"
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

// "x,y" (or just "x", with y = 0) as a vector.
glm::vec2 parsePair(std::string const &text)
{
    size_t const comma = text.find(',');
    float const second = comma == std::string::npos ? 0.0f : std::stof(text.substr(comma + 1));
    return {std::stof(text), second};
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
    grphx::log::info("grphx: built {} {}", __DATE__, __TIME__);
    grphx::AppOptions options;
    std::optional<std::string> checkEmote;   // --check-emote: report on emotes instead of playing
    std::optional<std::string> inspectModel; // --inspect-model: report on models instead
    std::optional<std::string> checkModel;   // --check-model: check models instead
    std::optional<grphx::PoseCheckOptions> checkPose; // --check-pose: measure one pose instead
    std::optional<float> poseTime;
    std::optional<std::filesystem::path> poseSave;
    std::optional<std::filesystem::path> poseCompare;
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
        else if (arg == "--contact-sheet" and hasValue)
            options.contactSheet = argv[++idx];
        else if (arg == "--model-sheet" and hasValue)
            options.modelSheet = argv[++idx];
        else if (arg == "--show-bindings")
            options.showBindings = true;
        else if (arg == "--sheet-moments" and hasValue)
            options.sheetMoments = std::stoul(std::string(argv[++idx]));
        else if (arg == "--sheet-angle" and hasValue)
            options.sheetAngle = std::stof(std::string(argv[++idx]));
        else if (arg == "--sheet-zoom" and hasValue)
            options.sheetZoom = std::stof(std::string(argv[++idx]));
        else if (arg == "--sheet-elevation" and hasValue)
            options.sheetElevation = std::stof(std::string(argv[++idx]));
        else if (arg == "--check-emote" and hasValue)
            checkEmote = argv[++idx];
        else if (arg == "--inspect-model" and hasValue)
            inspectModel = argv[++idx];
        else if (arg == "--check-model" and hasValue)
            checkModel = argv[++idx];
        else if (arg == "--check-pose" and hasValue)
            checkPose.emplace().emote = argv[++idx];
        else if (arg == "--pose-time" and hasValue)
            poseTime = std::stof(std::string(argv[++idx]));
        else if (arg == "--pose-save" and hasValue)
            poseSave = argv[++idx];
        else if (arg == "--pose-compare" and hasValue)
            poseCompare = argv[++idx];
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
        else if (arg == "--metalfx" and hasValue)
        {
            std::string_view const mode = argv[++idx];
            options.metalFxMode = 0; // temporal
            options.metalFxScale = 0.67f;
            if (mode == "spatial")
                options.metalFxMode = 1;
            else if (mode == "temporal" or mode == "quality")
                options.metalFxScale = 0.67f;
            else if (mode == "balanced")
                options.metalFxScale = 0.58f;
            else if (mode == "performance")
                options.metalFxScale = 0.5f;
            else if (mode == "dlaa")
                options.metalFxScale = 1.0f;
            else
            {
                printUsage();
                return 1;
            }
        }
        else if (arg == "--fixed-timestep")
            options.fixedTimestep = true;
        else if (arg == "--no-grass")
            options.noGrass = true;
        else if (arg == "--hidden")
            options.hiddenWindow = true;
        else if (arg == "--simple-animation")
            options.simpleAnimation = true;
        else if (arg == "--garments" and hasValue)
        {
            std::optional<int> const mode =
                indexOf(argv[++idx], {"springs", "bone-cloth", "mesh-cloth"});
            if (not mode)
            {
                grphx::log::error("--garments expects springs, bone-cloth or mesh-cloth");
                return 1;
            }
            options.garments = static_cast<grphx::GarmentMotion>(*mode);
        }
        else if ((arg == "--upper-size" or arg == "--lower-size") and hasValue)
        {
            std::string_view const value = argv[++idx];
            float size = 0.0f;
            auto const [end, error] = std::from_chars(value.begin(), value.end(), size);
            if (error != std::errc{} or end != value.end() or not std::isfinite(size) or
                size < grphx::kSlimmestTissue or size > grphx::kFullestTissue)
            {
                grphx::log::error("{} needs a size from 0.5 to 3", arg);
                return 1;
            }
            float &setting =
                arg == "--upper-size" ? options.softTissue.upper : options.softTissue.lower;
            setting = size;
        }
        else if (arg == "--sun-elevation" and hasValue)
            options.sunElevation = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-distance" and hasValue)
            options.cameraDistance = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-yaw" and hasValue)
            options.cameraYaw = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-pitch" and hasValue)
            options.cameraPitch = std::stof(std::string(argv[++idx]));
        else if (arg == "--camera-pan" and hasValue)
            options.cameraPan = parsePair(argv[++idx]);
        else if (arg == "--character" and hasValue)
            options.character = argv[++idx];
        else if (arg == "--capture" and hasValue)
            options.capturePath = argv[++idx];
        else if (arg == "--record" and hasValue)
            options.recordFolder = argv[++idx];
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
    if (options.recordFolder)
        std::filesystem::create_directories(*options.recordFolder);
    if (checkModel) // needs no window: the models are posed and measured on the CPU
        return grphx::checkModels(*checkModel, options.garments) == 0 ? 0 : 1;
    if (inspectModel) // needs no window: the files are read and described
    {
        std::vector<std::filesystem::path> const models = grphx::findModels(*inspectModel);
        if (models.empty())
            grphx::log::error("No model file is or starts with {}", *inspectModel);
        bool readable = not models.empty();
        for (std::filesystem::path const &model : models)
            readable = grphx::printModelReport(model) and readable;
        return readable ? 0 : 1;
    }
    if (checkPose) // needs no window: the character is posed and measured
    {
        if (not options.character)
        {
            grphx::log::error("--check-pose needs --character <name>");
            return 1;
        }
        checkPose->character = *options.character;
        checkPose->garments = options.garments;
        checkPose->time = poseTime;
        checkPose->save = std::move(poseSave);
        checkPose->compare = std::move(poseCompare);
        return grphx::checkPose(*checkPose) == 0 ? 0 : 1;
    }
    if (checkEmote) // needs no window: the emotes are baked and measured
        return grphx::checkEmotes(*checkEmote) == 0 ? 0 : 1;
    if (options.contactSheet and not options.emote)
    {
        grphx::log::error("--contact-sheet needs --emote <name>");
        return 1;
    }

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
