#include "app/command_line.hpp"

#include "anim/model_check.hpp"
#include "anim/model_report.hpp"
#include "anim/motion_check.hpp"
#include "core/log.hpp"

#include <glm/glm.hpp>

#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace
{

size_t constexpr kUsageWidth = 100;

// The command line as it is being parsed; --pose-* arrive in any order, so they wait here until
// --check-pose is known.
struct Parser
{
    grphx::CommandLine                   command;
    std::optional<float>                 poseTime;
    std::optional<std::filesystem::path> poseSave;
    std::optional<std::filesystem::path> poseCompare;
};

// Applies one flag's value to the parser; false means the value was rejected.
using Apply = bool (*)(Parser &parser, std::string_view value);

// One command-line flag: how --help shows it, what it does, and what it sets.
struct Option
{
    std::string_view name;
    std::string_view value; // the value's name in --help, e.g. "n"; empty for a flag
    std::string_view help;
    Apply            apply;
};

struct OptionSection
{
    std::string_view        title;
    std::span<Option const> options;
};

// Parses the whole of `text` as a number, so "12x" is not 12.
template <typename T> bool numberFrom(std::string_view text, T &out)
{
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
    return error == std::errc{} and end == text.data() + text.size();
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

// "x,y" (or just "x", with y = 0) as a vector.
glm::vec2 parsePair(std::string const &text)
{
    size_t const comma = text.find(',');
    float const second = comma == std::string::npos ? 0.0f : std::stof(text.substr(comma + 1));
    return {std::stof(text), second};
}

// Handlers for the common cases, so most flags are one table line.
template <bool grphx::AppOptions::*Field> bool setTrue(Parser &parser, std::string_view)
{
    parser.command.app.*Field = true;
    return true;
}

template <bool grphx::AppOptions::*Field> bool setFalse(Parser &parser, std::string_view)
{
    parser.command.app.*Field = false;
    return true;
}

template <typename T, T grphx::AppOptions::*Field, T Value>
bool setConstant(Parser &parser, std::string_view)
{
    parser.command.app.*Field = Value;
    return true;
}

template <typename T, std::optional<T> grphx::AppOptions::*Field, T Value>
bool setOptionalConstant(Parser &parser, std::string_view)
{
    parser.command.app.*Field = Value;
    return true;
}

template <typename T, std::optional<T> grphx::AppOptions::*Field>
bool setOptional(Parser &parser, std::string_view text)
{
    T value{};
    if (not numberFrom(text, value))
        return false;
    parser.command.app.*Field = value;
    return true;
}

template <typename T, T grphx::AppOptions::*Field>
bool setInto(Parser &parser, std::string_view text)
{
    return numberFrom(text, parser.command.app.*Field);
}

template <std::optional<std::filesystem::path> grphx::AppOptions::*Field>
bool setPath(Parser &parser, std::string_view text)
{
    parser.command.app.*Field = std::filesystem::path(text);
    return true;
}

template <std::optional<std::string> grphx::AppOptions::*Field>
bool setText(Parser &parser, std::string_view text)
{
    parser.command.app.*Field = text;
    return true;
}

template <std::optional<std::string> grphx::CommandLine::*Field>
bool setCheck(Parser &parser, std::string_view text)
{
    parser.command.*Field = text;
    return true;
}

// One of a few words, by its position among them.
template <typename Enum>
bool setWord(std::string_view text, Enum &out, std::initializer_list<std::string_view> names)
{
    std::optional<int> const index = indexOf(text, names);
    if (not index)
        return false;
    out = static_cast<Enum>(*index);
    return true;
}

bool setWord(
    std::string_view text, std::optional<int> &out, std::initializer_list<std::string_view> names)
{
    out = indexOf(text, names);
    return out.has_value();
}

bool setLevel(Parser &parser, std::string_view value)
{
    return setWord(
        value, parser.command.app.level, {"meadow", "parkour", "cloudbreak", "goldenhour"});
}

bool setDlss(Parser &parser, std::string_view value)
{
    return setWord(
        value,
        parser.command.app.dlssMode,
        {"dlaa", "quality", "balanced", "performance", "ultra"});
}

bool setDlssPreset(Parser &parser, std::string_view value)
{
    return setWord(value, parser.command.app.dlssPreset, {"recommended", "j", "k", "l", "m"});
}

// MetalFX takes a mode name and sets the render scale that name implies.
bool setMetalFx(Parser &parser, std::string_view mode)
{
    grphx::AppOptions &options = parser.command.app;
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
        return false;
    return true;
}

bool setCameraPan(Parser &parser, std::string_view value)
{
    parser.command.app.cameraPan = parsePair(std::string(value));
    return true;
}

bool setGarments(Parser &parser, std::string_view value)
{
    if (value != "springs")
        return false;
    parser.command.app.garments = grphx::GarmentMotion::Springs;
    return true;
}

bool setTissue(std::string_view text, float &size)
{
    return numberFrom(text, size) and std::isfinite(size) and size >= grphx::kSlimmestTissue and
        size <= grphx::kFullestTissue;
}

bool setUpperSize(Parser &parser, std::string_view value)
{
    return setTissue(value, parser.command.app.softTissue.upper);
}

bool setLowerSize(Parser &parser, std::string_view value)
{
    return setTissue(value, parser.command.app.softTissue.lower);
}

bool setCheckPose(Parser &parser, std::string_view value)
{
    parser.command.checkPose.emplace().emote = value;
    return true;
}

bool setPoseTime(Parser &parser, std::string_view value)
{
    float time = 0.0f;
    if (not numberFrom(value, time))
        return false;
    parser.poseTime = time;
    return true;
}

bool setPoseSave(Parser &parser, std::string_view value)
{
    parser.poseSave = std::filesystem::path(value);
    return true;
}

bool setPoseCompare(Parser &parser, std::string_view value)
{
    parser.poseCompare = std::filesystem::path(value);
    return true;
}

using grphx::AppOptions;
using grphx::CommandLine;

Option const kWindowOptions[] = {
    {"--no-validation", "", "disable Vulkan validation layers", setFalse<&AppOptions::validation>},
    {"--validation", "", "enable Vulkan validation layers", setTrue<&AppOptions::validation>},
    {"--sync-validation",
     "",
     "also validate synchronization (barriers; slow)",
     setTrue<&AppOptions::syncValidation>},
    {"--no-vsync", "", "render as fast as possible (for measuring)", setFalse<&AppOptions::vsync>},
    {"--borderless",
     "",
     "start in borderless fullscreen",
     setConstant<grphx::WindowMode, &AppOptions::windowMode, grphx::WindowMode::Borderless>},
    {"--fullscreen",
     "",
     "start in exclusive fullscreen",
     setConstant<grphx::WindowMode, &AppOptions::windowMode, grphx::WindowMode::Fullscreen>},
    {"--display",
     "n",
     "open on display n (1 = first; default: the primary display)",
     setOptional<int, &AppOptions::display>},
    {"--frames", "n", "quit after n frames", setOptional<uint64_t, &AppOptions::frameLimit>},
    {"--capture",
     "file.png",
     "save the last frame as a PNG (implies --frames 60 if not set)",
     setPath<&AppOptions::capturePath>},
    {"--record",
     "folder",
     "save every frame as a numbered PNG there (for a video; use with --frames and "
     "--fixed-timestep)",
     setPath<&AppOptions::recordFolder>},
    {"--frame-log",
     "file.csv",
     "write every frame's timings (CPU steps and GPU)",
     setPath<&AppOptions::frameLog>},
    {"--offscreen",
     "",
     "benchmark without display presentation (requires --frames)",
     setTrue<&AppOptions::offscreen>},
    {"--hidden",
     "",
     "render into a hidden window (captures and sheets only)",
     setTrue<&AppOptions::hiddenWindow>},
    {"--fixed-timestep",
     "",
     "advance exactly 1/60 s per frame (reproducible captures)",
     setTrue<&AppOptions::fixedTimestep>},
    {"--no-grass",
     "",
     "start without grass, so it hides nothing in recordings",
     setTrue<&AppOptions::noGrass>},
};

Option const kPlayerOptions[] = {
    {"--dev", "", "start with dev mode open", setTrue<&AppOptions::devModeVisible>},
    {"--autopilot",
     "",
     "the player runs and jumps on its own (testing)",
     setTrue<&AppOptions::autopilot>},
    {"--emote",
     "name",
     "play this emote once the player stands (testing)",
     setText<&AppOptions::emote>},
    {"--character",
     "name",
     "start as this character (models in assets/, assets/private/)",
     setText<&AppOptions::character>},
    {"--level", "name", "start in this level: meadow, parkour, cloudbreak, goldenhour", setLevel},
    {"--checkpoint",
     "n",
     "start at checkpoint n of the level's course (1 = first)",
     setOptional<uint64_t, &AppOptions::checkpoint>},
    {"--start-at-landmark",
     "",
     "start next to the tea table",
     setTrue<&AppOptions::startAtLandmark>},
    {"--start-at-mirror",
     "",
     "start facing the tea hill mirror",
     setTrue<&AppOptions::startAtMirror>},
    {"--start-at-testbed",
     "",
     "start in front of the material test bed",
     setTrue<&AppOptions::startAtTestBed>},
    {"--start-at-lake", "", "start on the lake shore", setTrue<&AppOptions::startAtLake>},
    {"--start-at-parkour",
     "",
     "start at the meadow's wall-running course",
     setTrue<&AppOptions::startAtParkour>},
};

Option const kCameraOptions[] = {
    {"--camera-distance",
     "m",
     "initial camera distance, 0 = first person",
     setOptional<float, &AppOptions::cameraDistance>},
    {"--camera-yaw", "deg", "initial camera heading", setOptional<float, &AppOptions::cameraYaw>},
    {"--camera-pitch",
     "deg",
     "initial camera pitch (negative looks down)",
     setOptional<float, &AppOptions::cameraPitch>},
    {"--camera-pan",
     "x,y",
     "initial camera pan in metres: right, up (as Alt + mouse)",
     setCameraPan},
};

Option const kSheetOptions[] = {
    {"--contact-sheet",
     "file.png",
     "with --emote: save its frames from the front and side as one image, then quit",
     setPath<&AppOptions::contactSheet>},
    {"--model-sheet",
     "file.png",
     "save the character (see --character) standing and its face, each from four sides, as "
     "one image, then quit",
     setPath<&AppOptions::modelSheet>},
    {"--sheet-moments",
     "n",
     "moments of the emote on the contact sheet (default 8)",
     setInto<size_t, &AppOptions::sheetMoments>},
    {"--sheet-angle",
     "deg",
     "the contact sheet's second row: degrees from the front towards the character's right "
     "(default 90, the side; 180 the back)",
     setInto<float, &AppOptions::sheetAngle>},
    {"--sheet-zoom",
     "x",
     "frame the contact or model sheet closer (2: twice as close)",
     setInto<float, &AppOptions::sheetZoom>},
    {"--sheet-elevation",
     "deg",
     "look down on the sheet's subject from this height (60: from above, for floor poses)",
     setInto<float, &AppOptions::sheetElevation>},
    {"--show-bindings",
     "",
     "colour characters by the body regions their garments bind to",
     setTrue<&AppOptions::showBindings>},
};

Option const kRenderOptions[] = {
    {"--debug-view",
     "n",
     "1 normals, 2 distance, 3 shadows, 4 ambient occlusion, 5 cloud shadows, 6 white "
     "furnace, 7 bounce light, 8 motion vectors",
     setOptional<int, &AppOptions::debugView>},
    {"--shading",
     "n",
     "0 soft, 1 toon, 2 Lambert, 3 PBR, 4 retro (90s)",
     setOptional<int, &AppOptions::shadingStyle>},
    {"--sun-elevation",
     "deg",
     "initial sun height above the horizon",
     setOptional<float, &AppOptions::sunElevation>},
    {"--no-taa", "", "no anti-aliasing", setFalse<&AppOptions::taa>},
    {"--taa-box",
     "",
     "TAA clips history against a box, not the k-DOP",
     setTrue<&AppOptions::taaBoxClipping>},
    {"--render-scale",
     "s",
     "render the scene at s (0.25 to 1) of the window's size",
     setOptional<float, &AppOptions::renderScale>},
    {"--dlss", "mode", "NVIDIA DLSS: dlaa, quality, balanced, performance, ultra", setDlss},
    {"--dlss-preset", "p", "DLSS network: recommended, j, k, l, m", setDlssPreset},
    {"--metalfx",
     "mode",
     "macOS MetalFX: temporal (Quality), dlaa, balanced, performance, spatial",
     setMetalFx},
    {"--async-compute",
     "",
     "run passes marked async on a second queue, if there is one",
     setOptionalConstant<bool, &AppOptions::asyncCompute, true>},
    {"--no-async-compute",
     "",
     "run every pass on the graphics queue",
     setOptionalConstant<bool, &AppOptions::asyncCompute, false>},
    {"--no-pass-culling",
     "",
     "record passes even if nothing uses their results",
     setFalse<&AppOptions::passCulling>},
    {"--full-barriers",
     "",
     "a full barrier before every pass (debugging)",
     setTrue<&AppOptions::fullBarriers>},
    {"--no-aliasing",
     "",
     "give every transient image memory of its own",
     setFalse<&AppOptions::aliasing>},
    {"--simple-animation",
     "",
     "crossfades, no foot placement, body reach or stride warping",
     setTrue<&AppOptions::simpleAnimation>},
    {"--garments", "mode", "springs (the only method; kept for future methods)", setGarments},
    {"--upper-size", "size", "initial upper soft tissue size (0.5 to 3, default 1)", setUpperSize},
    {"--lower-size", "size", "initial lower soft tissue size (0.5 to 3, default 1)", setLowerSize},
};

Option const kCheckOptions[] = {
    {"--check-emote",
     "name",
     "check emotes (\"all\" for every one) for sliding feet, limbs in the body or ground, "
     "balance, snaps; print a report and quit",
     setCheck<&CommandLine::checkEmote>},
    {"--inspect-model",
     "name",
     "describe a model (a path, or the start of a file name in assets/): bones, meshes, "
     "materials, textures; quit",
     setCheck<&CommandLine::inspectModel>},
    {"--check-model",
     "name",
     "check models for broken weights and bones, missing expressions, stretching skin, hair "
     "in the body; print a report and quit",
     setCheck<&CommandLine::checkModel>},
    {"--check-pose",
     "emote",
     "with --character: pose it at a moment of the emote and measure its limbs, skin in the "
     "ground or other limbs, and clothing in the skin or spread on the ground; print a "
     "report and quit",
     setCheckPose},
    {"--pose-time", "s", "the moment (default: the emote's middle)", setPoseTime},
    {"--pose-save", "file.json", "save the measures, to compare after a change", setPoseSave},
    {"--pose-compare",
     "file.json",
     "show each measure's change from the saved one",
     setPoseCompare},
};

OptionSection const kSections[] = {
    {"Window and the frame loop", kWindowOptions},
    {"Where the player starts and what it does", kPlayerOptions},
    {"The camera", kCameraOptions},
    {"Contact and model sheets", kSheetOptions},
    {"Rendering", kRenderOptions},
    {"Checks that need no window", kCheckOptions},
};

// "--name <value>", as --help shows an option.
std::string optionLabel(Option const &option)
{
    if (option.value.empty())
        return std::string(option.name);
    return std::format("{} <{}>", option.name, option.value);
}

// The widest label, so every help text starts in the same column.
size_t widestLabel()
{
    size_t width = 0;
    for (OptionSection const &section : kSections)
        for (Option const &option : section.options)
        {
            size_t const size = optionLabel(option).size();
            if (size > width)
                width = size;
        }
    return width;
}

// One --help row: the label, then the help text wrapped at kUsageWidth, continuation lines lined
// up under the help text.
void printUsageLine(Option const &option, size_t labelWidth)
{
    if (option.help.empty())
    {
        std::println("  {}", optionLabel(option));
        return;
    }
    std::string line = std::format("  {:<{}}  ", optionLabel(option), labelWidth);
    size_t const helpColumn = line.size();
    std::string_view help = option.help;
    while (true)
    {
        size_t const room = kUsageWidth - line.size();
        if (help.size() <= room)
        {
            line += help;
            break;
        }
        size_t take = help.rfind(' ', room);
        if (take == std::string_view::npos) // the next word alone is longer than the room
            take = help.find(' ');
        if (take == std::string_view::npos) // and it is the last word
        {
            line += help;
            break;
        }
        line += help.substr(0, take);
        help.remove_prefix(take + 1);
        std::println("{}", line);
        line.assign(helpColumn, ' ');
    }
    std::println("{}", line);
}

void printUsage()
{
    std::println("Usage: grphx [options]");
    size_t const labelWidth = widestLabel();
    for (OptionSection const &section : kSections)
    {
        std::println("\n{}:", section.title);
        for (Option const &option : section.options)
            printUsageLine(option, labelWidth);
    }
}

Option const *findOption(std::string_view name)
{
    for (OptionSection const &section : kSections)
        for (Option const &option : section.options)
            if (option.name == name)
                return &option;
    return nullptr;
}

} // namespace

namespace grphx
{

std::expected<CommandLine, int> parseCommandLine(int argc, char **argv)
{
    Parser parser;
#ifdef NDEBUG
    parser.command.app.validation = false;
#endif

    auto const argCount = static_cast<size_t>(argc);
    for (size_t idx = 1; idx < argCount; ++idx)
    {
        std::string_view const arg = argv[idx];
        if (arg == "--help")
        {
            printUsage();
            return std::unexpected(0);
        }
        Option const *const option = findOption(arg);
        if (not option)
        {
            log::error("Unknown option {}; run --help for the options", arg);
            return std::unexpected(1);
        }
        std::string_view value;
        if (not option->value.empty())
        {
            if (idx + 1 == argCount)
            {
                log::error("{} needs a value", arg);
                return std::unexpected(1);
            }
            value = argv[++idx];
        }
        if (not option->apply(parser, value))
        {
            log::error("{} does not accept \"{}\"", arg, value);
            return std::unexpected(1);
        }
    }

    // A pose check measures a character, so it needs the character given on the command line.
    if (parser.command.checkPose)
    {
        if (not parser.command.app.character)
        {
            log::error("--check-pose needs --character <name>");
            return std::unexpected(1);
        }
        PoseCheckOptions &checkPose = *parser.command.checkPose;
        checkPose.character = *parser.command.app.character;
        checkPose.time = parser.poseTime;
        checkPose.save = std::move(parser.poseSave);
        checkPose.compare = std::move(parser.poseCompare);
    }
    return std::move(parser.command);
}

int runCommand(CommandLine const &command)
{
    if (command.checkModel) // needs no window: the models are posed and measured on the CPU
        return checkModels(*command.checkModel) == 0 ? 0 : 1;
    if (command.inspectModel) // needs no window: the files are read and described
    {
        std::vector<std::filesystem::path> const models = findModels(*command.inspectModel);
        if (models.empty())
            log::error("No model file is or starts with {}", *command.inspectModel);
        bool readable = not models.empty();
        for (std::filesystem::path const &model : models)
            readable = printModelReport(model) and readable;
        return readable ? 0 : 1;
    }
    if (command.checkPose) // needs no window: the character is posed and measured
        return checkPose(*command.checkPose) == 0 ? 0 : 1;
    if (command.checkEmote) // needs no window: the emotes are baked and measured
        return checkEmotes(*command.checkEmote) == 0 ? 0 : 1;
    if (command.app.contactSheet and not command.app.emote)
    {
        log::error("--contact-sheet needs --emote <name>");
        return 1;
    }

    AppOptions options = command.app;
    if (options.capturePath and not options.frameLimit) // a capture is a short run
        options.frameLimit = 60;
    if (options.offscreen)
    {
        if (not options.frameLimit)
        {
            log::error("--offscreen requires --frames");
            return 1;
        }
        options.hiddenWindow = true;
        options.vsync = false;
    }
    if (options.recordFolder)
        std::filesystem::create_directories(*options.recordFolder);
    return run(options);
}

} // namespace grphx
