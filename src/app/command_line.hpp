#pragma once

#include "anim/pose_check.hpp"
#include "app/app.hpp"

#include <expected>
#include <optional>
#include <string>

namespace grphx
{

// What the command line asks for: the game with these options, or a one-shot check that needs no
// window (see runCommand).
struct CommandLine
{
    AppOptions                      app;
    std::optional<std::string>      checkEmote;   // --check-emote: report on emotes instead
    std::optional<std::string>      inspectModel; // --inspect-model: describe models instead
    std::optional<std::string>      checkModel;   // --check-model: check models instead
    std::optional<PoseCheckOptions> checkPose;    // --check-pose: measure one pose instead
};

// Parses argv. On a bad option (and for --help) prints the usage and returns the exit status
// instead.
std::expected<CommandLine, int> parseCommandLine(int argc, char **argv);

// Runs what the command line asks for: a check that needs no window, or the game.
int runCommand(CommandLine const &command);

} // namespace grphx
