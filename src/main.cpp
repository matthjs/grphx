#include "app/command_line.hpp"

#include "core/log.hpp"

#include <SDL3/SDL_main.h>

#include <exception>
#include <expected>

int main(int argc, char **argv)
try
{
    grphx::log::info("grphx: built {} {}", __DATE__, __TIME__);
    std::expected<grphx::CommandLine, int> const command = grphx::parseCommandLine(argc, argv);
    if (not command)
        return command.error();
    return grphx::runCommand(*command);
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
