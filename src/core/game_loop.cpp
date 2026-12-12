#include "core/game_loop.hpp"

#include <SDL3/SDL.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace
{

// Frame pacing: with vsync every frame stays on screen for a whole number of display refreshes,
// but the CPU loop wakes up at slightly different moments each time. Simulating with that raw
// time makes motion uneven on a perfectly steady display (Ladavac, "The Elusive Frame Timing"),
// so the step is rounded to whole refreshes and the rounding error carried into the next frame.
class FramePacer
{
    double d_error = 0.0; // seconds the paced clock trails the real one (or leads, if negative)

    public:
        // refreshSeconds 0: no pacing (vsync off or unknown refresh rate).
        double step(double rawSeconds, double refreshSeconds)
        {
            if (refreshSeconds <= 0.0)
            {
                d_error = 0.0;
                return rawSeconds;
            }
            double const owed = rawSeconds + d_error;
            double const paced = std::max(1.0, std::round(owed / refreshSeconds)) * refreshSeconds;
            d_error = std::clamp(owed - paced, -refreshSeconds, refreshSeconds);
            // A variable-refresh display can run faster than its reported refresh rate.
            // Carry at most one interval of debt so simulation never gains time indefinitely.
            return owed - d_error;
        }
};

} // namespace

namespace grphx
{

GameLoop::GameLoop(bool fixedStep, double fixedSeconds, double maxCatchUpSeconds) :
    d_fixedSeconds(fixedSeconds),
    d_maxCatchUp(maxCatchUpSeconds),
    d_fixedStep(fixedStep)
{
}

void GameLoop::run()
{
    FramePacer pacer;
    uint64_t lastTicks = SDL_GetTicksNS();
    double accumulator = 0.0;
    double gameSeconds = 0.0;
    uint64_t frame = 0;
    for (;;)
    {
        ZoneScopedN("Frame");
        uint64_t const now = SDL_GetTicksNS();
        double const rawSeconds = static_cast<double>(now - lastTicks) * 1e-9;
        lastTicks = now;
        double const seconds =
            d_fixedStep ? d_fixedSeconds : pacer.step(rawSeconds, refreshSeconds());
        // The frame's own time is only committed if the input phase asks to continue.
        FrameTime time{seconds, rawSeconds, gameSeconds + seconds, 0.0f, frame};
        FrameResult const result = processInput(time);
        if (result == FrameResult::Quit)
            break;
        if (result == FrameResult::Skip)
        {
            lastTicks = SDL_GetTicksNS();
            continue;
        }
        gameSeconds = time.gameSeconds;

        // Keep elapsed time across short frames. Catch up at most a few steps per frame: when
        // steps cost more than they simulate, catching up fully would make every frame longer
        // than the last. Fall behind (slow motion) instead.
        // Interpolate movement on the same clock as the camera and scene. Using wake-up
        // time here made the player jitter even when every frame hit its refresh interval.
        double const owed = std::min(seconds, 0.25);
        accumulator = std::min(accumulator + owed, d_maxCatchUp);
        while (accumulator >= d_fixedSeconds)
        {
            accumulator -= d_fixedSeconds;
            update(d_fixedSeconds);
        }
        time.alpha = static_cast<float>(accumulator / d_fixedSeconds);
        render(time);
        ++frame;
        FrameMark;
    }
}

} // namespace grphx
