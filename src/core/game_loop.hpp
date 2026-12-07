#pragma once

#include <cstdint>

namespace grphx
{

// What the input phase asks the loop to do with the frame it was given.
enum class FrameResult
{
    Continue,
    Skip, // the frame did no work (the window is minimized), so it does not count
    Quit
};

// The times of one frame, for the phases that need them.
struct FrameTime
{
    double   seconds = 0.0;     // the frame's paced duration
    double   rawSeconds = 0.0;  // the time measured since the previous frame
    double   gameSeconds = 0.0; // the paced time since the loop started
    float    alpha = 0.0f;      // how far the frame is into the next fixed step
    uint64_t frame = 0;         // the frame's index, from 0
};

// The game loop pattern (Nystrom, "Game Programming Patterns"): one loop that owns the clock and
// the fixed-step accumulator and runs the input, update and render phases. The game code only
// says what each phase does.
class GameLoop
{
    double const d_fixedSeconds; // one update step
    double const d_maxCatchUp;   // most real time a frame may make up for
    bool const   d_fixedStep;    // advance exactly one step per frame (reproducible captures)

    public:
        GameLoop(bool fixedStep, double fixedSeconds, double maxCatchUpSeconds);
        virtual ~GameLoop() = default;

        void run();

    private:
        // Polls this frame's events and input. A skipped frame does no work and does not count.
        virtual FrameResult processInput(FrameTime const &time) = 0;
        // Advances the simulation by one fixed step, as often as the frame owes.
        virtual void update(double fixedSeconds) = 0;
        // Draws the frame; alpha is how far the simulation is between two steps.
        virtual void render(FrameTime const &time) = 0;
        // The display's refresh interval when frames are tied to it, otherwise 0.
        virtual double refreshSeconds() const = 0;
};

} // namespace grphx
