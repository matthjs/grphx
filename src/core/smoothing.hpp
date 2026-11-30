#pragma once

#include <cmath>

namespace grphx
{

// Frame-rate independent smoothing: the fraction to move towards a target this frame, for an
// exponential approach at `rate` per second.
inline float smoothingFactor(float rate, float deltaSeconds)
{
    return 1.0f - std::exp(-rate * deltaSeconds);
}

} // namespace grphx
