#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// How much fuller (> 1) or slimmer (< 1) the upper- and lower-body soft tissue is than the model
// has it, by volume (the spring chains marked SpringChain::upperBody, and SpringChain::tissue on
// the pelvis).
struct SoftTissueSettings
{
        float upper = 1.0f;
        float lower = 1.0f;
};

// The sizes the shapes keep clothing over the skin between (the sliders' range).
inline constexpr float kSlimmestTissue = 0.5f;
inline constexpr float kFullestTissue = 3.0f;

// How far a tissue's outline-to-surface extent grows (negative: shrinks) at `size` times its
// volume: the size shapes' weight (SkinnedVertex::tissueShapes hold the offsets per unit).
inline float tissueGrowth(float size)
{
    return std::cbrt(size) - 1.0f;
}

enum class SoftTissue : uint8_t
{
    Upper,
    Lower,
};

// Builds size blend shapes (morph targets) for each kind of soft tissue the model has, as body
// sliders in games do (SkinnedVertex::tissueShapes). The skin swells along its (smoothed) normals
// where the tissue bones carry it, softened over its outline, and fuller upper-body tissue sinks a
// little under its weight. Clothing takes the offset of the skin under it, as outfit tools conform
// clothes to a body, and is then pushed back out wherever the fullest or the slimmest skin would
// still pass it; those corrections are separate shapes for each side, like a tool's bigger and
// smaller morphs. The tissue bones keep only the secondary motion. Returns which kinds got one.
std::array<bool, 2> buildSoftTissueShapes(SkinnedModel &model, SkinSurface const &skin);

} // namespace grphx
