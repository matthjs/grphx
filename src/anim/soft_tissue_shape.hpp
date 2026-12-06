#pragma once

#include <array>
#include <cstdint>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// Size controls for the upper-body and pelvis tissue. One preserves the authored shape.
struct SoftTissueSettings
{
    float upper = 1.0f;
    float lower = 1.0f;
};

// The sizes the shapes keep clothing over the skin between (the sliders' range).
inline constexpr float kSlimmestTissue = 0.5f;
inline constexpr float kFullestTissue = 3.0f;

// Weight of the fuller shape (positive) or slimmer shape (negative).
inline float tissueGrowth(float size)
{
    return size - 1.0f;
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
