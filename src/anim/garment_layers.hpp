#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// Where one glTF primitive's vertices went in a model's mesh.
struct PrimitiveRange
{
        size_t node = 0; // the glTF node whose mesh it belongs to
        uint32_t first = 0;
        uint32_t count = 0;
        std::optional<int> skinRegion; // source humanoid node, -1 disables fitting
};

// Layers of one garment (a robe over a dress) are often weighted to different simulated bones.
// Each swings on its own, so an inner layer can pass through the one over it. Covered vertices of
// an inner layer take the skin weights of the outer layer just over them, so the two move as one
// (a weight transfer, as clothing tools do); further from it they keep more of their own.
void followOuterLayers(SkinnedModel &model, std::span<PrimitiveRange const> primitives);

// Clothing over soft tissue (a top over the chest, shorts over the hips) often carries less of the
// tissue bones than the skin under it, so the skin comes through as the tissue moves or is resized.
// Garment vertices near the skin take its share of the tissue bones (the weight copy outfit tools
// do for physics bones); further from it they keep more of their own.
void followSkinTissue(SkinnedModel &model, SkinSurface const &skin);

} // namespace grphx
