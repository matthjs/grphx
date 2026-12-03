#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace grphx
{

struct SkinnedModel;

// Where one glTF primitive's vertices went in a model's mesh.
struct PrimitiveRange
{
    size_t   node = 0; // the glTF node whose mesh it belongs to
    uint32_t first = 0;
    uint32_t count = 0;
};

// Layers of one garment (a robe over a dress) are often weighted to different simulated bones.
// Each swings on its own, so an inner layer can pass through the one over it. Covered vertices of
// an inner layer take the skin weights of the outer layer just over them, so the two move as one
// (a weight transfer, as clothing tools do); further from it they keep more of their own.
void followOuterLayers(SkinnedModel &model, std::span<PrimitiveRange const> primitives);

} // namespace grphx
