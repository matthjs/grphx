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
    size_t             node = 0;   // the glTF node whose mesh it belongs to
    uint32_t           first = 0;
    uint32_t           count = 0;
    std::optional<int> skinRegion; // source humanoid node, -1 disables fitting
};

// Layers of one garment (a robe over a dress) are often weighted to different simulated bones.
// Each swings on its own, so an inner layer can pass through the one over it. Covered vertices of
// an inner layer take the skin weights of the outer layer just over them, so the two move as one
// (a weight transfer, as clothing tools do); further from it they keep more of their own.
void followOuterLayers(SkinnedModel &model, std::span<PrimitiveRange const> primitives);

// Clothing over soft tissue (a top over the chest, shorts over the hips) often carries less of the
// tissue bones than the skin under it, so the skin comes through as the tissue moves or is resized.
// Tight clothing takes the weights of the skin under it whole, so it bends with the body; loose
// garments take its share of the tissue bones (the weight copy outfit tools do for physics bones)
// and keep their own bones for swing.
void followSkinTissue(SkinnedModel &model, SkinSurface const &skin);

// A garment's strands are often weighted with hard edges: one row of vertices on one strand's
// bone, the next on its neighbour's. As the bones swing apart, the triangles between tear open.
// The garment bones' weights are smoothed over a narrow band between strands, as a weight-smooth
// in a modelling tool does, so neighbouring strands blend.
void blendGarmentSeams(SkinnedModel &model);

// Replaces the model's look with the body regions its vertices bind to, for checking garment
// bindings (--show-bindings): skin in the colour of its humanoid region, clothing in the colour of
// the region it samples (darker where it is too far from the skin to follow it), and grey where
// nothing binds it (hair, no skin found, or "skinRegion": "none"). Logs the colours.
void paintGarmentBindings(SkinnedModel &model, SkinSurface const &skin);

} // namespace grphx
