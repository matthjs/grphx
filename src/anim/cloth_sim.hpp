#pragma once

#include "gfx/mesh.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// A coarse proxy for loose garments (skirts, coats, robes), built while a model loads. Its points
// follow the skinned garment and are pushed out of the body and the ground, with links spreading
// each push to their neighbours. Loose garment vertices are bound to the points, so they inherit
// the correction instead of their authored spring bones (which cannot bend around a leg or stay
// above the floor).
class ClothRig
{
    public:
        // A vertex's skinning, kept in the rig because the game releases the CPU mesh after the
        // upload; a proxy must still be able to find its skinned goal from the palette.
        struct SkinPoint
        {
            glm::uvec4 joints{};
            glm::vec4  weights{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4  bindPosition{0.0f};
        };

        struct Proxy
        {
            glm::vec3 rest{0.0f}; // metres after the root fix
            glm::mat4 base{1.0f}; // bind space to skeleton, in the rest pose
            SkinPoint follow;     // the representative's skinning: the goal in every pose
            // How freely it swings away from that goal: 0 where the garment is held (its top),
            // 1 at the hem.
            float freedom = 0.0f;
        };

        // A capsule around `node`: a segment to `end`'s origin, or (with `end` -1) a capsule in
        // the node's own frame from `offset` to `tail` (equal for a sphere), as VRM colliders are.
        struct Collider
        {
            int       node = -1;
            int       end = -1;
            glm::vec3 offset{0.0f};
            glm::vec3 tail{0.0f};
            float     radius = 0.1f;
        };

        ClothRig() = default;
        // Finds the loose garment vertices and builds their proxy. Empty when the model has none.
        static ClothRig build(SkinnedModel const &model, SkinSurface const &skin);

        bool empty() const { return d_proxies.empty(); }
        size_t size() const { return d_proxies.size(); }
        uint32_t paletteBase() const { return d_base; }
        std::span<gfx::ClothInfluence const> influences() const { return d_influences; }
        gfx::ClothInfluence const *influence(uint32_t vertex) const;
        std::vector<Proxy> const &proxies() const { return d_proxies; }
        std::vector<Collider> const &colliders() const { return d_colliders; }
        size_t boundVertices() const;
        std::span<float const> clearance() const { return d_clearance; }
        // The largest distance at rest between a bound vertex and how the proxy moves it, metres.
        float restError() const { return d_restError; }
        // Appends the proxy's matrices at rest to `palette` (for rest lengths and diagnostics).
        void writeRestJoints(SkinnedModel const &model, std::vector<glm::mat4> &palette) const;
        // Appends the proxy's matrices for `positions` (metres, as `ClothSim::positions`) to a
        // palette that already holds the model's joints. Each proxy starts from its
        // representative's pose matrix and is moved by its distance from that representative's
        // skinned position, so it turns with the body and only the collision correction is extra.
        void writeJoints(
            SkinnedModel const &model,
            std::span<glm::mat4 const> posePalette,
            std::span<glm::vec3 const> positions,
            std::vector<glm::mat4> &palette) const;

    private:
        friend class ClothSim;

        struct Link
        {
            uint32_t first = 0;
            uint32_t second = 0;
            float    length = 0.0f;
        };

        std::vector<Proxy>               d_proxies;
        std::vector<Link>                d_links;
        std::vector<gfx::ClothInfluence> d_influences; // per model vertex; unbound has zero weights
        std::vector<Collider>            d_colliders;
        // Per proxy and collider: the share of the collider's radius it keeps apart at rest, so a
        // garment modelled overlapping its colliders is not pushed out standing still.
        std::vector<float> d_clearance;
        uint32_t           d_base = 0;
        float              d_restError = 0.0f;
};

// One character's cloth state for its ClothRig; allocate it while the model loads, then solve it
// with each pose.
class ClothSim
{
    std::vector<glm::vec3> d_positions; // metres after the root fix
    // Where each point was in the world in the last two steps: its momentum. Empty until the
    // first step with time passing, and after a reset.
    std::vector<glm::vec3> d_world;
    std::vector<glm::vec3> d_previous;

    public:
        ClothSim() = default;
        explicit ClothSim(ClothRig const &rig);

        void reset(ClothRig const &rig);
        bool empty() const { return d_positions.empty(); }

        // Moves every proxy towards its representative's skinned position for this pose, then
        // relaxes the links and pushes it out of the body and the ground. With `dt` above zero
        // the points also keep their momentum and fall, held to the skinned shape by a spring
        // that is stiff at the garment's top and loose at its hem; with `dt` zero they take the
        // skinned shape exactly. `palette` holds the model joints (the result of
        // computePalette, before the proxy matrices are appended); `nodes` are the bone
        // transforms in metres after the root fix (posedNodes); `placement` takes those metres
        // into the world (the character's position, facing and lean), so momentum is kept in
        // the world and a turn swings the hem.
        void update(
            ClothRig const &rig,
            SkinnedModel const &model,
            std::span<glm::mat4 const> palette,
            std::span<glm::mat4 const> nodes,
            glm::mat4 const &placement = glm::mat4(1.0f),
            float dt = 0.0f);
        void writeJoints(
            ClothRig const &rig,
            SkinnedModel const &model,
            std::span<glm::mat4 const> posePalette,
            std::vector<glm::mat4> &palette) const;
        std::span<glm::vec3 const> positions() const { return d_positions; }

    private:
        // Moves the skinned goals in d_positions to where the swinging cloth is (see update).
        void swing(ClothRig const &rig, glm::mat4 const &placement, float dt);
};

// Diagnostics: how many simulated proxy points are inside the body colliders and the deepest one,
// in metres.
struct ClothPenetration
{
    size_t points = 0;
    float  deepest = 0.0f;
};

ClothPenetration clothPenetration(
    ClothRig const &rig,
    SkinnedModel const &model,
    std::span<glm::mat4 const> nodes,
    std::span<glm::vec3 const> positions);

} // namespace grphx
